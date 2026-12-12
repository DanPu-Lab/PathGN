"""Discrimination, calibration and threshold-based metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, auc, precision_recall_curve, roc_auc_score


def metrics(y, p, threshold):
    (positive, predicted) = (y == 1, p >= threshold)
    (tp, fp) = (int(np.sum(positive & predicted)), int(np.sum(~positive & predicted)))
    (fn, tn) = (int(np.sum(positive & ~predicted)), int(np.sum(~positive & ~predicted)))
    both = bool(positive.any() and (~positive).any())
    (precision, recall, _) = precision_recall_curve(y, p) if both else (None, None, None)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    return dict(n=len(y), P=int(positive.sum()), N=int((~positive).sum()), AP=float(average_precision_score(y, p)) if both else None, AUPRC=float(auc(recall, precision)) if both else None, AUROC=float(roc_auc_score(y, p)) if both else None, Brier=float(np.mean((y - p) ** 2)), NLL=float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))), threshold=float(threshold), TP=tp, FP=fp, FN=fn, TN=tn, Recall=tp / (tp + fn) if tp + fn else None, FPR=fp / (fp + tn) if fp + tn else None, Precision=tp / (tp + fp) if tp + fp else None, F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def summarize(frame, predictions):
    from pathgn_io import masks
    from preprocessing.contracts import parse_binary_labels
    if not frame.variant_key.is_unique or not predictions.variant_key.is_unique:
        raise ValueError("Variant keys must be unique in each input.")
    idx = predictions.set_index("variant_key")
    if not frame.variant_key.isin(idx.index).all():
        raise ValueError("Some evaluation variants lack a prediction.")
    selected = idx.loc[frame.variant_key]
    p = selected.probability.to_numpy(np.float64)
    y = parse_binary_labels(frame.label, "Reference labels must be 0 or 1.").to_numpy(int)
    if len(p) == 0 or not set(y) <= {0, 1} or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Evaluation needs binary labels and finite probabilities in [0, 1].")
    if selected.threshold.nunique(dropna=False) != 1 or not np.isfinite(selected.threshold.iloc[0]):
        raise ValueError("A single finite validation-selected threshold is required.")
    threshold = float(selected.threshold.iloc[0])
    routes = masks(frame)
    groups = {"all": np.ones(len(frame), bool), **routes,
              "outside": ~np.logical_or.reduce(list(routes.values()))}
    return {name: metrics(y[mask], p[mask], threshold) if mask.any() else {"n": 0}
            for name, mask in groups.items()}


def run(args):
    from pathgn_io import dump_json, members, table
    frame = members(args.variants)
    if "split" in frame:
        frame = frame.loc[frame.split.eq(args.split)]
    if "label" not in frame:
        raise ValueError("Evaluation requires reference labels.")
    dump_json(args.out, summarize(frame, table(args.predictions)))


def summarize_runs(args):
    import pandas as pd
    from pathgn_io import read_json, write_table
    from .ablations import aggregate
    if len({p.resolve() for p in args.metrics}) != len(args.metrics):
        raise ValueError("Supply one metrics file per training seed.")
    rows = [{"system": "pathgn", "region": name, **values}
            for path in args.metrics for name, values in read_json(path).items()]
    _, result = aggregate(pd.DataFrame(rows))
    write_table(args.out, result)
