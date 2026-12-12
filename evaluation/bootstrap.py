"""Paired block bootstrap of seed-averaged differences on identical variants."""
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from pathgn_io import dump_json, table
from preprocessing.contracts import parse_binary_labels


def scores(y, p):
    pre, rec, _ = precision_recall_curve(y, p)
    return np.array([roc_auc_score(y, p), auc(rec, pre)])


def run(args):
    f = table(args.variants)
    if "split" in f:
        f = f.loc[f.split.eq(args.split)]
    if (f.empty or "variant_key" not in f or "label" not in f or not f.variant_key.is_unique
            or "block_group" not in f or f.block_group.astype(str).str.strip().eq("").any()
            or args.replicates < 1):
        raise ValueError("Provide distinct alleles with labeled genomic blocks and positive replicate count.")
    b_files = args.b * len(args.a) if len(args.b) == 1 else args.b
    if len(args.a) != len(b_files):
        raise ValueError("Pair the systems by training seed or supply one fixed comparator.")
    def load(path):
        t = table(path)
        if not t.variant_key.is_unique:
            raise ValueError("Comparator keys must be unique.")
        return pd.to_numeric(t.set_index("variant_key").probability.reindex(f.variant_key),
                             errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    a = np.stack([load(p) for p in args.a])
    b = np.stack([load(p) for p in b_files])
    keep = np.isfinite(a).all(0) & np.isfinite(b).all(0)
    a, b = a[:, keep], b[:, keep]
    matched = f.loc[keep].reset_index(drop=True)
    y = parse_binary_labels(matched.label, "Reference labels must be 0 or 1.").to_numpy(int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("The jointly scored cohort needs both classes.")
    clusters = list(matched.groupby("block_group", sort=True).indices.values())
    if len(clusters) < 2:
        raise ValueError("At least two independent blocks are required.")
    def delta(ix):
        return np.mean([scores(y[ix], pa[ix]) - scores(y[ix], pb[ix]) for pa, pb in zip(a, b)], axis=0)
    point = delta(np.arange(len(y)))
    rng = np.random.default_rng(args.seed)
    diffs = []
    for _ in range(args.replicates):
        ix = np.concatenate([clusters[k] for k in rng.integers(len(clusters), size=len(clusters))])
        if len(np.unique(y[ix])) == 2:
            diffs.append(delta(ix))
    if not diffs:
        raise ValueError("No bootstrap draw contained both classes.")
    intervals = np.percentile(diffs, [2.5, 97.5], axis=0)
    dump_json(args.out, {"direction": "A minus B", "matched_variants": len(y), "input_variants": len(f),
              "blocks": len(clusters), "requested_replicates": args.replicates, "valid_replicates": len(diffs),
              "paired_training_seeds": len(a), "sampling_seed": args.seed, "results": {
                  k: {"difference": point[i], "ci95": intervals[:, i].tolist()} for i, k in enumerate(("AUROC", "AUPRC"))}})
