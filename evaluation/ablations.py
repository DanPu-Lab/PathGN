"""Controlled ablation runs on a prepared dataset."""

import numpy as np
import pandas as pd

from pathgn_io import ROUTES, dump_json, read_json, table, unique_dir, write_table

SYSTEMS = ("pathgn", "global", "global-rc", "global-ssl", "sup", "both-input", "gpn-only", "ntv3-only")


def design(system):
    if system not in (*SYSTEMS, "random-sup"):
        raise ValueError(f"Unknown system {system}")
    return {"input": {"gpn-only": "gpn", "ntv3-only": "ntv3"}.get(system, "both"),
            "experts": system not in ("global", "global-rc", "global-ssl"),
            "regional": system not in ("global", "global-ssl"),
            "ssl_experts": system == "pathgn", "ssl_global": system == "global-ssl",
            "freeze": 0 if system in ("both-input", "gpn-only", "ntv3-only") else None}


def random_routes(data, original, partition_seed):
    """Permute the complete four-flag vector within cohort and membership-count strata."""
    result = np.column_stack([original[r] for r in ROUTES])
    degree = result.sum(axis=1)
    rng = np.random.default_rng(partition_seed)
    for split in ("train", "validation", "test"):
        for count in range(1, len(ROUTES) + 1):
            ix = np.flatnonzero(data.frame.split.eq(split).to_numpy() & (degree == count))
            ix = ix[np.argsort(data.frame.variant_key.to_numpy()[ix], kind="stable")]
            result[ix] = result[rng.permutation(ix)]
    return {r: result[:, i].copy() for i, r in enumerate(ROUTES)}


def fixed_routes(data, original, assignments):
    keys = data.frame.loc[data.frame.split.ne("ssl"), "variant_key"]
    cols = ["assigned_" + r for r in ROUTES]
    if (not {"variant_key", *cols} <= set(assignments) or not assignments.variant_key.is_unique
            or set(keys) != set(assignments.variant_key)):
        raise ValueError("Expected one assignment per supervised variant.")
    ordered = assignments.set_index("variant_key").loc[keys, cols]
    values = ordered.apply(lambda x: x.astype(str).str.lower().map(
        {"true": True, "false": False, "0": False, "1": True}))
    if values.isna().any().any():
        raise ValueError("Expert assignments must be 0/1 or true/false.")
    before = np.column_stack([original[r] for r in ROUTES])
    after = before.copy()
    after[data.frame.split.ne("ssl").to_numpy()] = values.to_numpy(bool)
    if not np.array_equal(before.sum(1), after.sum(1)):
        raise ValueError("Assignments must preserve each variant's expert count.")
    code = 1 << np.arange(len(ROUTES))
    for split in ("train", "validation", "test"):
        ix = data.frame.split.eq(split).to_numpy()
        if not np.array_equal(np.sort(before[ix] @ code), np.sort(after[ix] @ code)):
            raise ValueError(f"Assignment patterns changed in {split}.")
    return {r: after[:, i].copy() for i, r in enumerate(ROUTES)}


def run(args):
    from inference.predict import predict_split
    from training.calibrate import calibrate
    from training.pretrain import pretrain
    from training.runtime import Dataset, device_for
    from training.supervised import supervised
    from .metrics import summarize

    seeds = list(dict.fromkeys(args.seeds))
    if "random-sup" in args.systems:
        if 101 not in seeds:
            raise ValueError("Include seed 101 to select the random expert profiles on validation data.")
        seeds = [101] + [s for s in seeds if s != 101]
    dest = unique_dir(args.out)
    data = Dataset(args.data)
    config, ccfg, device = read_json(args.config), read_json(args.calibration), device_for(args.device)
    original = dict(data.routes)
    records = []
    systems = list(dict.fromkeys(args.systems))
    partitions = list(dict.fromkeys(args.partition_seeds)) if "random-sup" in systems else []
    assignments = {}
    for part in partitions:
        if args.random_assignments:
            saved = table(args.random_assignments / f"seed{part}.tsv")
            assigned = fixed_routes(data, original, saved)
        else:
            assigned = random_routes(data, original, part)
        assignments[part] = assigned
        keep = data.frame.split.ne("ssl")
        mapping = data.frame.loc[keep, ["variant_key", "split"]].copy()
        for r in ROUTES:
            mapping["assigned_" + r] = assigned[r][keep.to_numpy()]
        write_table(dest / "assignments" / f"seed{part}.tsv", mapping)
    profiles = {}
    for seed in seeds:
        root = dest / f"seed{seed}"
        ssl = root / "ssl"
        if any(design(s)["ssl_global"] or design(s)["ssl_experts"] for s in systems):
            pretrain(data, config["ssl"], seed, device, ssl)
        for system in systems:
            for part in partitions if system == "random-sup" else [None]:
                tag = f"random-sup-{part}" if part is not None else system
                folder = root / tag
                data.routes = assignments.get(part, original)
                effective = supervised(data, profiles.get(part, config), seed, device,
                                       folder / "supervised", ssl=ssl, system=system)
                if part is not None and seed == 101:
                    profiles[part] = effective
                calibrate(data, folder / "supervised", ccfg, device, folder / "bundle",
                          tune_weights=args.tune_weights)
                pred = predict_split(folder / "bundle", data, "test", device)
                write_table(folder / "predictions.tsv", pred)
                frame = data.frame.iloc[data.indices("test")]
                scores = summarize(frame, pred)
                dump_json(folder / "metrics.json", scores)
                for group, row in scores.items():
                    records.append({"seed": seed, "system": tag, "region": group, **row})
        data.routes = original
    result = pd.DataFrame(records)
    write_table(dest / "per_seed.tsv", result)
    by_seed, summary = aggregate(result)
    write_table(dest / "seed_summary.tsv", by_seed)
    write_table(dest / "summary.tsv", summary)


def aggregate(result):
    fields = ["AUROC", "AUPRC", "AP", "TP", "FP", "Precision", "Recall", "FPR", "F1"]
    fields = [f for f in fields if f in result]
    grouped = result.groupby(["system", "region"])[fields]
    by_seed = grouped.agg(["mean", "std", "count"])
    by_seed.columns = ["_".join(c) for c in by_seed.columns]
    by_seed = by_seed.reset_index()
    random = by_seed.system.str.startswith("random-sup-")
    ordinary = by_seed.loc[~random].assign(sd_unit="training_seed")
    if not random.any():
        return by_seed, ordinary
    means = grouped.mean().reset_index()
    partitions = means.loc[means.system.str.startswith("random-sup-")]
    combined = partitions.groupby("region")[fields].agg(["mean", "std", "count"])
    combined.columns = ["_".join(c) for c in combined.columns]
    combined = combined.reset_index().assign(system="random-sup", sd_unit="partition")
    return by_seed, pd.concat([ordinary, combined], ignore_index=True)
