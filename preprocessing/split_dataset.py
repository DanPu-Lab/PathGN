"""Assign supervised genomic blocks and isolate eligible unlabeled variants."""
import numpy as np
import pandas as pd

from pathgn_io import members, read_json, table, write_table
from .contracts import (CANONICAL_CHROMS, CONTEXT_COLUMNS, normalize_chrom,
                        parse_binary_labels, require_columns)
from .matching import match_negatives

PARTS = ("train", "validation", "test")
PRIORITY = ("5utr", "3utr", "promoter", "enhancer", "ncrna")
BLOCK_BP = 1_000_000
WINDOW_BP = 8192


def block_id(frame):
    return frame.chrom + ":" + ((frame.pos - 1) // BLOCK_BP).astype(str)


def groups_for(frame):
    temp = frame.assign(block=(frame.pos - 1) // BLOCK_BP)
    spans = temp.groupby(["chrom", "block"]).pos.agg(["min", "max"]).reset_index()
    mapping = {}
    for chrom, rows in spans.groupby("chrom", sort=True):
        last = None
        for row in rows.itertuples(index=False):
            if last is None or row.min - last >= WINDOW_BP:
                group = f"{chrom}:{row.block}"
            mapping[f"{chrom}:{row.block}"] = group
            last = row.max
    return block_id(frame).map(mapping), mapping


def assign_groups(frame, seed):
    features = pd.DataFrame({"total": 1., "positive": frame.label.astype(float),
                             "negative": 1. - frame.label.astype(float)}, index=frame.index)
    for c in CONTEXT_COLUMNS:
        features[c] = frame[c].astype(float)
    features["outside"] = (~frame[list(CONTEXT_COLUMNS)].any(axis=1)).astype(float)
    if "source" in frame:
        features = features.join(frame.source.fillna("").astype(str).str.get_dummies(sep="|").add_prefix("source_"))
    by = features.groupby(frame.block_group).sum()
    if len(by) < 3:
        raise ValueError("Need at least three independent occupied block groups for a three-way split.")
    a = by.to_numpy(float)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(a))
    order = order[np.argsort(-a[order, 0], kind="stable")]
    targets = np.array([.7, .15, .15])[:, None] * a.sum(axis=0)
    scale = np.maximum(targets, 1)
    used = np.zeros_like(targets)
    assigned = np.full(len(a), -1, int)
    occupied = np.zeros(3, int)
    for j, i in enumerate(order):
        change = (((used + a[i] - targets) ** 2 - (used - targets) ** 2) / scale).sum(axis=1)
        candidates = np.flatnonzero(occupied == 0) if len(order) - j == (occupied == 0).sum() else np.arange(3)
        best = candidates[np.argmin(change[candidates])]
        assigned[i] = best
        used[best] += a[i]
        occupied[best] += 1
    return frame.block_group.map(dict(zip(by.index, np.asarray(PARTS)[assigned])))


def away_from(frame, held):
    """True if every held-out center on the same chromosome is at least 8192 bp away."""
    keep = np.ones(len(frame), dtype=bool)
    for chrom, subset in held.groupby("chrom"):
        ix = np.flatnonzero(frame.chrom.eq(chrom))
        ref = np.sort(subset.pos.to_numpy(np.int64))
        pos = frame.pos.to_numpy(np.int64)[ix]
        k = np.searchsorted(ref, pos)
        left, right = ref[np.maximum(k - 1, 0)], ref[np.minimum(k, len(ref) - 1)]
        keep[ix] = np.minimum(np.abs(pos - left), np.abs(pos - right)) >= WINDOW_BP
    return keep


def block_assignments(path):
    blocks = table(path)
    require_columns(blocks, ("base_block_id", "block_group", "split"), "Block assignments")
    key = blocks.base_block_id.astype(str).str.extract(r"^([^:]+):([0-9]+)$")
    chrom = key[0].map(normalize_chrom)
    if not chrom.isin(CANONICAL_CHROMS).all() or key[1].isna().any():
        raise ValueError("Expected chromosome:zero-based-block, e.g. chr1:0.")
    blocks["base_block_id"] = chrom + ":" + key[1].astype(int).astype(str)
    groups = blocks.block_group
    if (not blocks.base_block_id.is_unique or not blocks.split.isin(PARTS).all()
            or groups.isna().any() or groups.astype(str).str.strip().eq("").any()
            or blocks.groupby("block_group").split.nunique().gt(1).any()):
        raise ValueError("Each block and block group must have one valid partition.")
    return blocks.set_index("base_block_id")


def check_partition(frame):
    require_columns(frame, ("kind", "split", "label", *CONTEXT_COLUMNS), "Split table")
    if not frame.variant_key.is_unique:
        raise ValueError("Members must be unique after matching and SSL sampling.")
    if set(frame.split) != {*PARTS, "ssl"}:
        raise ValueError("A prepared training dataset needs train, validation, test and ssl members.")
    sup = frame.loc[frame.split.ne("ssl")]
    ssl = frame.loc[frame.split.eq("ssl")]
    if (not sup.kind.eq("labeled").all() or not ssl.kind.eq("unlabeled").all()
            or not ssl.label.fillna("").astype(str).str.strip().eq("").all()):
        raise ValueError("Supervised members need binary labels and SSL members must be unlabeled.")
    parse_binary_labels(sup.label, "Supervised members need binary labels and SSL members must be unlabeled.")
    grp, _ = groups_for(sup)
    if sup.groupby(grp).split.nunique().gt(1).any():
        raise ValueError("Supervised partitions share a genomic block or input window.")
    expected = frame.split.replace({"ssl": "train"})
    blocks = block_id(frame)
    if "base_block_id" in frame and not frame.base_block_id.eq(blocks).all():
        raise ValueError("Block IDs disagree with the variant coordinates.")
    if "block_split" in frame:
        if not frame.block_split.eq(expected).all():
            raise ValueError("SSL requires a training block and supervised assignments must match.")
    elif not block_id(ssl).isin(block_id(sup.loc[sup.split.eq("train")])).all():
        raise ValueError("Supply block_split for training blocks without supervised variants.")
    if expected.groupby(blocks).nunique().gt(1).any():
        raise ValueError("A genomic block crosses partitions.")
    if "block_group" in frame:
        group = frame.block_group
        if (group.isna().any() or group.astype(str).str.strip().eq("").any()
                or expected.groupby(group).nunique().gt(1).any()
                or group.groupby(blocks).nunique().gt(1).any()
                or sup.groupby(grp).block_group.nunique().gt(1).any()):
            raise ValueError("Invalid or inconsistent genomic block groups.")
    if ssl.site_key.isin(sup.site_key).any():
        raise ValueError("SSL must exclude all supervised sites.")
    if not away_from(ssl, sup.loc[sup.split.ne("train")]).all():
        raise ValueError("SSL feature windows intersect held-out windows.")
    if not ssl[list(CONTEXT_COLUMNS)].any(axis=1).all():
        raise ValueError("Unlabeled pretraining variants must belong to a functional region.")


def sampling_strata(path, chrom):
    if not path:
        return dict.fromkeys(chrom.unique(), "train")
    if str(path).lower().endswith(".json"):
        return read_json(path)
    strata = table(path)
    require_columns(strata, ("chrom", "split"), "Sampling strata")
    if not strata.chrom.is_unique:
        raise ValueError("Duplicate chromosome in the sampling strata.")
    return dict(zip(strata.chrom, strata.split))


def partition(data, args):
    if set(data.kind) != {"labeled", "unlabeled"}:
        raise ValueError("Use prepared training inputs.")
    sup = data.loc[data.kind.eq("labeled")].copy()
    sup["label"] = parse_binary_labels(sup.label)
    if not data.loc[data.kind.eq("unlabeled"), "label"].fillna("").astype(str).str.strip().eq("").all():
        raise ValueError("Unlabeled candidates cannot carry supervised labels.")
    if args.match_ratio is not None:
        strata = sampling_strata(args.sampling_strata, sup.chrom)
        pairs = match_negatives(sup, strata, ratio=args.match_ratio, seed=getattr(args, "match_seed", 20260902))
        sup = sup.loc[sup.label.eq(1) | sup.variant_key.isin(pairs.negative_variant_key)].copy()
    elif args.sampling_strata:
        raise ValueError("--sampling-strata requires --match-ratio.")
    sup["base_block_id"] = block_id(sup)
    fixed_blocks = getattr(args, "block_assignments", None)
    if fixed_blocks:
        blocks = block_assignments(fixed_blocks)
        sup["block_group"] = sup.base_block_id.map(blocks.block_group)
        sup["split"] = sup.base_block_id.map(blocks.split)
        if sup.split.isna().any():
            raise ValueError("Block assignments must cover every supervised variant.")
    else:
        sup["block_group"], _ = groups_for(sup)
    if args.assignments:
        fixed = table(args.assignments)
        require_columns(fixed, ("variant_key", "split"), "Supervised assignments")
        if (not fixed.variant_key.is_unique or set(fixed.variant_key) != set(sup.variant_key)
                or set(fixed.split) != set(PARTS)):
            raise ValueError("Supplied assignments must cover each supervised allele exactly once.")
        assigned = sup.variant_key.map(fixed.set_index("variant_key").split)
        if fixed_blocks and not sup.split.eq(assigned).all():
            raise ValueError("Supervised assignments contradict the block assignments.")
        sup["split"] = assigned
    elif not fixed_blocks:
        sup["split"] = assign_groups(sup, args.seed)
    sup["block_split"] = sup.split
    ssl = data.loc[data.kind.eq("unlabeled")].copy()
    ssl["base_block_id"] = block_id(ssl)
    if not fixed_blocks:
        blocks = sup.drop_duplicates("base_block_id").set_index("base_block_id")
    ssl["block_split"] = ssl.base_block_id.map(blocks.split)
    ssl["block_group"] = ssl.base_block_id.map(blocks.block_group)
    if not fixed_blocks:
        # Blocks containing only unlabeled candidates have no held-out members.
        ssl["block_split"] = ssl.block_split.fillna("train")
        ssl["block_group"] = ssl.block_group.fillna(ssl.base_block_id)
    keep = (ssl.block_split.eq("train") & ~ssl.site_key.isin(sup.site_key)
            & away_from(ssl, sup.loc[sup.split.ne("train")])
            & ssl[list(CONTEXT_COLUMNS)].any(axis=1))
    ssl = ssl.loc[keep].copy()
    ssl["split"] = "ssl"
    ssl["ssl_stratum"] = np.select([ssl["ctx_" + r] for r in PRIORITY], PRIORITY, default="")
    if args.ssl_per_stratum is not None:
        quota = args.ssl_per_stratum
        counts = ssl.ssl_stratum.value_counts().reindex(PRIORITY, fill_value=0)
        if quota < 1 or (counts < quota).any():
            raise ValueError(f"Need at least {quota} eligible SSL variants per stratum. Found {counts.to_dict()}.")
        if (counts > quota).any():
            ssl = ssl.sort_values("variant_key").groupby("ssl_stratum", group_keys=False).sample(
                n=quota, random_state=args.seed)
    result = pd.concat([sup, ssl], ignore_index=True).fillna("")
    check_partition(result)
    return result


def run(args):
    result = partition(members(args.variants, candidates=True), args)
    print(result.groupby("split").size().to_string())
    write_table(args.out, result)
