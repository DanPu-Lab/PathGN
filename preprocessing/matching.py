"""Optional region-matched control sampling within supplied chromosome strata."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np
import pandas as pd
from .contracts import CONTEXT_COLUMNS, REGIONS, DataContractError, require_columns, canonicalize_variants, normalize_chrom


def match_negatives(master: pd.DataFrame, sampling_strata: Mapping[str, str], *, ratio: int = 10,
                    seed: int = 20260902) -> pd.DataFrame:
    require_columns(master, ("label", *CONTEXT_COLUMNS, "context_signature", "global_only"), "matching candidates")
    if ratio < 1 or not set(master.label) <= {0, 1}:
        raise DataContractError("Matching requires a positive ratio and binary clinical labels")
    frame = canonicalize_variants(master)
    normalized_strata = {}
    for chrom, stratum in sampling_strata.items():
        key = normalize_chrom(chrom)
        if key in normalized_strata and normalized_strata[key] != stratum:
            raise DataContractError(f"Conflicting sampling strata for {key}")
        normalized_strata[key] = stratum
    frame["sampling_stratum"] = frame.chrom.map(normalized_strata)
    if frame.sampling_stratum.isna().any() or not set(frame.sampling_stratum) <= {"train", "validation", "test"}:
        raise DataContractError("Sampling strata must cover every chromosome with train/validation/test")
    positive = frame.loc[frame.label.eq(1)].reset_index(drop=True)
    negative = frame.loc[frame.label.eq(0) & ~frame.site_key.isin(positive.site_key)].reset_index(drop=True)
    rng, used, output = np.random.default_rng(seed), set(), []

    class Queue:
        def __init__(self, indices):
            self.values, self.position = rng.permutation(indices), 0

        def take(self, count):
            chosen = []
            while len(chosen) < count and self.position < len(self.values):
                index = int(self.values[self.position])
                self.position += 1
                if index not in used:
                    used.add(index)
                    chosen.append(index)
            return chosen

    for stratum in ("train", "validation", "test"):
        pool = negative.loc[negative.sampling_stratum.eq(stratum)]
        queues = {region: Queue(pool.index[pool[f"ctx_{region}"]].to_numpy()) for region in REGIONS}
        exact = {signature: Queue(group.index.to_numpy()) for signature, group in pool.groupby("context_signature", sort=True)}
        global_queue = Queue(pool.index[pool.global_only].to_numpy())
        for index in rng.permutation(positive.index[positive.sampling_stratum.eq(stratum)].to_numpy()):
            row = positive.loc[index]
            active = [region for region in REGIONS if row[f"ctx_{region}"]]
            selected = []
            if not active:
                selected = [(i, "global_only") for i in global_queue.take(ratio)]
            elif len(active) == 1:
                selected = [(i, active[0]) for i in queues[active[0]].take(ratio)]
            else:
                queue = exact.get(row.context_signature)
                selected = [(i, "same_signature") for i in queue.take(min(2, ratio))] if queue else []
                rng.shuffle(active)
                while len(selected) < ratio:
                    before = len(selected)
                    for region in active:
                        if len(selected) < ratio:
                            selected.extend((i, region) for i in queues[region].take(1))
                    if len(selected) == before:
                        break
            if len(selected) != ratio:
                raise DataContractError(f"Negative pool exhausted for {row.variant_key}: {len(selected)}/{ratio}")
            for slot, (negative_index, source) in enumerate(selected, 1):
                output.append({"positive_variant_key": row.variant_key, "negative_variant_key": negative.loc[negative_index].variant_key,
                               "match_slot": slot, "match_source": source, "sampling_stratum": stratum})
    return pd.DataFrame(output)
