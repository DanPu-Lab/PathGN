"""Intersect variants against noncoding scope and overlapping region definitions."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
import numpy as np
import pandas as pd
from .contracts import (REGIONS, CONTEXT_COLUMNS, CODING_TERMS, SPLICE_TERMS, DataContractError,
                        require_columns, canonicalize_variants, validate_reference, _tokens)


def interval_membership(frame: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    require_columns(table, ("chrom", "start0", "end0"), "interval table")
    if table[["start0", "end0"]].isna().any().any() or (table.start0 < 0).any() or (table.end0 <= table.start0).any():
        raise DataContractError("Invalid 0-based half-open interval")
    mask = np.zeros(len(frame), dtype=bool)
    for chrom, records in table.groupby("chrom", sort=False):
        positions = np.flatnonzero(frame.chrom.eq(chrom))
        if not len(positions):
            continue
        records = records.sort_values("start0", kind="stable")
        starts = records.start0.to_numpy(np.int64)
        prefix_ends = np.maximum.accumulate(records.end0.to_numpy(np.int64))
        points = frame.iloc[positions].pos.to_numpy(np.int64) - 1
        indices = np.searchsorted(starts, points, side="right") - 1
        valid = indices >= 0
        mask[positions[valid]] = prefix_ends[indices[valid]] > points[valid]
    return mask


def annotate_regions(frame: pd.DataFrame, intervals: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    result = canonicalize_variants(frame, candidates=True)
    for region in REGIONS:
        if region not in intervals:
            raise DataContractError(f"Missing interval resource for {region}")
        result[f"ctx_{region}"] = interval_membership(result, intervals[region])
    result["global_only"] = ~result[list(CONTEXT_COLUMNS)].any(axis=1)
    result["ctx_global"] = True
    result["context_signature"] = ["|".join(region for region, flag in zip(REGIONS, row) if flag) or "global_only"
                                   for row in result[list(CONTEXT_COLUMNS)].itertuples(index=False, name=None)]
    return result


def annotate_scope(frame: pd.DataFrame, intervals: Mapping[str, pd.DataFrame],
                   reference_fetch: Callable[[str, int, int], str]) -> pd.DataFrame:
    result = canonicalize_variants(frame, candidates=True)
    if not {"coding", "splice"} <= set(intervals):
        raise DataContractError("Both coding and splice exclusion interval resources are required")
    term_cols = [result[col].fillna("").astype(str) for col in ("molecular_consequence", "consequence") if col in result]
    combined = (term_cols[0] + "|" + term_cols[1]) if len(term_cols) == 2 else (
        term_cols[0] if term_cols else pd.Series("", index=result.index))
    terms = combined.map(_tokens)
    result["coding_flag"] = interval_membership(result, intervals["coding"]) | terms.map(lambda value: bool(value & CODING_TERMS)).to_numpy()
    result["protein_altering_flag"] = result.coding_flag
    result["splice_flag"] = interval_membership(result, intervals["splice"]) | terms.map(lambda value: bool(value & SPLICE_TERMS)).to_numpy()
    result["ref_match"] = validate_reference(result, reference_fetch).ref_match
    result["scope_pass"] = ~result.coding_flag & ~result.splice_flag
    result["scope_reason"] = np.where(result.scope_pass, "pass", "coding_or_splice")
    return result


def build(args):
    from pathgn_io import resources, unique_dir
    from .references import build_scope_reference, build_context_reference

    cfg = resources(args.resources)
    dest = unique_dir(args.out)
    build_scope_reference(cfg["gtf"], dest)
    build_context_reference(gtf=cfg["gtf"], fai=Path(str(cfg["fasta"]) + ".fai"),
                            pls=cfg["pls"], pels=cfg["pels"], dels=cfg["dels"], output_dir=dest)


def gnomad_pass(frame):
    cols = ["genome_ac", "genome_an", "genome_af", "genome_filters", "flags", "consequence"]
    require_columns(frame, cols, "gnomAD inputs")
    ac, an, af = (pd.to_numeric(frame[c], errors="coerce") for c in cols[:3])
    terms = frame.consequence.map(_tokens)
    return ((ac > 0) & (ac <= an) & np.isfinite(an) & (af > 0) & (af <= 1)
            & frame.genome_filters.isin(("", "[]", "PASS")) & frame["flags"].isin(("", "[]", "PASS"))
            & frame.consequence.notna()
            & ~frame.consequence.astype(str).str.strip().str.lower().isin([".", "na", "nan", "none", "null"])
            & ~terms.map(lambda t: bool(t & CODING_TERMS) or any("splice" in x for x in t)))


def run(args):
    from features.sequence import IndexedFasta
    from pathgn_io import resources, table, write_table
    from .contracts import normalize_chrom

    cfg = resources(args.resources)
    directory = Path(args.intervals) if args.intervals else cfg.get("intervals")
    if directory is None:
        raise ValueError("Supply --intervals or set intervals in the resource config.")
    intervals = {}
    for key in (*REGIONS, "coding", "splice"):
        path = next((directory / (key + ext) for ext in (".parquet", ".tsv")
                     if (directory / (key + ext)).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing {key}.parquet or {key}.tsv in {directory}")
        interval = table(path)[["chrom", "start0", "end0"]].copy()
        interval["chrom"] = interval.chrom.map(normalize_chrom)
        intervals[key] = interval
    frame = table(args.variants)
    fasta = IndexedFasta(cfg["fasta"])

    def fetch(chrom, start, end):
        return fasta.fetch(chrom if chrom in fasta.index else chrom.removeprefix("chr"), start, end)

    try:
        frame = annotate_scope(frame, intervals, fetch)
    finally:
        fasta.close()
    keep = frame.scope_pass & frame.ref_match
    if args.gnomad_qc:
        keep &= frame.kind.ne("unlabeled") | gnomad_pass(frame)
    print(f"Reference, scope and quality filters retained {int(keep.sum())}/{len(frame)} variants.")
    if not keep.any():
        raise ValueError("No in-scope variants with a matching reference allele.")
    write_table(args.out, annotate_regions(frame.loc[keep].reset_index(drop=True), intervals))
