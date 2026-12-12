from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ("promoter", "enhancer", "5utr", "3utr", "ncrna")
CONTEXT_COLUMNS = tuple(f"ctx_{region}" for region in REGIONS)
CANONICAL_CHROMS = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX", "chrY")
CODING_TERMS = frozenset({
    "coding_sequence_variant", "missense_variant", "synonymous_variant",
    "protein_altering_variant", "start_lost", "start_gained", "stop_gained",
    "stop_lost", "frameshift_variant", "inframe_insertion", "inframe_deletion",
    "start_retained_variant", "stop_retained_variant", "incomplete_terminal_codon_variant",
    "nonsense", "missense", "synonymous", "frameshift", "coding", "start_loss", "stop_loss",
})
NCRNA_TYPES = frozenset({"lncRNA", "miRNA", "misc_RNA", "rRNA", "scRNA", "snRNA",
                         "snoRNA", "ribozyme", "sRNA", "scaRNA", "vault_RNA"})
SPLICE_TERMS = frozenset({
    "splice_acceptor_variant", "splice_donor_variant", "splice_region_variant",
    "splice_donor_5th_base_variant", "splice_donor_region_variant", "splice_polypyrimidine_tract_variant",
})


class DataContractError(ValueError):
    pass


def require_file(path: Path, purpose: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {purpose}: {path}. Supply this resource in your local configuration.")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise DataContractError(f"{name} is missing required columns: {missing}")


def normalize_chrom(value: object) -> str:
    text = str(value).strip()
    return "chr" + (text[3:] if text[:3].lower() == "chr" else text).upper()


def filter_snv_candidates(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(frame, ("chrom", "pos", "ref", "alt"), "raw variants")
    frame = frame.copy()
    chrom = frame.chrom.map(normalize_chrom)
    pos = pd.to_numeric(frame.pos, errors="coerce")
    ref, alt = frame.ref.astype(str).str.upper(), frame.alt.astype(str).str.upper()
    valid = (chrom.isin(CANONICAL_CHROMS) & np.isfinite(pos) & pos.gt(0) & pos.eq(np.floor(pos))
             & ref.isin(list("ACGT")) & alt.isin(list("ACGT")) & ref.ne(alt))
    accepted, excluded = frame.loc[valid].copy(), frame.loc[~valid].copy()
    accepted["chrom"], accepted["pos"] = chrom.loc[valid], pos.loc[valid].astype(np.int64)
    accepted["ref"], accepted["alt"] = ref.loc[valid], alt.loc[valid]
    excluded["selection_reasons"] = "not_canonical_1based_snv"
    return accepted, excluded


def canonicalize_variants(frame: pd.DataFrame, *, candidates=False) -> pd.DataFrame:
    require_columns(frame, ("chrom", "pos", "ref", "alt"), "variants")
    result = frame.copy().reset_index(drop=True)
    result["chrom"] = result.chrom.map(normalize_chrom)
    numeric = pd.to_numeric(result.pos, errors="coerce")
    if not np.isfinite(numeric).all() or (numeric <= 0).any() or (numeric != np.floor(numeric)).any():
        raise DataContractError("Positions must be positive 1-based integers")
    result["pos"] = numeric.astype(np.int64)
    result["ref"] = result.ref.astype(str).str.upper()
    result["alt"] = result.alt.astype(str).str.upper()
    valid = (result.chrom.isin(CANONICAL_CHROMS) & result.ref.isin(list("ACGT"))
             & result.alt.isin(list("ACGT")) & result.ref.ne(result.alt))
    if not valid.all():
        raise DataContractError(f"Invalid canonical SNV rows: {result.index[~valid].tolist()[:10]}")
    if "genome_build" in result and not result.genome_build.eq("GRCh38").all():
        raise DataContractError("All members must use GRCh38")
    site = result.chrom + ":" + result.pos.astype(str)
    key = site + ":" + result.ref + ":" + result.alt
    if "variant_key" in result and not result.variant_key.eq(key).all():
        raise DataContractError("variant_key differs from chromosome/position/REF/ALT identity")
    if "site_key" in result and not result.site_key.eq(site).all():
        if "original_site_key" not in result:
            result["original_site_key"] = result.site_key
    result["site_key"] = site
    result["variant_key"] = key
    result["genome_build"] = "GRCh38"
    if not result.variant_key.is_unique:
        if (not candidates or "kind" not in result or not result.kind.isin(["labeled", "unlabeled"]).all()
                or result.duplicated(["kind", "variant_key"]).any()):
            raise DataContractError("Duplicate variant keys are not permitted within a cohort")
    return result


def validate_reference(frame: pd.DataFrame, fetch: Callable[[str, int, int], str]) -> pd.DataFrame:
    frame = canonicalize_variants(frame, candidates=True)
    observed = [fetch(row.chrom, row.pos - 1, row.pos).upper() for row in frame.itertuples()]
    return pd.DataFrame({"variant_key": frame.variant_key, "reference_base": observed,
                         "ref_match": np.asarray(observed) == frame.ref.to_numpy()})


def parse_binary_labels(series: pd.Series, message: str = "Labels must be 0 or 1.") -> pd.Series:
    text = series.astype(str).str.strip()
    numeric = pd.to_numeric(text, errors="coerce")
    if not numeric.isin([0, 1]).all():
        raise ValueError(message)
    return numeric.astype(np.int64)


def _tokens(value: object) -> set[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return set()
    return {token.strip("_ ") for token in re.split(r"[|,;/&]+", str(value).lower().replace(" ", "_").replace("-", "_"))
            if token.strip("_ ") and not token.startswith("so:")}
