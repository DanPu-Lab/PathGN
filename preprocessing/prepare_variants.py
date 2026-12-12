"""Canonicalize curated input tables. Rows outside the SNV contract are counted and removed."""
import pandas as pd

from pathgn_io import table, write_table
from .contracts import (_tokens, canonicalize_variants, filter_snv_candidates,
                        parse_binary_labels, require_columns)


def resolve_alts(raw, kind):
    require_columns(raw, ("chrom", "pos", "ref", "alt"), "Variant table")
    multi = raw.alt.astype(str).str.contains(",", regex=False)
    if not multi.any():
        return raw
    raw = raw.copy()
    if kind == "query":
        raw["alt"] = raw.alt.astype(str).str.split(",")
        return raw.explode("alt", ignore_index=True)
    require_columns(raw, ("source_alt_index",), "Multiallelic records with allele-specific evidence")
    for i in raw.index[multi]:
        alleles = str(raw.at[i, "alt"]).split(",")
        idx = pd.to_numeric(raw.at[i, "source_alt_index"], errors="coerce")
        if not (1 <= idx <= len(alleles) and idx == int(idx)):
            raise ValueError("Set source_alt_index to the 1-based ALT with the supplied evidence.")
        raw.at[i, "alt"] = alleles[int(idx) - 1]
    return raw


def clinical_labels(raw):
    """Select germline ClinVar P/LP and B/LB records and regulatory HGMD DM records."""
    required = ("source", "clinical_significance", "review_stars", "somatic_origin",
                "current_blb_conflict", "historical_blb_conflict")
    require_columns(raw, required, "Clinical evidence")
    frame, _ = filter_snv_candidates(raw)
    key = ["chrom", "pos", "ref", "alt"]
    source = frame.source.astype(str).str.strip().str.lower()
    terms = frame.clinical_significance.map(_tokens)
    stars = pd.to_numeric(frame.review_stars, errors="coerce").fillna(-1)
    positive = terms.map(lambda t: bool(t) and t <= {"pathogenic", "likely_pathogenic"})
    benign = terms.map(lambda t: bool(t) and t <= {"benign", "likely_benign"})
    has_benign = terms.map(lambda t: bool(t & {"benign", "likely_benign"}))
    clinvar = source.eq("clinvar")
    hgmd = source.eq("hgmd")
    if not (clinvar | hgmd).all():
        raise ValueError("Use one ClinVar or HGMD record per row.")
    if hgmd.any():
        require_columns(frame, ("hgmd_type",), "HGMD evidence")
        hgmd &= pd.to_numeric(frame.hgmd_type, errors="coerce").eq(3) & terms.map(lambda t: t == {"dm"})

    def flag(column):
        f = frame[column].astype(str).str.strip().str.lower().map(
            {"1": True, "true": True, "0": False, "false": False})
        if f.isna().any():
            raise ValueError(f"Provide 0 or 1 for {column} on each clinical record.")
        return f

    def any_record(mask):
        return mask.groupby([frame[c] for c in key], sort=False).transform("any")

    exclude = flag("somatic_origin") | frame.clinical_significance.str.contains("conflict", case=False, na=False)
    for col in ("source_label_conflict", "explicit_splice_evidence", "allele_ambiguous",
                "coding_flag", "protein_altering_flag", "splice_flag"):
        if col in frame:
            exclude |= flag(col)
    conflict = (flag("current_blb_conflict") | flag("historical_blb_conflict") | (clinvar & has_benign))
    exclude = any_record(exclude) | (any_record(hgmd | (clinvar & positive)) & any_record(conflict))
    accepted = ~exclude & (hgmd | (clinvar & stars.ge(1) & (positive | benign)))
    frame["label"] = (hgmd | (clinvar & positive)).astype(int)
    best = stars.where(clinvar, -1).groupby([frame[c] for c in key], sort=False).transform("max")
    return frame.loc[accepted & (hgmd | stars.eq(best))].copy()


def prepare_one(path, kind):
    raw = resolve_alts(table(path), kind)
    if "genome_build" in raw and not raw.genome_build.eq("GRCh38").all():
        raise ValueError("Input coordinates must use GRCh38.")
    if kind == "labeled" and "label" not in raw:
        raw = clinical_labels(raw)
    cols = ["chrom", "pos", "ref", "alt", "genome_build", "consequence", "molecular_consequence",
            "genome_ac", "genome_an", "genome_af", "genome_filters", "flags", "source"]
    if kind == "labeled":
        cols.append("label")
        raw = raw.copy()
        raw["label"] = parse_binary_labels(raw.label, "Each labeled input row needs label 0 or 1.")
    elif "label" in raw and raw.label.astype(str).str.strip().ne("").any():
        raise ValueError(f"Unexpected labels in {kind} input.")
    frame, excluded = filter_snv_candidates(raw[[c for c in cols if c in raw]])
    key = ["chrom", "pos", "ref", "alt"]
    if frame.empty:
        raise ValueError(f"No eligible {kind} SNVs.")
    if kind == "labeled" and frame.groupby(key).label.nunique().gt(1).any():
        raise ValueError("Conflicting labels for an identical variant.")
    if kind == "unlabeled":
        repeated = frame.loc[frame.duplicated(key, keep=False)]
        if not repeated.empty:
            for col in ("genome_filters", "flags", "genome_ac", "genome_an", "genome_af"):
                if col not in repeated:
                    continue
                value = (repeated[col].replace({"": "PASS", "[]": "PASS"}) if col in ("genome_filters", "flags")
                         else pd.to_numeric(repeated[col], errors="coerce"))
                counts = repeated.assign(_qc=value).groupby(key, sort=False)["_qc"].nunique(dropna=False)
                if counts.gt(1).any():
                    allele = ":".join(map(str, counts[counts.gt(1)].index[0]))
                    raise ValueError(f"Conflicting gnomAD {col} for {allele}. Resolve the duplicate input records.")
    dup = frame.duplicated(key, keep=False)
    if dup.any():
        group = frame.loc[dup].groupby(key, sort=False, dropna=False)
        for col in ("source", "consequence", "molecular_consequence"):
            if col in frame:
                frame.loc[dup, col] = group[col].transform(lambda s: "|".join(sorted(set(s.dropna().astype(str)) - {""})))
    frame = canonicalize_variants(frame.drop_duplicates(key))
    frame["kind"] = kind
    if "label" not in frame:
        frame["label"] = ""
    print(f"{kind}: {len(frame)} distinct SNVs, {len(excluded)} noncanonical rows removed")
    return frame


def run(args):
    if args.variants:
        if args.labeled or args.unlabeled:
            raise ValueError("Use --variants alone for an inference cohort.")
        frame = prepare_one(args.variants, "query")
    else:
        if not args.labeled or not args.unlabeled:
            raise ValueError("Training requires --labeled and --unlabeled.")
        labeled = prepare_one(args.labeled, "labeled")
        unlabeled = prepare_one(args.unlabeled, "unlabeled")
        positive_sites = set(labeled.loc[labeled.label.astype(int).eq(1), "site_key"])
        labeled = labeled.loc[labeled.label.astype(int).eq(1) | ~labeled.site_key.isin(positive_sites)]
        frame = pd.concat([labeled, unlabeled], ignore_index=True)
    if frame.empty:
        raise ValueError("No eligible input variants.")
    write_table(args.out, frame)
