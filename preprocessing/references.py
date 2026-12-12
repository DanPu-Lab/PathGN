"""Build GRCh38 scope and region intervals from GENCODE and SCREEN."""
from __future__ import annotations

import gzip
import re
from pathlib import Path
import pandas as pd
from .contracts import CANONICAL_CHROMS, NCRNA_TYPES, DataContractError, require_file, sha256_file, write_json, normalize_chrom


def build_scope_reference(gtf: Path, output_dir: Path) -> dict[str, pd.DataFrame]:
    from collections import defaultdict

    require_file(gtf, "GENCODE GTF for exclusion scope")
    coding, splice, exons = [], [], defaultdict(list)
    opener = gzip.open if str(gtf).endswith(".gz") else open
    pattern = re.compile(r'([^ ;]+)\s+"([^"]*)"\s*;')
    with opener(gtf, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or normalize_chrom(fields[0]) not in CANONICAL_CHROMS:
                continue
            attrs = dict(pattern.findall(fields[8]))
            if attrs.get("gene_type") != "protein_coding" and attrs.get("transcript_type") != "protein_coding":
                continue
            chrom, start, end, strand = normalize_chrom(fields[0]), int(fields[3]), int(fields[4]), fields[6]
            if fields[2].lower() in {"cds", "start_codon", "stop_codon", "selenocysteine"}:
                coding.append((chrom, start - 1, end))
            transcript = attrs.get("transcript_id", "").split(".")[0]
            if fields[2] == "exon" and transcript:
                exons[transcript].append((chrom, start, end, strand))
    for records in exons.values():
        records.sort(key=lambda row: (row[0], row[1], row[2]))
        for left, right in zip(records, records[1:]):
            chrom, _, left_end, strand = left
            right_chrom, right_start, _, right_strand = right
            if chrom != right_chrom or strand != right_strand or left_end >= right_start:
                continue
            bounds = ((right_start - 6, right_start + 2), (left_end, left_end + 20)) if strand == "-" else (
                (left_end - 2, left_end + 6), (right_start - 20, right_start))
            splice.extend((chrom, max(0, start - 1), end) for start, end in bounds if end > 0)
    result = {"coding": pd.DataFrame(coding, columns=["chrom", "start0", "end0"]),
              "splice": pd.DataFrame(splice, columns=["chrom", "start0", "end0"])}
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for kind, table in result.items():
        table.drop_duplicates().to_parquet(Path(output_dir) / f"{kind}.parquet", index=False)
    write_json(Path(output_dir) / "scope_contract.json", {"gtf_sha256": sha256_file(gtf),
               "coordinates": "0-based half-open", "coding_features": ["CDS", "start_codon", "stop_codon", "selenocysteine"],
               "source_rule": "all protein-coding transcripts; strand-aware splice windows"})
    return result


def build_context_reference(*, gtf: Path, fai: Path, pls: Path, pels: Path, dels: Path,
                            output_dir: Path) -> dict[str, pd.DataFrame]:
    for name, path in {"GENCODE GTF": gtf, "genome FAI": fai, "SCREEN PLS": pls, "SCREEN pELS": pels, "SCREEN dELS": dels}.items():
        require_file(path, name)
    sizes = pd.read_csv(fai, sep="\t", header=None, usecols=[0, 1], dtype={0: str})
    sizes[0] = sizes[0].map(normalize_chrom)
    sizes = sizes.loc[sizes[0].isin(CANONICAL_CHROMS)]
    if sizes.groupby(0)[1].nunique().gt(1).any():
        raise DataContractError("Conflicting lengths for the same chromosome in the FASTA index.")
    lengths = sizes.set_index(0)[1].to_dict()
    attr_pattern = re.compile(r'([^ ;]+)\s+"([^"]*)"\s*;')

    def records():
        opener = gzip.open if str(gtf).endswith(".gz") else open
        with opener(gtf, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 9:
                    continue
                fields[0] = normalize_chrom(fields[0])
                if fields[0] not in CANONICAL_CHROMS:
                    continue
                pairs = attr_pattern.findall(fields[8])
                attrs = dict((key, value) for key, value in pairs if key != "tag")
                yield fields, attrs, [value for key, value in pairs if key == "tag"]

    primary, candidates = {}, []
    for fields, attrs, tags in records():
        if fields[2] != "transcript" or not attrs.get("transcript_id"):
            continue
        row = {**attrs, "chrom": fields[0], "start1": int(fields[3]), "end1": int(fields[4]), "strand": fields[6]}
        if "GENCODE_Primary" in tags:
            primary[attrs["transcript_id"]] = row
        if attrs.get("gene_type") == "protein_coding" and "mRNA_start_NF" not in tags and ({"MANE_Select", "Ensembl_canonical"} & set(tags)):
            candidates.append({**row, "priority": 0 if "MANE_Select" in tags else 1})
    if not primary or not candidates:
        raise DataContractError("GENCODE GTF contains no eligible primary transcripts/promoter candidates")
    promoter = pd.DataFrame(candidates).sort_values(["gene_id", "priority", "transcript_id"], kind="stable").drop_duplicates("gene_id")
    promoter = promoter.loc[promoter.chrom.isin(lengths)].copy()
    if promoter.empty:
        raise DataContractError("No promoter candidate chromosomes match the FASTA index")
    promoter["start0"] = [max(0, row.start1 - 1 - 1000) if row.strand == "+" else row.end1 for row in promoter.itertuples()]
    promoter["end0"] = [row.start1 - 1 if row.strand == "+" else min(lengths[row.chrom], row.end1 + 1000) for row in promoter.itertuples()]
    promoter = promoter.loc[promoter.end0.gt(promoter.start0)].copy()
    pc = {key for key, row in primary.items() if row.get("gene_type") == "protein_coding"}
    nc = {key for key, row in primary.items() if row.get("gene_type") in NCRNA_TYPES
          and not any(token in (row.get("gene_type", "") + "|" + row.get("transcript_type", "")).lower()
                      for token in ("pseudogene", "tec", "artifact", "retained_intron"))}
    cds, utr_records, nc_records = {}, [], []
    for fields, attrs, _ in records():
        transcript = attrs.get("transcript_id", "")
        start, end, feature = int(fields[3]), int(fields[4]), fields[2]
        if feature == "CDS" and transcript in pc:
            bounds = cds.setdefault(transcript, [start, end])
            bounds[0], bounds[1] = min(bounds[0], start), max(bounds[1], end)
        elif feature == "UTR" and transcript in pc:
            utr_records.append((transcript, start, end))
        elif feature == "exon" and transcript in nc:
            nc_records.append({**primary[transcript], "start0": start - 1, "end0": end, "exon_number": attrs.get("exon_number", "")})
    utr = []
    for transcript, start, end in utr_records:
        if transcript not in cds:
            continue
        row, (cds_start, cds_end) = primary[transcript], cds[transcript]
        upstream, downstream = end < cds_start, start > cds_end
        if not (upstream or downstream):
            continue
        region = "5utr" if (upstream and row["strand"] == "+") or (downstream and row["strand"] == "-") else "3utr"
        utr.append({**row, "start0": start - 1, "end0": end, "utr_type": region})

    def bed(path):
        columns = ["chrom", "start0", "end0"]
        try:
            table = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], names=columns,
                                comment="#", dtype={"chrom": str})
        except pd.errors.EmptyDataError:
            table = pd.DataFrame(columns=columns)
        table["chrom"] = table.chrom.map(normalize_chrom)
        return table.loc[table.chrom.isin(CANONICAL_CHROMS)]

    utr_table = pd.DataFrame(utr, columns=list(next(iter(primary.values()))) + ["start0", "end0", "utr_type"])
    result = {"promoter": pd.concat([promoter, bed(pls)], ignore_index=True),
              "enhancer": pd.concat([bed(pels), bed(dels)], ignore_index=True),
              "5utr": utr_table.loc[utr_table.utr_type.eq("5utr")], "3utr": utr_table.loc[utr_table.utr_type.eq("3utr")],
              "ncrna": pd.DataFrame(nc_records, columns=list(next(iter(primary.values()))) + ["start0", "end0", "exon_number"])}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for region, table in result.items():
        table.to_parquet(output_dir / f"{region}.parquet", index=False)
    write_json(output_dir / "resource_hashes.json", {name: sha256_file(path) for name, path in {"gtf": gtf, "fai": fai, "pls": pls, "pels": pels, "dels": dels}.items()})
    return result
