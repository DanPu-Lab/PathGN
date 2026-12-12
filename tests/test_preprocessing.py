"""Small examples for chromosome names, splice consequences and duplicate QC records."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from features.sequence import IndexedFasta, fetch_nt_window, reverse_complement
from preprocessing.annotate_regions import annotate_scope, gnomad_pass
from preprocessing.contracts import CONTEXT_COLUMNS, DataContractError, parse_binary_labels
from preprocessing.matching import match_negatives
from preprocessing.prepare_variants import prepare_one
from preprocessing.references import build_context_reference


class PreprocessingTests(unittest.TestCase):
    def test_mixed_chromosome_names_keep_the_same_intervals(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gtf, fai, bed, empty = (root / name for name in ("ref.gtf", "ref.fai", "enh.bed", "empty.bed"))
            empty.write_text("")
            attrs = ('gene_id "g"; transcript_id "t"; gene_type "protein_coding"; '
                     'transcript_type "protein_coding"; tag "GENCODE_Primary"; tag "MANE_Select";')
            for fc, gc, bc in (("chr1", "chr1", "chr1"), ("1", "chr1", "1"),
                               ("chr1", "1", "chr1"), ("1", "1", "1")):
                with self.subTest(fai=fc, gtf=gc, bed=bc):
                    fai.write_text(f"{fc}\t750\t0\t50\t51\n")
                    gtf.write_text(f"{gc}\tGENCODE\ttranscript\t51\t100\t.\t-\t.\t{attrs}\n")
                    bed.write_text(f"{bc}\t59\t68\n")
                    out = build_context_reference(gtf=gtf, fai=fai, pls=empty, pels=bed,
                                                  dels=empty, output_dir=root / "intervals")
                    self.assertEqual(out["enhancer"][["chrom", "start0", "end0"]].values.tolist(),
                                     [["chr1", 59, 68]])
                    self.assertEqual(out["promoter"][["chrom", "start0", "end0"]].values.tolist(),
                                     [["chr1", 100, 750]])

    def test_splice_annotations_apply_outside_reference_intervals(self):
        terms = ["splice_donor_variant", "intron_variant&splice_donor_5th_base_variant",
                 "splice_donor_region_variant", "splice_polypyrimidine_tract_variant", "intron_variant"]
        variants = pd.DataFrame({"chrom": "1", "pos": range(1, len(terms) + 1), "ref": "A", "alt": "C",
                                 "consequence": terms})
        empty = pd.DataFrame(columns=["chrom", "start0", "end0"])
        out = annotate_scope(variants, {"coding": empty, "splice": empty}, lambda *args: "A")
        self.assertEqual(out.scope_pass.tolist(), [False, False, False, False, True])

    def test_unlabeled_qc_must_agree_in_either_row_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.tsv"
            for field, values in (("genome_filters", ["PASS", "FAIL"]), ("flags", ["[]", "flagged"]),
                                  ("genome_ac", ["1", "2"]), ("genome_an", ["10", "20"]),
                                  ("genome_af", ["0.1", "0.2"])):
                for a, b in (values, values[::-1]):
                    with self.subTest(field=field, first=a):
                        path.write_text(f"chrom\tpos\tref\talt\t{field}\n1\t50\tA\tC\t{a}\nchr1\t50\tA\tC\t{b}\n")
                        with self.assertRaisesRegex(ValueError, f"Conflicting gnomAD {field} for chr1:50:A:C"):
                            prepare_one(path, "unlabeled")
            path.write_text("chrom\tpos\tref\talt\tgenome_filters\tgenome_af\n"
                            "1\t50\tA\tC\tPASS\t0.10\nchr1\t50\tA\tC\t[]\t0.1\n")
            self.assertEqual(prepare_one(path, "unlabeled").variant_key.tolist(), ["chr1:50:A:C"])

    def test_scope_combines_both_consequence_columns_without_mutating(self):
        variants = pd.DataFrame({
            "chrom": ["chr1", "chr1", "chr1"],
            "pos": [10, 20, 30],
            "ref": ["A", "A", "A"],
            "alt": ["C", "C", "C"],
            "molecular_consequence": ["", "missense_variant", "intron_variant"],
            "consequence": ["splice_donor_region_variant", "", "intron_variant"],
        })
        empty = pd.DataFrame(columns=["chrom", "start0", "end0"])
        out = annotate_scope(variants, {"coding": empty, "splice": empty}, lambda *args: "A")
        self.assertEqual(out.scope_pass.tolist(), [False, False, True])
        self.assertEqual(out.molecular_consequence.tolist(), ["", "missense_variant", "intron_variant"])

    def test_iupac_bases_normalized_in_nt_window(self):
        with tempfile.TemporaryDirectory() as folder:
            fa = Path(folder) / "iupac.fa"
            fa.write_bytes(b">chr1\nARCYKMSW\n")
            Path(str(fa) + ".fai").write_text("chr1\t8\t6\t8\t9\n")
            fasta = IndexedFasta(fa)
            try:
                seq = fetch_nt_window(fasta, "chr1", 0)
                self.assertEqual(seq[4096:4104], "ANCNNNNN")
                self.assertEqual(len(reverse_complement(seq)), 8192)
            finally:
                fasta.close()

    def test_sampling_strata_normalizes_chromosome_names(self):
        rows = [
            {"chrom": "chr1", "pos": 100, "ref": "A", "alt": "C", "label": 1,
             **{c: c == "ctx_promoter" for c in CONTEXT_COLUMNS},
             "context_signature": "promoter", "global_only": False},
            {"chrom": "chr1", "pos": 200, "ref": "A", "alt": "G", "label": 0,
             **{c: c == "ctx_promoter" for c in CONTEXT_COLUMNS},
             "context_signature": "promoter", "global_only": False},
        ]
        frame = pd.DataFrame(rows)
        pairs = match_negatives(frame, {"1": "train"}, ratio=1, seed=7)
        self.assertEqual(len(pairs), 1)
        with self.assertRaises(DataContractError):
            match_negatives(frame, {"1": "train", "chr1": "test"}, ratio=1, seed=7)

    def test_binary_label_parsing_accepts_float_formatted_zero_one(self):
        self.assertEqual(parse_binary_labels(pd.Series(["0", "1", "0.0", "1.0"])).tolist(), [0, 1, 0, 1])
        for bad in ([""], ["0.5"], ["2"], [True]):
            with self.assertRaises(ValueError):
                parse_binary_labels(pd.Series(bad))

    def test_gnomad_empty_consequence_and_quality_evidence(self):
        f = pd.DataFrame({"genome_ac": [1, 0, 1, 1, 1, 1], "genome_an": 10, "genome_af": .1,
                          "genome_filters": "PASS", "flags": ["", "[]", "", "bad", "", ""],
                          "consequence": ["", "intron_variant", "splice_region_variant",
                                          "intron_variant", None, "missense_variant"]})
        self.assertEqual(gnomad_pass(f).tolist(), [True, False, False, False, False, False])

    def test_clinical_evidence_and_allele_resolution(self):
        def record(pos, **changes):
            r = dict(chrom="1", pos=pos, ref="A", alt="C", source="ClinVar", review_stars=1,
                     clinical_significance="Pathogenic", somatic_origin=0, hgmd_type="",
                     current_blb_conflict=0, historical_blb_conflict=0, molecular_consequence="")
            return {**r, **changes}
        rows = [record(1, review_stars=0), record(2, historical_blb_conflict=1),
                record(3, clinical_significance="Benign"), record(3), record(4, somatic_origin=1),
                record(5, source="HGMD", clinical_significance="DM", hgmd_type=3),
                record(6, source="HGMD", clinical_significance="DM", hgmd_type=2),
                record(7, molecular_consequence="old"), record(7, review_stars=3, molecular_consequence="new"),
                record(8, clinical_significance="Benign/Likely_benign", alt="G,T", source_alt_index=2),
                record(9, current_blb_conflict=1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clinical.tsv"
            pd.DataFrame(rows).to_csv(path, index=False, sep="\t")
            d = prepare_one(path, "labeled")
            self.assertEqual(d.pos.tolist(), [5, 7, 8])
            self.assertEqual(d.label.tolist(), [1, 1, 0])
            self.assertEqual(d.alt.tolist(), ["C", "C", "T"])
            self.assertEqual(d.molecular_consequence.tolist(), ["", "new", ""])
            pd.DataFrame([record(10, alt="C,G")]).drop(columns=["label"], errors="ignore").to_csv(
                path, index=False, sep="\t")
            self.assertEqual(prepare_one(path, "query").alt.tolist(), ["C", "G"])
            with self.assertRaisesRegex(ValueError, "source_alt_index"):
                prepare_one(path, "labeled")
