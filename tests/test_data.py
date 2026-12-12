import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from features.prepare_features import fit_stats, raw_view, standardize
from pathgn_io import flag_columns, masks, resources
from preprocessing.annotate_regions import interval_membership
from preprocessing.contracts import CONTEXT_COLUMNS, canonicalize_variants
from preprocessing.prepare_variants import prepare_one
from preprocessing.split_dataset import assign_groups, away_from, check_partition, groups_for


class DataTests(unittest.TestCase):
    def test_duplicate_and_conflicting_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "input.tsv"
            p.write_text("chrom\tpos\tref\talt\tlabel\n1\t50\ta\tc\t1\nchr1\t50\tA\tC\t1\n", encoding="utf-8")
            d = prepare_one(p, "labeled")
            self.assertEqual(list(d.variant_key), ["chr1:50:A:C"])
            with p.open("a") as f:
                f.write("1\t50\tA\tC\t0\n")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                prepare_one(p, "labeled")

    def test_bed_coordinates_and_nested_intervals(self):
        v = pd.DataFrame({"chrom": "chr1", "pos": [10, 11, 14, 20, 21]})
        intervals = pd.DataFrame({"chrom": ["chr1", "chr1"], "start0": [10, 12], "end0": [20, 13]})
        self.assertEqual(interval_membership(v, intervals).tolist(), [False, True, True, True, False])

    def test_group_distance_and_cross_block_window(self):
        x = pd.DataFrame({"chrom": "chr1", "pos": [999999, 1000001, 3000000, 3008192]})
        grp, _ = groups_for(x)
        self.assertEqual(grp[0], grp[1])
        self.assertNotEqual(grp[2], grp[3])
        q = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "pos": [18191, 18192, 10001]})
        ref = pd.DataFrame({"chrom": ["chr1"], "pos": [10000]})
        self.assertEqual(away_from(q, ref).tolist(), [False, True, True])

    @staticmethod
    def frame():
        variants = pd.DataFrame({"chrom": ["chr1", "chr2", "chr3", "chr1"],
                                 "pos": [10000, 10000, 10000, 20000], "ref": "A", "alt": "C",
                                 "split": ["train", "validation", "test", "ssl"],
                                 "kind": ["labeled", "labeled", "labeled", "unlabeled"], "label": [0, 1, 0, ""]})
        for col in CONTEXT_COLUMNS:
            variants[col] = col == "ctx_promoter"
        return canonicalize_variants(variants)

    def test_ssl_block_site_and_window_exclusion(self):
        f = self.frame()
        check_partition(f)
        for chrom, pos in [("chr1", 10000), ("chr2", 90000), ("chr1", 2500000)]:
            bad = f.copy()
            bad.loc[3, ["chrom", "pos", "alt"]] = [chrom, pos, "T"]
            bad = canonicalize_variants(bad.drop(columns=["site_key", "variant_key"]))
            with self.assertRaises(ValueError):
                check_partition(bad)
        f.loc[0, ["chrom", "pos"]] = ["chr1", 500000]
        f.loc[1, ["chrom", "pos"]] = ["chr1", 1000001]
        f.loc[3, ["chrom", "pos"]] = ["chr1", 999999]
        f = canonicalize_variants(f.drop(columns=["site_key", "variant_key"]))
        with self.assertRaisesRegex(ValueError, "windows intersect"):
            check_partition(f)

    def test_seeded_split_stable_under_reordering(self):
        f = pd.concat([self.frame().iloc[:2]] * 12, ignore_index=True)
        f["block_group"] = [f"grp{i // 2}" for i in range(len(f))]
        a = assign_groups(f, 7)
        b = assign_groups(f.sample(frac=1, random_state=0), 7)
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertEqual(set(a), {"train", "validation", "test"})

    def test_ssl_population_scaling_only(self):
        a = np.array([[1, 8], [3, 8], [999, -999]], dtype=np.float32)
        mean, std, var = fit_stats(a, [0, 1], chunk=1)
        np.testing.assert_allclose(mean, [2, 8])
        np.testing.assert_allclose(var, [1, 0])
        np.testing.assert_allclose(std, [1, .001])
        out = standardize(a[:2], {"gpn_mean": mean, "gpn_std": std}, "gpn")
        np.testing.assert_allclose(out, [[-1, 0], [1, 0]])

    def test_keyed_feature_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.npz"
            a = np.tile(np.array([[1.], [2.]], np.float32), (1, 768))
            np.savez(p, variant_key=["b", "a"], gpn=a)
            v, ix = raw_view(p, "gpn", ["a", "b"])
            self.assertEqual(v[ix, 0].tolist(), [2., 1.])
            with self.assertRaisesRegex(ValueError, "Missing"):
                raw_view(p, "gpn", ["c"])
            np.savez(p, variant_key=["a", "a"], gpn=a)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                raw_view(p, "gpn", ["a"])

    def test_flags_and_resources(self):
        f = self.frame()
        for c in CONTEXT_COLUMNS:
            f[c] = "0"
        f["ctx_3utr"] = "true"
        f["ctx_5utr"] = "1"
        self.assertTrue(masks(flag_columns(f))["utr"].all())
        f["ctx_ncrna"] = "unknown"
        with self.assertRaises(ValueError):
            flag_columns(f)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "example.json"
            p.write_text('{"fasta": "ref/demo.fa"}')
            self.assertEqual(resources(p)["fasta"], (p.parent / "ref/demo.fa").resolve())
