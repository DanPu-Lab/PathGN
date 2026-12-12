import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from evaluation.ablations import aggregate, fixed_routes, random_routes
from evaluation.bootstrap import run as compare
from pathgn_io import ROUTES, masks, write_table
from preprocessing.contracts import CONTEXT_COLUMNS, REGIONS, canonicalize_variants
from preprocessing.matching import match_negatives
from preprocessing.split_dataset import check_partition, partition, run as split


class ExperimentTests(unittest.TestCase):
    @staticmethod
    def candidates():
        rows = []
        for chrom in ("chr1", "chr2", "chr3", "chr4"):
            for j, r in enumerate(REGIONS):
                for k, kind in enumerate(("labeled", "labeled", "unlabeled", "unlabeled")):
                    flags = {"ctx_" + s: s == r or (r == "5utr" and s == "promoter") for s in REGIONS}
                    rows.append(dict(chrom=chrom, pos=20000 + 200*j + k, ref="A", alt="C", kind=kind,
                                     label=k if k < 2 else "", **flags))
        return canonicalize_variants(pd.DataFrame(rows))

    def test_primary_stratum_quota_with_fixed_assignments(self):
        d = self.candidates()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_table(root/"v.tsv", d)
            sup = d[d.kind == "labeled"][["variant_key", "chrom"]].copy()
            sup["split"] = sup.chrom.map({"chr1": "train", "chr2": "train", "chr3": "validation", "chr4": "test"})
            write_table(root/"fixed.tsv", sup[["variant_key", "split"]])
            opt = SimpleNamespace(variants=root/"v.tsv", out=root/"out.tsv", assignments=root/"fixed.tsv",
                                  seed=19, match_ratio=None, sampling_strata=None, ssl_per_stratum=2)
            split(opt)
            q = pd.read_csv(opt.out, sep="\t")
            ssl = q[q.split == "ssl"]
            self.assertEqual(ssl.ssl_stratum.value_counts().to_dict(), dict.fromkeys(REGIONS, 2))
            self.assertTrue(ssl.loc[ssl.ctx_5utr & ssl.ctx_promoter, "ssl_stratum"].eq("5utr").all())
            self.assertEqual(set(ssl.chrom) - {"chr1", "chr2"}, set())
            opt.ssl_per_stratum = 100
            with self.assertRaisesRegex(ValueError, "eligible SSL variants"):
                split(opt)

    def test_matched_negatives_are_unique(self):
        d = self.candidates()
        f = d[d.kind == "labeled"].copy()
        f["label"] = f.label.astype(int)
        f["context_signature"] = ["|".join(r for r in REGIONS if row["ctx_"+r]) for _, row in f.iterrows()]
        f["global_only"] = ~f[list(CONTEXT_COLUMNS)].any(axis=1)
        for col in CONTEXT_COLUMNS:
            f[col] = col == "ctx_promoter"
        f["context_signature"] = "promoter"
        pairs = match_negatives(f, dict.fromkeys(f.chrom, "train"), ratio=1, seed=7)
        self.assertTrue(pairs.negative_variant_key.is_unique)
        self.assertEqual(set(pairs.positive_variant_key), set(f.loc[f.label.eq(1), "variant_key"]))
        self.assertFalse(set(pairs.negative_variant_key) & set(pairs.positive_variant_key))

    def test_random_partition_preserves_degrees_and_totals(self):
        f = self.candidates()
        f["split"] = np.where(f.kind.eq("unlabeled"), "ssl", np.where(f.chrom.eq("chr3"), "test", "train"))
        original = masks(f)
        shuffled = random_routes(SimpleNamespace(frame=f), original, 11)
        a = np.stack([original[r] for r in ROUTES], axis=1)
        b = np.stack([shuffled[r] for r in ROUTES], axis=1)
        np.testing.assert_equal(a.sum(1), b.sum(1))
        for s in ("train", "test", "ssl"):
            ix = f.split.eq(s)
            np.testing.assert_equal(a[ix].sum(0), b[ix].sum(0))
        self.assertTrue((a != b).any())

    def test_paired_bootstrap_joins_keys_and_excludes_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f = pd.DataFrame({"variant_key": list("abcdef"), "label": [0,1]*3,
                              "block_group": [0,0,1,1,2,2], "split": "test"})
            p = pd.DataFrame({"variant_key": list("abcdef"), "probability": [.2,.3,.4,.9,.7,.8]})
            write_table(d/"f.tsv", f)
            write_table(d/"a.tsv", p)
            p.loc[0, "probability"] = np.nan
            write_table(d/"b.tsv", p.iloc[::-1])
            args = SimpleNamespace(variants=d/"f.tsv", a=[d/"a.tsv"], b=[d/"b.tsv"], seed=2,
                                   replicates=20, split="test", out=d/"result.json")
            compare(args)
            result = json.loads(args.out.read_text())
            self.assertEqual(result["matched_variants"], 5)
            self.assertEqual(result["results"]["AUPRC"]["ci95"], [0., 0.])

    def test_pretraining_only_blocks_and_fixed_assignments(self):
        d = self.candidates()
        extra = d[(d.kind == "unlabeled") & (d.chrom == "chr1")].copy()
        extra["pos"] += 2_000_000
        d = pd.concat([d, extra], ignore_index=True).drop(columns=["variant_key", "site_key"])
        d = canonicalize_variants(d)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = pd.DataFrame({"base_block_id": ["1:0", "chr2:0", "chr3:0", "chr4:0", "chr1:2"],
                              "block_group": ["a", "b", "c", "d", "e"],
                              "split": ["train", "train", "validation", "test", "train"]})
            opt = SimpleNamespace(assignments=None, block_assignments=root/"blocks.tsv",
                                  seed=19, match_ratio=None, sampling_strata=None, ssl_per_stratum=None)
            write_table(opt.block_assignments, b)
            result = partition(d, opt)
            new = result.base_block_id.eq("chr1:2")
            self.assertEqual(int(new.sum()), len(extra))
            self.assertTrue(result.loc[new, "split"].eq("ssl").all())
            self.assertTrue(result.loc[new, "block_group"].eq("e").all())
            result.loc[new, "block_split"] = "test"
            with self.assertRaisesRegex(ValueError, "training block"):
                check_partition(result)
            b.loc[4, "split"] = "validation"
            write_table(opt.block_assignments, b)
            self.assertNotIn("chr1:2", partition(d, opt).base_block_id.values)
            b.loc[4, "block_group"] = "a"
            write_table(opt.block_assignments, b)
            with self.assertRaisesRegex(ValueError, "one valid partition"):
                partition(d, opt)
            opt.block_assignments = None
            self.assertEqual(partition(d, opt).base_block_id.eq("chr1:2").sum(), len(extra))

    def test_unmatched_controls_remain_eligible_for_pretraining(self):
        rows = []
        for chrom in ("chr1", "chr2", "chr3"):
            for pos, label, kind in [(1000, 1, "labeled"), (2000, 0, "labeled"), (3000, 0, "labeled"),
                                     (2000, "", "unlabeled"), (3000, "", "unlabeled")]:
                rows.append(dict(chrom=chrom, pos=pos, ref="A", alt="C", kind=kind, label=label,
                                 global_only=False, context_signature="promoter",
                                 **{c: c == "ctx_promoter" for c in CONTEXT_COLUMNS}))
        d = canonicalize_variants(pd.DataFrame(rows), candidates=True)
        opt = SimpleNamespace(assignments=None, block_assignments=None, seed=19,
                              match_ratio=1, sampling_strata=None, ssl_per_stratum=None)
        r = partition(d, opt)
        self.assertEqual(len(r[r.split.eq("ssl")]), 1)
        self.assertTrue(r.variant_key.is_unique)
        self.assertFalse(r.loc[r.split.eq("ssl"), "site_key"].isin(r.loc[r.split.ne("ssl"), "site_key"]).any())

    def test_random_mapping_replay_and_partition_sd(self):
        frame = self.candidates()
        frame["split"] = np.where(frame.kind.eq("unlabeled"), "ssl", "train")
        data = SimpleNamespace(frame=frame)
        original = masks(frame)
        generated = random_routes(data, original, 11)
        saved = frame[["variant_key"]].copy()
        for r in ROUTES:
            saved["assigned_" + r] = generated[r]
        saved = saved.loc[frame.split.ne("ssl")].iloc[::-1].copy()
        restored = fixed_routes(data, original, saved)
        for r in ROUTES:
            np.testing.assert_equal(restored[r], generated[r])
        saved.iloc[0, 1] = not saved.iloc[0, 1]
        with self.assertRaisesRegex(ValueError, "expert count"):
            fixed_routes(data, original, saved)
        records = pd.DataFrame({"system": ["random-sup-11"]*2 + ["random-sup-22"]*2,
                                "region": "all", "AUPRC": [.1, .5, .5, .9]})
        _, combined = aggregate(records)
        self.assertAlmostEqual(combined.AUPRC_mean.item(), .5)
        self.assertAlmostEqual(combined.AUPRC_std.item(), np.std([.3, .7], ddof=1))
