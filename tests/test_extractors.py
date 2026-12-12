"""Exercise strand, reference and window conventions using tiny stand-ins for the frozen models."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from features.gpn_msa import GPNExtractor
from features.ntv3 import NTExtractor
from features.sequence import IndexedFasta, fetch_nt_window, reverse_complement


class SequenceTests(unittest.TestCase):
    def test_fasta_bounds_padding_and_line_wrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "input.fa"
            p.write_bytes(b">chr1\nACGT\nTGCA\n")
            Path(str(p) + ".fai").write_text("chr1\t8\t6\t4\t5\n")
            fasta = IndexedFasta(p)
            try:
                self.assertEqual(fasta.fetch("chr1", 2, 6), "GTTG")
                seq = fetch_nt_window(fasta, "1", 0)
                self.assertEqual((len(seq), seq[4095:4100]), (8192, "NACGT"))
                self.assertEqual(reverse_complement("ACN"), "NGT")
            finally:
                fasta.close()

    def test_gpn_two_orientations(self):
        g = object.__new__(GPNExtractor)
        g.torch, g.device = torch, torch.device("cpu")
        codes = {b"A": 1, b"C": 2, b"G": 4, b"T": 9}
        comps = {b"A": b"T", b"T": b"A", b"C": b"G", b"G": b"C"}
        g.tokenizer = np.vectorize(codes.__getitem__, otypes=[np.int64])
        g.complementer = np.vectorize(comps.__getitem__, otypes=["S1"])
        def get(chrom, start, end, tokenize):
            self.assertEqual((chrom[0], start[0], end[0], tokenize), ("chr1", 35, 163, True))
            forward = np.ones((1, 128, 2), np.uint8)
            reverse = np.full((1, 128, 2), 9, np.uint8)
            return forward, reverse
        g.msa = SimpleNamespace(data={"chr1": np.empty((300, 1))}, get_msa_batch_fwd_rev=get)
        g.model = lambda input_ids, aux_features: SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1).expand(-1, -1, 768))
        f = pd.DataFrame([dict(chrom="1", pos=100, ref="A", alt="C")])
        np.testing.assert_allclose(g.extract(f), np.full((1, 768), -2/128))
        with self.assertRaisesRegex(ValueError, "REF mismatch"):
            g.extract(f.assign(ref="G"))

    def test_nt_two_strands_and_central_pooling(self):
        n = object.__new__(NTExtractor)
        class Fasta:
            index = {"chr1": (20000, 0, 80, 81)}
            def fetch(self, chrom, start, end):
                return "A" * (end - start)
        n.fasta = Fasta()
        seen = []
        def paired(refs, alts):
            seen.append((refs, alts))
            out = torch.full((1, 1024, 1536), 100.)
            out[:, 448:576] = 3. if len(seen) == 1 else 5.
            return out
        n._paired = paired
        f = pd.DataFrame([dict(chrom="chr1", pos=10000, ref="A", alt="C", variant_key="chr1:10000:A:C")])
        np.testing.assert_allclose(n.extract(f), np.full((1, 1536), 4.))
        self.assertEqual(seen[0][1][0][4096], "C")
        self.assertEqual(seen[1][1][0][4095], "G")
        self.assertEqual(seen[1][0][0], "T"*8192)
        with self.assertRaisesRegex(ValueError, "REF mismatch"):
            n.extract(f.assign(ref="G"))

    def test_nt_base_resolution_crop(self):
        n = object.__new__(NTExtractor)
        n.torch, n.device = torch, torch.device("cpu")
        def tokenize(seqs, **kwargs):
            self.assertEqual(seqs, ["AA", "AC"])
            self.assertFalse(kwargs["add_special_tokens"])
            return {"input_ids": torch.zeros((2, 2), dtype=torch.long)}
        n.tokenizer = tokenize
        class Model:
            def encode_species(self, species):
                assert species == ["human", "human"]
                return torch.zeros(len(species), dtype=torch.long)
            def __call__(self, input_ids, species_ids, output_track):
                assert not output_track
                pos = torch.arange(8192, dtype=torch.float32)
                x = torch.stack([pos*0, pos]).unsqueeze(-1).expand(-1, -1, 1536)
                return SimpleNamespace(embedding=x)
        n.model = Model()
        x = n._paired(["AA"], ["AC"])
        self.assertEqual(tuple(x.shape), (1, 1024, 1536))
        self.assertEqual((x[0, 0, 0].item(), x[0, -1, 0].item()), (3584., 4607.))
