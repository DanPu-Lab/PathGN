"""Frozen GPN-MSA embeddings for paired human alleles on both strands."""
import numpy as np


class GPNExtractor:
    def __init__(self, model_path, msa_path, device):
        import torch
        import gpn.model
        from gpn.data import GenomeMSA, ReverseComplementer, Tokenizer
        from transformers import AutoModel
        self.torch = torch
        self.device = torch.device(device)
        self.msa = GenomeMSA(str(msa_path), in_memory=False)
        self.tokenizer, self.complementer = Tokenizer(), ReverseComplementer()
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True).eval().to(self.device)
        self.model.requires_grad_(False)

    def extract(self, rows):
        torch = self.torch
        chroms = []
        for chrom in rows.chrom.astype(str):
            candidates = (chrom, chrom[3:] if chrom.startswith("chr") else "chr" + chrom)
            found = next((value for value in candidates if value in self.msa.data), None)
            if found is None:
                raise KeyError("Chromosome not in MSA: " + chrom)
            chroms.append(found)
        starts, ends = rows.pos.to_numpy(np.int64) - 65, rows.pos.to_numpy(np.int64) + 63
        for chrom, start, end in zip(chroms, starts, ends):
            if start < 0 or end > self.msa.data[chrom].shape[0]:
                raise ValueError("GPN window extends beyond MSA")
        forward, reverse = self.msa.get_msa_batch_fwd_rev(np.asarray(chroms), starts, ends, tokenize=True)
        refs = np.array([np.frombuffer(value.encode("ascii"), dtype="S1") for value in rows.ref])
        alts = np.array([np.frombuffer(value.encode("ascii"), dtype="S1") for value in rows.alt])
        deltas = []
        for msa, center, ref, alt in ((forward, 64, refs, alts), (reverse, 63, self.complementer(refs), self.complementer(alts))):
            ids = msa[:, :, 0].astype(np.int64).copy()
            if not np.array_equal(ids[:, center], self.tokenizer(ref.flatten())):
                raise ValueError("GPN-MSA REF mismatch")
            alt_ids = ids.copy()
            alt_ids[:, center] = self.tokenizer(alt.flatten())
            aux = torch.from_numpy(msa[:, :, 1:].copy()).to(self.device)
            with torch.inference_mode():
                ref_hidden = self.model(input_ids=torch.from_numpy(ids).to(self.device), aux_features=aux).last_hidden_state.float()
                alt_hidden = self.model(input_ids=torch.from_numpy(alt_ids).to(self.device), aux_features=aux).last_hidden_state.float()
            deltas.append(alt_hidden - ref_hidden)
        result = (0.5 * (deltas[0] + deltas[1].flip(1))).half().cpu()
        if tuple(result.shape) != (len(rows), 128, 768):
            raise ValueError("Unexpected GPN hidden shape")
        return result.float().mean(1).numpy().astype(np.float32)
