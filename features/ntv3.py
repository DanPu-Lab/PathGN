"""Frozen NTv3 embeddings for paired human alleles on both strands."""
import numpy as np

from .sequence import IndexedFasta, fetch_nt_window, reverse_complement


class NTExtractor:
    def __init__(self, model_path, fasta_path, device):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device = torch, torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True,
                                               trust_remote_code=True, torch_dtype=torch.float32).eval().to(self.device)
        self.model.requires_grad_(False)
        self.fasta = IndexedFasta(fasta_path)

    def _paired(self, refs, alts):
        torch = self.torch
        seqs = [sequence for pair in zip(refs, alts) for sequence in pair]
        encoded = self.tokenizer(seqs, add_special_tokens=False, padding=False, return_tensors="pt")
        species = self.model.encode_species(["human"] * len(seqs)).to(self.device)
        with torch.inference_mode():
            embedding = self.model(input_ids=encoded["input_ids"].to(self.device), species_ids=species, output_track=False).embedding
            if embedding.shape[1:] != (8192, 1536):
                raise ValueError("NT model does not expose the required base-resolution embedding")
            return (embedding[1::2].float() - embedding[0::2].float())[:, 3584:4608].cpu()

    def extract(self, rows):
        refs, alts = [], []
        for row in rows.itertuples(index=False):
            sequence = fetch_nt_window(self.fasta, str(row.chrom), int(row.pos) - 1)
            if sequence[4096] != row.ref:
                raise ValueError("NT FASTA REF mismatch: " + str(row.variant_key))
            refs.append(sequence)
            alts.append(sequence[:4096] + row.alt + sequence[4097:])
        forward = self._paired(refs, alts)
        reverse = self._paired(list(map(reverse_complement, refs)), list(map(reverse_complement, alts))).flip(1)
        positional = (0.5 * (forward + reverse)).half()
        return positional[:, 448:576].float().numpy().mean(1, dtype=np.float32)
