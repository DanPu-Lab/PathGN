"""Two feature towers contribute four tokens to a Gram interaction block."""
from __future__ import annotations

import torch
from torch import nn


def project(input_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim),
                         nn.GELU(), nn.Dropout(dropout))


class WukongBlock(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.gram_norm = nn.LayerNorm(16)
        self.fm = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(128, 256), nn.ReLU())
        self.compression = nn.Linear(4, 2, bias=False)
        self.norm = nn.LayerNorm(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gram = (x @ x.transpose(1, 2)).flatten(1)
        interactions = self.fm(self.gram_norm(gram)).reshape(-1, 2, 128)
        compressed = self.compression(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x + torch.cat((interactions, compressed), dim=1))


class TokenFusion(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.g_tokens = nn.ModuleList(project(512, 128, dropout) for _ in range(2))
        self.n_tokens = nn.ModuleList(project(512, 128, dropout) for _ in range(2))
        self.blocks = nn.Sequential(WukongBlock(dropout))
        self.merge = project(1536, 512, dropout)

    def forward(self, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack([layer(g) for layer in self.g_tokens] +
                             [layer(n) for layer in self.n_tokens], dim=1)
        mixed = self.blocks(tokens).flatten(1)
        return self.merge(torch.cat((g, n, mixed), dim=-1))
