from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .interfuse import TokenFusion, project

ARCHITECTURE = "pathgn_wukong_l1_v1"
GPN_DIM = 768
NT_DIM = 1536
SUPERVISED_PARAMETER_COUNT = 4_768_425


class ViewTower(nn.Module):
    def __init__(self, input_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.LayerNorm(1024), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(1024, 512), nn.LayerNorm(512), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VectorBackbone(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        if not 0 <= float(dropout) < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.gpn_tower = ViewTower(GPN_DIM, dropout)
        self.ntv3_tower = ViewTower(NT_DIM, dropout)
        self.fuser = TokenFusion(dropout)
        self.final_project = project(512, 512, dropout)

    def features(self, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return self.final_project(self.fuser(self.gpn_tower(g), self.ntv3_tower(n)))

    def forward(self, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return self.features(g, n)


class SupervisedFusionModel(VectorBackbone):
    def __init__(self, dropout: float):
        super().__init__(dropout)
        self.head = nn.Linear(512, 1)

    def forward(self, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(g, n)).squeeze(-1)


class SSLModel(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.backbone = VectorBackbone(dropout)
        self.projection = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256),
                                        nn.GELU(), nn.Linear(256, 128))

    def forward(self, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return self.projection(self.backbone(g, n))


def transfer_backbone(model: SupervisedFusionModel,
                      ssl_state: Mapping[str, torch.Tensor]) -> dict:
    mapped = {key[len("backbone."):]: value for key, value in ssl_state.items()
              if key.startswith("backbone.")}
    target = model.state_dict()
    expected = {key for key in target if not key.startswith("head.")}
    if set(mapped) != expected:
        raise ValueError(f"Incomplete backbone transfer: missing={sorted(expected-set(mapped))}, "
                         f"unexpected={sorted(set(mapped)-expected)}")
    for key, value in mapped.items():
        if value.shape != target[key].shape or value.dtype != target[key].dtype:
            raise ValueError(f"Backbone tensor shape/dtype mismatch: {key}")
    before = {key: value.detach().clone() for key, value in model.head.state_dict().items()}
    target.update(mapped)
    model.load_state_dict(target, strict=True)
    if not all(torch.equal(value, before[key]) for key, value in model.head.state_dict().items()):
        raise RuntimeError("Backbone transfer unexpectedly changed the classifier")
    return {"mapped_backbone_tensors": len(mapped), "head_preserved": True,
            "loading": "strict_complete_state"}


def set_towers_trainable(model: SupervisedFusionModel, trainable: bool) -> None:
    for name, parameter in model.named_parameters():
        if name.startswith(("gpn_tower.", "ntv3_tower.")):
            parameter.requires_grad_(trainable)
