"""Read prepared inputs and make standardized batches for one model at a time."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from features.prepare_features import load_stats, standardize
from pathgn_io import DIMS, masks, members, read_json
from preprocessing.split_dataset import check_partition


def device_for(name):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    return device


class Dataset:
    def __init__(self, path):
        self.path = Path(path)
        info = read_json(self.path / "dataset.json")
        if info.get("schema") != 1 or info.get("raw_features") is not True or info.get("fit_split") != "ssl":
            raise ValueError("Expected a dataset produced by the align stage.")
        self.identity = hashlib.sha256(json.dumps(info["sha256"], sort_keys=True).encode()).hexdigest()
        self.frame = members(self.path / "members.tsv")
        check_partition(self.frame)
        self.routes = masks(self.frame)
        self.stats = load_stats(self.path / "normalization.npz")
        self.arrays = {v: np.load(self.path / (v + ".npy"), mmap_mode="r", allow_pickle=False) for v in DIMS}
        if any(a.shape != (len(self.frame), DIMS[v]) for v, a in self.arrays.items()):
            raise ValueError("Prepared feature shape does not match the variants.")
        self.labels = pd.to_numeric(self.frame.label, errors="coerce").to_numpy(dtype=np.float32)

    def indices(self, split, region=None):
        active = self.frame.split.eq(split).to_numpy()
        if region:
            active &= self.routes[region]
        return np.flatnonzero(active)

    def batch(self, rows, device, mode):
        return input_batch(self.arrays, self.stats, rows, device, mode)


def input_batch(arrays, stats, rows, device, mode="both", indices=None):
    if mode not in ("both", "gpn", "ntv3"):
        raise ValueError("Invalid input mode.")
    result = []
    for view, dim in DIMS.items():
        if mode in ("both", view):
            ix = rows if indices is None else indices[view][rows]
            a = standardize(arrays[view][ix], stats, view)
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite standardized {view} inputs.")
            result.append(torch.from_numpy(a).to(device))
        else:
            result.append(torch.zeros((len(rows), dim), device=device))
    return result


@torch.inference_mode()
def logits(model, batch, rows, batch_size=1024):
    model.eval()
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    parts = [model(*batch(rows[i:i + batch_size])).cpu().numpy() for i in range(0, len(rows), batch_size)]
    return np.concatenate(parts).astype(np.float64) if parts else np.empty(0, dtype=np.float64)


def cpu_state(model):
    return {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
