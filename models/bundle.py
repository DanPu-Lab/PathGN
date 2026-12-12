"""Portable inference bundles contain relative tensor files, scaling and a compact recipe."""
from pathlib import Path

import numpy as np
import torch

from features.prepare_features import load_stats
from pathgn_io import DIMS, ROUTES, dump_json, read_json, unique_dir
from .pathgn import ARCHITECTURE, SupervisedFusionModel


def member(root, name):
    root = Path(root).resolve()
    relative = Path(name)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError("Bundle members must use paths relative to the manifest.")
    dest = (root / relative).resolve()
    if not dest.is_relative_to(root) or not dest.is_file():
        raise ValueError("Missing bundle member or path outside the bundle.")
    return dest


def save_bundle(dest, weights, meta, stats_path, recipe, threshold):
    dest = unique_dir(dest)
    weights = Path(weights)
    (dest / "weights").mkdir()
    entries = {}
    for region, rec in meta["models"].items():
        if region not in ("global", *ROUTES):
            raise ValueError("Unexpected model name.")
        name = f"weights/{region}.pt"
        state = torch.load(weights / (region + ".pt"), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise ValueError("Expected a tensor-only state dictionary.")
        torch.save(state, dest / name)
        entries[region] = {"file": name, "dropout": rec["dropout"]}
    stats = load_stats(stats_path)
    np.savez(dest / "normalization.npz", **{v + "_" + k: stats[v + "_" + k] for v in DIMS for k in ("mean", "std")})
    dump_json(dest / "bundle.json", {"schema": 1, "architecture": ARCHITECTURE, "input": meta["input"],
              "system": meta["system"], "seed": meta["seed"], "models": entries,
              "normalization": "normalization.npz", "calibration": recipe, "threshold": threshold})


def load_models(root, entries, device):
    if "global" not in entries or set(entries) - {"global", *ROUTES}:
        raise ValueError("Invalid model names in the bundle.")
    models = {}
    for r, rec in entries.items():
        model = SupervisedFusionModel(rec["dropout"])
        state = torch.load(member(root, rec["file"]), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        models[r] = model.eval().to(device)
    return models


def load_bundle(root, device):
    root = Path(root)
    spec = read_json(root / "bundle.json")
    if spec.get("schema") != 1 or spec.get("architecture") != ARCHITECTURE:
        raise ValueError("Unsupported PathGN bundle.")
    if spec["input"] not in ("both", *DIMS) or not np.isfinite(spec["threshold"]):
        raise ValueError("Invalid inference configuration.")
    recipe = spec["calibration"]
    if set(recipe["regions"]) not in (set(), set(ROUTES)):
        raise ValueError("Invalid active calibration routes.")
    expert_names = set(spec["models"]) - {"global"}
    if expert_names and expert_names != set(recipe["regions"]):
        raise ValueError("Expert weight files and calibrated routes differ.")
    for r in recipe["regions"]:
        if not 0 <= recipe["weights"][r] <= 1:
            raise ValueError(f"Invalid fusion weight for {r}.")
    for fit in [recipe["global"], *recipe["regions"].values()]:
        if not np.isfinite([fit["slope"], fit["intercept"]]).all() or fit["slope"] <= 0:
            raise ValueError("Invalid affine calibration parameters.")
    stats = load_stats(member(root, spec["normalization"]))
    return spec, load_models(root, spec["models"], device), stats
