"""Score annotated variants using raw features and a trained PathGN bundle."""
import numpy as np

from features.prepare_features import raw_view
from models.bundle import load_bundle
from models.routing import probabilities
from pathgn_io import DIMS, ROUTES, masks, members, write_table
from training.runtime import device_for, input_batch, logits


def predict_logits(models, batch, frame_masks, n, batch_size):
    g = logits(models["global"], batch, np.arange(n), batch_size)
    experts = {}
    for r in ROUTES:
        if r not in models:
            continue
        rows = np.flatnonzero(frame_masks[r])
        z = np.zeros(n, dtype=np.float64)
        z[rows] = logits(models[r], batch, rows, batch_size)
        experts[r] = z
    return g, experts or None


def score(spec, trained, batch, frame, frame_masks, batch_size):
    g, ex = predict_logits(trained, batch, frame_masks, len(frame), batch_size)
    p = probabilities(g, ex, frame_masks, spec["calibration"])
    out = frame[["variant_key", "chrom", "pos", "ref", "alt"]].copy()
    active = list(spec["calibration"]["regions"])
    out["route"] = ["|".join(r for r in active if frame_masks[r][i]) or "global" for i in range(len(p))]
    out["probability"] = p
    out["prediction"] = (p >= spec["threshold"]).astype(np.int8)
    out["threshold"] = spec["threshold"]
    return out


def run(args):
    device = device_for(args.device)
    frame = members(args.variants)
    if args.split:
        if "split" not in frame:
            raise ValueError("--split requires a table with split assignments.")
        frame = frame.loc[frame.split.eq(args.split)].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No input variants to predict.")
    spec, trained, stats = load_bundle(args.bundle, device)
    if spec["system"] == "random-sup":
        raise ValueError("Random-partition scoring requires experimental assignments. Use ablate for this control.")
    arr, ix = {}, {}
    for v in DIMS:
        if spec["input"] in ("both", v):
            path = getattr(args, v)
            if path is None:
                raise ValueError(f"This model requires raw --{v} features.")
            arr[v], ix[v] = raw_view(path, v, frame.variant_key)
    batch = lambda rows: input_batch(arr, stats, rows, device, spec["input"], ix)
    write_table(args.out, score(spec, trained, batch, frame, masks(frame), args.batch_size))


def predict_split(bundle, data, split, device, batch_size=1024):
    spec, trained, stats = load_bundle(bundle, device)
    ix = data.indices(split)
    frame = data.frame.iloc[ix].reset_index(drop=True)
    frame_masks = {r: data.routes[r][ix] for r in ROUTES}
    batch = lambda rows: input_batch(data.arrays, stats, ix[rows], device, spec["input"])
    return score(spec, trained, batch, frame, frame_masks, batch_size)
