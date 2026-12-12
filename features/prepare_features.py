"""Extract raw features, align both modalities by allele and fit SSL-only scaling."""
from pathlib import Path

import numpy as np
import pandas as pd

from pathgn_io import DIMS, dump_json, members, resources, unique_dir, write_table
from preprocessing.contracts import sha256_file
from preprocessing.split_dataset import check_partition


def extractor(view, cfg, device):
    if view == "gpn":
        from .gpn_msa import GPNExtractor
        return GPNExtractor(cfg["gpn_model"], cfg["gpn_msa"], device)
    from .ntv3 import NTExtractor
    return NTExtractor(cfg["ntv3_model"], cfg["fasta"], device)


def extract(args):
    from training.runtime import device_for
    frame = members(args.variants)
    if frame.empty or args.batch_size < 1:
        raise ValueError("Need input variants and a positive extraction batch size.")
    dest = unique_dir(args.out)
    model = extractor(args.view, resources(args.resources), device_for(args.device))
    a = np.lib.format.open_memmap(dest / (args.view + ".npy"), "w+", np.float32,
                                   (len(frame), DIMS[args.view]))
    try:
        for start in range(0, len(frame), args.batch_size):
            end = min(start + args.batch_size, len(frame))
            value = model.extract(frame.iloc[start:end])
            if value.shape != (end - start, DIMS[args.view]) or not np.isfinite(value).all():
                raise ValueError(f"Invalid {args.view} features at row {start}")
            a[start:end] = value
        a.flush()
        np.save(dest / "variant_key.npy", frame.variant_key.to_numpy(dtype=str), allow_pickle=False)
    finally:
        if hasattr(model, "fasta"):
            model.fasta.close()


def raw_view(path, view, wanted):
    path = Path(path)
    if path.is_dir():
        keys = np.load(path / "variant_key.npy", allow_pickle=False)
        matrix = np.load(path / (view + ".npy"), mmap_mode="r", allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as z:
            keys, matrix = z["variant_key"], z[view]
    if keys.ndim != 1 or keys.dtype.kind not in "SU":
        raise ValueError("variant_key must be a one-dimensional string array.")
    idx = pd.Index(keys.astype(str))
    if not idx.is_unique or not pd.Index(wanted).is_unique:
        raise ValueError(f"Duplicate variant keys in {view} lookup.")
    if matrix.shape != (len(idx), DIMS[view]) or matrix.dtype.kind != "f":
        raise ValueError(f"{view} needs a floating-point matrix of shape (N, {DIMS[view]}).")
    ix = idx.get_indexer(wanted)
    if (ix < 0).any():
        raise ValueError(f"Missing {(ix < 0).sum()} required {view} vectors.")
    return matrix, ix


def fit_stats(a, ssl_rows, chunk=4096):
    if not len(ssl_rows):
        raise ValueError("Cannot fit scaling without eligible SSL members.")
    count, mean, m2 = 0, np.zeros(a.shape[1], np.float64), np.zeros(a.shape[1], np.float64)
    for start in range(0, len(ssl_rows), chunk):
        block = a[ssl_rows[start:start + chunk]].astype(np.float64)
        size = len(block)
        bm = block.mean(0)
        delta = bm - mean
        total = count + size
        m2 += ((block - bm) ** 2).sum(0) + delta**2 * (count * size / total)
        mean += delta * (size / total)
        count = total
    variance = np.maximum(m2 / count, 0)
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, 1e-6)).astype(np.float32), variance


def standardize(values, stats, view):
    return (np.asarray(values, dtype=np.float32) - stats[view + "_mean"]) / stats[view + "_std"]


def load_stats(path):
    with np.load(path, allow_pickle=False) as z:
        result = {k: z[k] for k in z.files}
    for view, dim in DIMS.items():
        for key in ("mean", "std"):
            a = result[view + "_" + key]
            if a.shape != (dim,) or not np.isfinite(a).all() or (key == "std" and np.any(a <= 0)):
                raise ValueError(f"Invalid {view} normalization {key}.")
    return result


def align(args):
    frame = members(args.variants)
    check_partition(frame)
    dest = unique_dir(args.out)
    stats = {}
    ssl = frame.loc[frame.split.eq("ssl")].sort_values("variant_key").index.to_numpy()
    for view, dim in DIMS.items():
        a, ix = raw_view(getattr(args, view), view, frame.variant_key)
        out = np.lib.format.open_memmap(dest / (view + ".npy"), "w+", np.float32, (len(ix), dim))
        for start in range(0, len(ix), 4096):
            block = a[ix[start:start + 4096]]
            if not np.isfinite(block).all():
                raise ValueError(f"Nonfinite raw features in {view}.")
            out[start:start + len(block)] = block
        out.flush()
        mean, std, var = fit_stats(out, ssl)
        stats.update({view + "_mean": mean, view + "_std": std, view + "_variance": var})
        del a, out
    np.savez(dest / "normalization.npz", **stats)
    write_table(dest / "members.tsv", frame)
    files = ["members.tsv", "gpn.npy", "ntv3.npy", "normalization.npz"]
    dump_json(dest / "dataset.json", {"schema": 1, "raw_features": True,
              "fit_split": "ssl", "ssl_count": len(ssl), "sha256": {k: sha256_file(dest / k) for k in files}})
