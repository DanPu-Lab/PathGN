"""File contracts shared by the command-line stages."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.contracts import CONTEXT_COLUMNS, canonicalize_variants

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT / "config" / "training.json"
CALIBRATION = ROOT / "config" / "calibration.json"
ROUTES = ("promoter", "enhancer", "utr", "ncrna")
DIMS = {"gpn": 768, "ntv3": 1536}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resources(path):
    path = Path(path).resolve()
    cfg = read_json(path)
    return {k: (path.parent / v).resolve() for k, v in cfg.items() if v}


def table(path):
    path = Path(path)
    return (pd.read_parquet(path) if path.suffix == ".parquet" else
            pd.read_csv(path, sep="\t", keep_default_na=False, low_memory=False, float_precision="round_trip"))


def write_table(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")


def flag_columns(frame):
    values = {"0": False, "1": True, "false": False, "true": True}
    frame = frame.copy()
    for col in CONTEXT_COLUMNS:
        if col not in frame:
            raise ValueError(f"Missing {col}. Run annotate first.")
        f = frame[col].astype(str).str.lower().map(values)
        if f.isna().any():
            raise ValueError(f"{col} must contain only 0/1 or true/false")
        frame[col] = f.astype(bool)
    return frame


def members(path, *, candidates=False):
    return flag_columns(canonicalize_variants(table(path), candidates=candidates))


def masks(frame):
    return {r: ((frame.ctx_5utr | frame.ctx_3utr) if r == "utr" else frame["ctx_" + r]).to_numpy(bool)
            for r in ROUTES}


def unique_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {path}")
    return path
