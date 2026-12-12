"""Run an end-to-end CLI smoke test on a small synthetic CPU dataset in a fresh directory."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.make_demo import generate
from run import COMMANDS, build_parser


def smoke(out):
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty smoke-test directory.")
    fx, result = out / "fixtures", out / "run"
    generate(fx, ROOT / "config/training.json")
    result.mkdir(parents=True)
    parser = build_parser()

    def call(stage, **kwargs):
        argv = [stage]
        for key, value in kwargs.items():
            argv += ["--" + key.replace("_", "-"), str(value)]
        args = parser.parse_args(argv)
        module, fn = COMMANDS[stage]
        getattr(importlib.import_module(module), fn)(args)

    res, iv, split, data = fx / "resources.local.json", result / "intervals", result / "split.tsv", result / "dataset"
    call("prepare", labeled=fx / "labeled.tsv", unlabeled=fx / "unlabeled.tsv", out=result / "prepared.tsv")
    call("build-intervals", resources=res, out=iv)
    call("annotate", variants=result / "prepared.tsv", resources=res, intervals=iv, out=result / "annotated.tsv")
    call("split", variants=result / "annotated.tsv", seed=101, out=split)
    raw = dict(gpn=fx / "gpn.npz", ntv3=fx / "ntv3.npz")
    call("align", variants=split, **raw, out=data)
    params = dict(data=data, config=fx / "training.demo.json", seed=101, device="cpu")
    call("pretrain", **params, out=result / "ssl")
    call("supervised", **params, ssl=result / "ssl", out=result / "supervised")
    call("calibrate", data=data, trained=result / "supervised", device="cpu", out=result / "bundle")
    call("predict", bundle=result / "bundle", variants=split, split="test", **raw, device="cpu", out=result / "test.tsv")
    call("evaluate", variants=split, predictions=result / "test.tsv", out=result / "metrics.json")
    call("prepare", variants=fx / "query.tsv", out=result / "query.tsv")
    call("annotate", variants=result / "query.tsv", resources=res, intervals=iv, out=result / "query_annotated.tsv")
    call("predict", bundle=result / "bundle", variants=result / "query_annotated.tsv", **raw, device="cpu", out=result / "new_scores.tsv")
    pred = pd.read_csv(result / "new_scores.tsv", sep="\t")
    assert len(pred) == 9 and set(pred.route) == {"promoter", "promoter|enhancer", "global"}
    assert np.isfinite(pred.probability).all() and pred.probability.between(0, 1).all()
    assert (pred.prediction == (pred.probability >= pred.threshold)).all()
    metrics = json.loads((result / "metrics.json").read_text(encoding="utf-8"))
    assert all(metrics[r]["n"] > 0 for r in ("promoter", "enhancer", "utr", "ncrna", "outside"))
    print("CPU smoke test passed, including held-out evaluation and nine new variants.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    smoke(p.parse_args().out)
