"""Predict PathGN scores from a TSV of GRCh38 noncoding SNVs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from pathgn_io import ROOT, resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("variants", nargs="?", type=Path, help="TSV with chrom, pos, ref and alt")
    source.add_argument("--demo", action="store_true", help="Run a CPU example with synthetic features")
    parser.add_argument("--out", type=Path, default=Path("predictions.tsv"))
    parser.add_argument("--resources", type=Path, default=ROOT / "config/resources.local.json")
    parser.add_argument("--bundle", type=Path, default=ROOT / "weights")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--gpn", type=Path, help="Use cached GPN-MSA features")
    parser.add_argument("--ntv3", type=Path, help="Use cached NTv3 features")
    args = parser.parse_args()

    if not args.demo and not args.variants.is_file():
        parser.error(f"Input file not found: {args.variants}")
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new file with --out.")
    if not args.demo and not args.resources.is_file():
        parser.error("Copy config/resources.example.json to config/resources.local.json and set the paths.")
    if not (args.bundle / "bundle.json").is_file():
        parser.error(f"Missing model in {args.bundle}. Pass a PathGN model directory with --bundle.")

    def run(*items, python=sys.executable):
        subprocess.run([python, ROOT / "run.py", *items], check=True)

    with TemporaryDirectory(prefix="pathgn-") as tmp:
        work = Path(tmp)
        if args.demo:
            from examples.make_demo import generate
            demo = work / "demo"
            generate(demo, ROOT / "config/training.json")
            args.variants = demo / "query.tsv"
            args.resources = demo / "resources.local.json"
            args.gpn, args.ntv3 = demo / "gpn.npz", demo / "ntv3.npz"
            args.device = "cpu"

        prepared, annotated = work / "prepared.tsv", work / "annotated.tsv"
        run("prepare", "--variants", args.variants, "--out", prepared)
        intervals = resources(args.resources).get("intervals", work / "intervals")
        if not intervals.exists():
            intervals.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=intervals.parent) as stage:
                cache = Path(stage) / "intervals"
                run("build-intervals", "--resources", args.resources, "--out", cache)
                cache.rename(intervals)
        elif not any(intervals.iterdir()):
            run("build-intervals", "--resources", args.resources, "--out", intervals)
        run("annotate", "--variants", prepared, "--resources", args.resources,
            "--intervals", intervals, "--out", annotated)

        inputs = []
        for view in ("gpn", "ntv3"):
            path = getattr(args, view)
            if path is None:
                path = work / view
                run("extract", "--view", view, "--variants", annotated,
                    "--resources", args.resources, "--device", args.device, "--out", path,
                    python=os.environ.get(view.upper() + "_PYTHON") or sys.executable)
            inputs.extend(["--" + view, path])

        run("predict", "--bundle", args.bundle, "--variants", annotated,
            *inputs, "--device", args.device, "--out", args.out)
    print(f"Predictions saved to {args.out}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
