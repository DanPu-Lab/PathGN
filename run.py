"""Command-line entry point for training, evaluating, and running PathGN."""
import argparse
from importlib import import_module
from pathlib import Path

from pathgn_io import CALIBRATION, TRAINING

COMMANDS = {}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def cmd(name, target, description):
        COMMANDS[name] = target.split(":")
        return sub.add_parser(name, description=description, help=description,
                              formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    def path(c, flag, help, required=True, default=None):
        c.add_argument("--" + flag, type=Path, required=required, default=default, help=help)

    def out(c, help="Output TSV file"):
        path(c, "out", help)

    def device(c):
        c.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")

    def training(c):
        path(c, "data", "Prepared dataset directory from align")
        path(c, "config", "Training configuration", False, TRAINING)
        c.add_argument("--seed", type=int, default=101, help="Training seed")
        device(c)

    c = cmd("prepare", "preprocessing.prepare_variants:run", "Prepare GRCh38 SNVs from labeled, clinical-evidence or query tables")
    for k in ("labeled", "unlabeled", "variants"):
        path(c, k, "Input TSV (use --variants alone for new variants)", False)
    out(c)
    c = cmd("build-intervals", "preprocessing.annotate_regions:build", "Build interval tables from GENCODE v49 and SCREEN v4")
    path(c, "resources", "Local resource configuration")
    out(c, "New interval directory")
    c = cmd("annotate", "preprocessing.annotate_regions:run", "Check reference alleles, remove coding/splice rows and annotate regions")
    path(c, "variants", "Prepared variants")
    path(c, "resources", "Local resource configuration")
    path(c, "intervals", "Interval directory override", False)
    c.add_argument("--gnomad-qc", action="store_true", help="Apply genome AC/AN/AF, PASS, flags and consequence rules to unlabeled rows")
    out(c)
    c = cmd("split", "preprocessing.split_dataset:run", "Assign genomic blocks and select isolated SSL variants")
    path(c, "variants", "Annotated training candidates")
    path(c, "assignments", "Optional supervised variant_key/split TSV", False)
    path(c, "block-assignments", "TSV with base_block_id, block_group, split", False)
    path(c, "sampling-strata", "Chromosome-to-stratum JSON or chrom/split TSV for matching", False)
    c.add_argument("--match-seed", type=int, default=20260902, help="Control sampling seed")
    c.add_argument("--match-ratio", type=int, help="Optional benign controls per positive (paper: 10)")
    c.add_argument("--ssl-per-stratum", type=int, help="Optional quota per primary region (paper: 20000)")
    c.add_argument("--seed", type=int, default=101, help="Data preparation seed, independent of model seeds")
    out(c)
    c = cmd("extract", "features.prepare_features:extract", "Extract one frozen raw feature modality")
    path(c, "variants", "Annotated variants or split table")
    path(c, "resources", "Local resource config (weights and reference inputs)")
    c.add_argument("--view", choices=("gpn", "ntv3"), required=True)
    c.add_argument("--batch-size", type=int, default=1, help="Variants per extraction batch")
    device(c)
    out(c, "New feature directory")
    c = cmd("align", "features.prepare_features:align", "Align raw features by variant key and fit SSL-only normalization")
    path(c, "variants", "Split table")
    for v in ("gpn", "ntv3"):
        path(c, v, f"Raw {v} feature directory or NPZ")
    out(c, "New prepared dataset directory")
    c = cmd("pretrain", "training.pretrain:run", "Pretrain the shared VICReg encoder")
    training(c)
    out(c, "New SSL checkpoint directory")
    c = cmd("supervised", "training.supervised:run", "Fit global and regional predictors and select validation checkpoints")
    training(c)
    path(c, "ssl", "Same-seed SSL stage directory for PathGN or global-ssl", False)
    systems = ("pathgn", "global", "global-rc", "global-ssl", "sup", "both-input", "gpn-only", "ntv3-only")
    c.add_argument("--system", choices=systems, default="pathgn")
    out(c, "New supervised stage directory")
    c = cmd("calibrate", "training.calibrate:run", "Fit validation calibration and export a compact prediction bundle")
    path(c, "data", "Prepared dataset directory")
    path(c, "trained", "Supervised stage directory")
    path(c, "config", "Calibration configuration", False, CALIBRATION)
    c.add_argument("--tune-weights", action="store_true", help="Reselect expert weights by regional validation AP on a 0.05 grid")
    device(c)
    out(c, "New bundle directory")
    c = cmd("predict", "inference.predict:run", "Score an annotated variant table using an inference bundle")
    path(c, "bundle", "Trained PathGN bundle directory")
    path(c, "variants", "Annotated variants or split table")
    for v in ("gpn", "ntv3"):
        path(c, v, f"Raw {v} feature directory or NPZ", False)
    c.add_argument("--split", choices=("train", "validation", "test", "ssl"), help="Optional subset of a split input table")
    c.add_argument("--batch-size", type=int, default=1024)
    device(c)
    out(c)
    c = cmd("evaluate", "evaluation.metrics:run", "Evaluate predictions by key, overall and by biological region")
    path(c, "variants", "Annotated labeled reference or split table")
    path(c, "predictions", "Prediction TSV")
    c.add_argument("--split", choices=("train", "validation", "test"), default="test",
                   help="Evaluation subset if the reference contains a split column")
    out(c, "Metrics JSON")
    c = cmd("summarize", "evaluation.metrics:summarize_runs", "Summarize test metrics across independent training seeds")
    c.add_argument("--metrics", type=Path, nargs="+", required=True, help="One metrics JSON per seed")
    out(c, "Mean and sample SD by region")
    c = cmd("ablate", "evaluation.ablations:run", "Retrain controls on the same data and evaluate on held-out variants")
    path(c, "data", "Prepared dataset directory")
    path(c, "config", "Training configuration", False, TRAINING)
    path(c, "calibration", "Calibration configuration", False, CALIBRATION)
    c.add_argument("--systems", choices=(*systems, "random-sup"), nargs="+", default=["global", "sup", "both-input", "gpn-only", "ntv3-only"])
    c.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    c.add_argument("--partition-seeds", nargs="+", type=int, default=[11, 22, 33])
    path(c, "random-assignments", "Reuse an ablate assignments directory with seed11.tsv, seed22.tsv and seed33.tsv", False)
    c.add_argument("--tune-weights", action="store_true", help="Select weights on validation separately for each system")
    device(c)
    out(c, "New ablation experiment directory")
    c = cmd("compare", "evaluation.bootstrap:run", "Estimate paired differences by resampling genomic blocks")
    path(c, "variants", "Labeled variant table with block_group")
    c.add_argument("--a", nargs="+", type=Path, required=True, help="System A prediction TSVs, one per training seed")
    c.add_argument("--b", nargs="+", type=Path, required=True, help="Matched system B files in the same seed order, or one fixed comparator")
    c.add_argument("--replicates", type=int, default=2000)
    c.add_argument("--seed", type=int, default=101)
    c.add_argument("--split", default="test", choices=("train", "validation", "test"))
    out(c, "Paired bootstrap JSON")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    module, function = COMMANDS[args.command]
    getattr(import_module(module), function)(args)
