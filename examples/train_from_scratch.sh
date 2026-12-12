#!/usr/bin/env bash
set -euo pipefail
paper=0
if [[ "${1:-}" == --paper ]]; then paper=1; shift; fi
if (( $# < 4 )); then
    echo "Usage: bash train_from_scratch.sh [--paper] LABELED.tsv UNLABELED.tsv RESOURCES.json NEW_RUN_DIR [SEED ...]" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
labeled="$1"; unlabeled="$2"; resources="$3"; out="$4"; shift 4
if [[ -e "$out" ]]; then echo "Choose a new run directory: $out" >&2; exit 2; fi
mkdir -p "$out"
py="${PYTHON_BIN:-python}"
config="${TRAINING_CONFIG:-$repo/config/training.json}"
calibration="${CALIBRATION_CONFIG:-$repo/config/calibration.json}"
device="${DEVICE:-auto}"
run() { "$py" "$repo/run.py" "$@"; }
if (( $# == 0 )); then set -- 101 202 303; fi
if (( paper )); then
    MATCH_RATIO=10
    SSL_PER_STRATUM=20000
    GNOMAD_QC=1
    SAMPLING_STRATA="${SAMPLING_STRATA:-$repo/config/sampling_strata.json}"
fi

run prepare --labeled "$labeled" --unlabeled "$unlabeled" --out "$out/prepared.tsv"
if [[ -n "${INTERVALS:-}" ]]; then
    intervals="$INTERVALS"
else
    intervals="$out/intervals"
    run build-intervals --resources "$resources" --out "$intervals"
fi
annotation=(--variants "$out/prepared.tsv" --resources "$resources" --intervals "$intervals")
if [[ "${GNOMAD_QC:-0}" == 1 ]]; then annotation+=(--gnomad-qc); fi
run annotate "${annotation[@]}" --out "$out/annotated.tsv"
split=(--seed "${SPLIT_SEED:-101}")
if [[ -n "${SSL_PER_STRATUM:-}" ]]; then split+=(--ssl-per-stratum "$SSL_PER_STRATUM"); fi
if [[ -n "${ASSIGNMENTS:-}" ]]; then split+=(--assignments "$ASSIGNMENTS"); fi
if [[ -n "${BLOCK_ASSIGNMENTS:-}" ]]; then split+=(--block-assignments "$BLOCK_ASSIGNMENTS"); fi
if [[ -n "${MATCH_SEED:-}" ]]; then split+=(--match-seed "$MATCH_SEED"); fi
if [[ -n "${MATCH_RATIO:-}" ]]; then split+=(--match-ratio "$MATCH_RATIO"); fi
if [[ -n "${SAMPLING_STRATA:-}" ]]; then split+=(--sampling-strata "$SAMPLING_STRATA"); fi
run split --variants "$out/annotated.tsv" "${split[@]}" --out "$out/split.tsv"

gpn="${GPN_RAW:-$out/gpn}"; ntv3="${NTV3_RAW:-$out/ntv3}"
if [[ -z "${GPN_RAW:-}" ]]; then
    "${GPN_PYTHON:-$py}" "$repo/run.py" extract --view gpn --variants "$out/split.tsv" --resources "$resources" \
        --device "$device" --batch-size "${GPN_BATCH:-8}" --out "$gpn"
fi
if [[ -z "${NTV3_RAW:-}" ]]; then
    "${NTV3_PYTHON:-$py}" "$repo/run.py" extract --view ntv3 --variants "$out/split.tsv" --resources "$resources" \
        --device "$device" --batch-size "${NTV3_BATCH:-1}" --out "$ntv3"
fi
run align --variants "$out/split.tsv" --gpn "$gpn" --ntv3 "$ntv3" --out "$out/dataset"
calibrate=(--data "$out/dataset" --config "$calibration" --device "$device")
if [[ "${TUNE_WEIGHTS:-0}" == 1 ]]; then calibrate+=(--tune-weights); fi
metrics=()
for seed in "$@"; do
    dir="$out/seed$seed"
    run pretrain --data "$out/dataset" --config "$config" --seed "$seed" --device "$device" --out "$dir/ssl"
    run supervised --data "$out/dataset" --config "$config" --seed "$seed" --device "$device" --ssl "$dir/ssl" --out "$dir/supervised"
    run calibrate "${calibrate[@]}" --trained "$dir/supervised" --out "$dir/bundle"
    run predict --bundle "$dir/bundle" --variants "$out/split.tsv" --split test --gpn "$gpn" --ntv3 "$ntv3" \
        --device "$device" --out "$dir/test_predictions.tsv"
    run evaluate --variants "$out/split.tsv" --predictions "$dir/test_predictions.tsv" --out "$dir/test_metrics.json"
    metrics+=("$dir/test_metrics.json")
done
run summarize --metrics "${metrics[@]}" --out "$out/summary.tsv"
