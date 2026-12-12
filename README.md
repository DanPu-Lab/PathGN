# PathGN

Train PathGN on human GRCh38 noncoding SNVs and score new variants. Supply your own data and reference files. Training creates the model weights.

## Install and run the CPU demo

Use Python 3.10–3.12. Run commands from the repository root. On Windows, use WSL for Bash and sequence extraction. In PowerShell, replace the `source` command with `.\.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/smoke_test.py --out runs/demo
```

The demo uses synthetic variants and cached features. Open `runs/demo/run/metrics.json` and `runs/demo/run/new_scores.tsv`. Use a new output directory for each run.

## Prepare inputs

Use tab-separated files with a header. Positions are 1-based. Supply one GRCh38 allele per row. For a comma-separated ALT, give the 1-based `source_alt_index` for each allele-specific record.

| File | Columns |
| --- | --- |
| [Labeled candidates](examples/labeled_variants.tsv) | `chrom pos ref alt label`, with 1 for pathogenic and 0 for benign. Include `source` for split balancing. Use precurated germline labels. |
| [Unlabeled variants](examples/unlabeled_variants.tsv) or new queries | `chrom pos ref alt` |
| Additional fields for unfiltered gnomAD v4.1.1 candidates | `genome_ac genome_an genome_af genome_filters flags consequence`. Empty flags, `[]` and `PASS` mean no flags. Exclude records with unknown quality. |

For clinical evidence without a `label` column, supply `source` (ClinVar or HGMD), `clinical_significance`, `review_stars`, and 0/1 flags `somatic_origin`, `current_blb_conflict`, `historical_blb_conflict`. For ClinVar (7 July 2026), use terms such as `Likely_pathogenic` or `Benign` (at least one star). For HGMD Professional 2026.2, set `hgmd_type` to 3 and `clinical_significance` to `DM`. Include `molecular_consequence` or `consequence` for coding and splice exclusions.

```bash
cp config/resources.example.json config/resources.local.json
```

Edit [the resource paths](config/resources.example.json) in the copy. Paths resolve relative to the JSON file. Supply GRCh38 FASTA with its `.fai`, [GENCODE v49](https://www.gencodegenes.org/human/release_49.html) GTF and [SCREEN v4](https://screen.encodeproject.org/) PLS, pELS and dELS BED files. [Set up GPN-MSA and NTv3](features/RESOURCES.md) or use cached raw features below.

## Train and evaluate

```bash
bash examples/train_from_scratch.sh --paper data/labeled.tsv data/unlabeled.tsv \
  config/resources.local.json runs/study
```

`--paper` filters gnomAD, matches 10 distinct controls per positive using [chromosome strata](config/sampling_strata.json), and samples 20,000 eligible variants per pretraining stratum. Omit `--paper` for prefiltered, matched inputs with no sampling quota. Each expert needs both labels in training and validation.

[Training](config/training.json) uses seeds 101, 202 and 303. Append `101` to run one seed. [Calibration](config/calibration.json) uses the paper's fusion weights by default. Set `TUNE_WEIGHTS=1` to select new weights by validation AP. See `runs/study/summary.tsv` for the mean and sample SD and `runs/study/seed101/` for the model `bundle/`, `test_predictions.tsv` and `test_metrics.json`.

Set optional environment variables before training, e.g. `export BLOCK_ASSIGNMENTS=data/blocks.tsv`.

| Variable | Input |
| --- | --- |
| `BLOCK_ASSIGNMENTS` | TSV with `base_block_id`, `block_group`, `split`. Block IDs start at `chr1:0` for positions 1–1,000,000. Include training blocks used only for pretraining. |
| `ASSIGNMENTS` | Optional supervised TSV with `variant_key` and `split` (`train`, `validation`, `test`). |
| `GPN_RAW`, `NTV3_RAW` | Two NPZ files with string `variant_key` (e.g. `chr1:5100:A:C`) and raw ALT−REF arrays `gpn` (N × 768) or `ntv3` (N × 1536). |
| `DEVICE` | `auto`, `cpu`, `cuda` or `cuda:0`. |

Exact cohort replay requires the same inputs, order and assignments. Without fixed assignments the script creates a new genomic split.

## Score new variants

```bash
cfg=config/resources.local.json
python run.py prepare --variants data/new.tsv --out runs/new/input.tsv
python run.py annotate --variants runs/new/input.tsv --resources "$cfg" \
  --intervals runs/study/intervals --out runs/new/annotated.tsv
v=runs/new/annotated.tsv
"$GPN_PYTHON" run.py extract --view gpn --resources "$cfg" --variants "$v" --out runs/new/gpn
"$NTV3_PYTHON" run.py extract --view ntv3 --resources "$cfg" --variants "$v" --out runs/new/ntv3
python run.py predict --bundle runs/study/seed101/bundle --variants runs/new/annotated.tsv \
  --gpn runs/new/gpn --ntv3 runs/new/ntv3 --out runs/new/predictions.tsv
```

For cached features, skip both `extract` commands and pass the two query NPZ paths to `predict`.

## Run controls and paired comparisons

```bash
python run.py ablate --data runs/study/dataset --out runs/controls \
  --systems global global-rc global-ssl sup random-sup both-input gpn-only ntv3-only
python run.py compare --variants runs/study/split.tsv \
  --a runs/study/seed{101,202,303}/test_predictions.tsv \
  --b runs/controls/seed{101,202,303}/sup/predictions.tsv \
  --replicates 2000 --out runs/paired.json
```

`sup` freezes the input encoders for five epochs. Use `both-input` for the matched single-input comparison. To repeat random partitions, pass `--random-assignments runs/controls/assignments` to `ablate` with a fresh output directory.

Run `python run.py --help` for individual stages and `python -m unittest discover -s tests` for tests.

[MIT License](LICENSE)
