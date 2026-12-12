# PathGN

PathGN predicts the pathogenicity of human noncoding single-nucleotide variants. The [trained model](weights/) is included.

## Get started

Use Python 3.11 on Linux or WSL.

```bash
git clone https://github.com/DanPu-Lab/PathGN.git
cd PathGN
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --demo --out demo.tsv
```

The CPU demo scores synthetic variants and writes the results to `demo.tsv`.

## Predict new variants

[Set up GPN-MSA and NTv3](features/RESOURCES.md), then copy the config.

```bash
cp config/resources.example.json config/resources.local.json
```

Edit `config/resources.local.json` to point to your indexed GRCh38 FASTA, [GENCODE v49](https://www.gencodegenes.org/human/release_49.html) GTF and [SCREEN v4](https://screen.encodeproject.org/) BED files (PLS, pELS and dELS). Paths are relative to `config/`.

Replace the [example TSV](examples/new_variants.tsv) path below with your own. Use the columns `chrom`, `pos`, `ref` and `alt` with 1-based GRCh38 positions.

```bash
python predict.py examples/new_variants.tsv --out predictions.tsv
```

`predictions.tsv` lists each variant's score (`probability`) and class (`prediction`, 1 if the score reaches the threshold). PathGN skips coding variants, splice sites and reference mismatches.

## Train and evaluate

Prepare [labeled](examples/labeled_variants.tsv) and [unlabeled](examples/unlabeled_variants.tsv) files. Use 1 for pathogenic and 0 for benign.

```bash
bash examples/train_from_scratch.sh data/labeled.tsv data/unlabeled.tsv config/resources.local.json runs/train
```

Use prefiltered, matched data or add `--paper` before the file paths to apply the paper's filtering and sampling rules. Test results are in `runs/train/summary.tsv`.
