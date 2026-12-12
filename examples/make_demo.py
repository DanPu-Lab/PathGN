"""Generate artificial variants, reference annotations and cached vectors for a CPU demo."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(dest, config):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError("Choose a new demo directory.")
    rng = np.random.default_rng(37)
    labeled, unlabeled, query, gtf, keys = [], [], [], [], []
    regions = {"pls": [], "pels": [], "dels": []}
    fa = dest / "synthetic.fa"
    index = []
    with fa.open("wb") as f:
        for i in range(1, 17):
            chrom = f"chr{i}"
            f.write(f">{chrom}\n".encode())
            index.append(f"{chrom}\t24000\t{f.tell()}\t80\t81\n")
            f.write((b"A" * 80 + b"\n") * 300)
            for j in range(7):
                pos = 6000 + j * 1000
                for offset, alt, kind in [(0, "C", "positive"), (30, "G", "negative"),
                                          (10, "T", "unlabeled"), (40, "C", "unlabeled")]:
                    v = {"chrom": chrom, "pos": pos + offset, "ref": "A", "alt": alt, "genome_build": "GRCh38"}
                    if kind == "unlabeled":
                        unlabeled.append(v)
                    else:
                        labeled.append(dict(v, label=int(kind == "positive"), source="synthetic"))
                    keys.append(f"{chrom}:{pos + offset}:A:{alt}")
            if i <= 3:
                for pos in (6020, 11020, 12020):
                    query.append(dict(chrom=chrom, pos=pos, ref="A", alt="T", genome_build="GRCh38"))
                    keys.append(f"{chrom}:{pos}:A:T")
            def feature(name, start, end, nc=False):
                gene, tx = ("n", "nt") if nc else ("g", "pt")
                kind = "lncRNA" if nc else "protein_coding"
                attr = f'gene_id "{gene}{i}"; transcript_id "{tx}{i}"; gene_type "{kind}"; transcript_type "{kind}"; tag "GENCODE_Primary";'
                if not nc:
                    attr += ' tag "MANE_Select";'
                gtf.append(f"{chrom}\tdemo\t{name}\t{start}\t{end}\t.\t+\t.\t{attr}\n")
            for name, lo, hi in [("transcript", 6601, 9300), ("exon", 6601, 9300), ("CDS", 8251, 8350),
                                 ("UTR", 7951, 8150), ("UTR", 8951, 9150)]:
                feature(name, lo, hi)
            feature("transcript", 9901, 10200, True)
            feature("exon", 9901, 10200, True)
            for cat, lo, hi in [("pls", 10950, 11150), ("pels", 6950, 7150), ("dels", 10950, 11150)]:
                regions[cat].append(f"{chrom}\t{lo}\t{hi}\tX{i}\tY{i}\t{cat}\n")
    Path(str(fa) + ".fai").write_bytes("".join(index).encode())
    (dest / "demo.gtf").write_bytes("".join(gtf).encode())
    for cat, lines in regions.items():
        (dest / (cat + ".bed")).write_bytes("".join(lines).encode())
    for name, rows in [("labeled", labeled), ("unlabeled", unlabeled), ("query", query)]:
        pd.DataFrame(rows).to_csv(dest / (name + ".tsv"), sep="\t", index=False)
    cfg = {"fasta": fa.name, "gtf": "demo.gtf", **{v: v + ".bed" for v in regions}}
    (dest / "resources.local.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for view, dim in [("gpn", 768), ("ntv3", 1536)]:
        order = rng.permutation(len(keys))
        matrix = rng.normal(0., .02, size=(len(keys), dim)).astype(np.float32)
        np.savez(dest / (view + ".npz"), variant_key=np.asarray(keys)[order], **{view: matrix[order]})
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    cfg["ssl"].update(epochs=1, num_threads=2, ssl_batch_size=64)
    for c in [cfg["global"], *cfg["experts"].values()]:
        c.update(max_epochs=1, min_epochs=1, num_threads=2, batch_size=256)
    (dest / "training.demo.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("Created synthetic demo fixtures.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "training.json")
    args = p.parse_args()
    generate(args.out, args.config)
