"""FASTA access with 0-based half-open coordinates and strand utilities."""
from pathlib import Path
import re

DNA_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def reverse_complement(sequence):
    sequence = str(sequence).upper()
    if set(sequence) - set("ACGTN"):
        raise ValueError("DNA contains unsupported bases")
    return sequence.translate(DNA_COMPLEMENT)[::-1]


class IndexedFasta:
    def __init__(self, path):
        self.path = Path(path)
        self.index = {}
        for line in Path(str(path) + ".fai").read_text().splitlines():
            name, length, offset, bases, width, *_ = line.split("\t")
            self.index[name] = tuple(map(int, (length, offset, bases, width)))
        self.handle = self.path.open("rb")

    def close(self):
        self.handle.close()

    def fetch(self, chrom, start, end):
        length, offset, bases, width = self.index[chrom]
        if not 0 <= start <= end <= length:
            raise ValueError(f"Invalid FASTA interval {chrom}:{start}-{end}")
        chunks = []
        while start < end:
            row, column = divmod(start, bases)
            size = min(end - start, bases - column)
            self.handle.seek(offset + row * width + column)
            chunk = self.handle.read(size)
            if len(chunk) != size:
                raise IOError("Truncated FASTA")
            chunks.append(chunk)
            start += size
        return b"".join(chunks).decode("ascii").upper()


def fetch_nt_window(fasta, chrom, pos0):
    if chrom not in fasta.index:
        chrom = chrom[3:] if chrom.startswith("chr") else "chr" + chrom
    length = fasta.index[chrom][0]
    if not 0 <= pos0 < length:
        raise ValueError("Variant center outside chromosome")
    start, end = pos0 - 4096, pos0 + 4096
    sequence = "N" * max(0, -start) + fasta.fetch(chrom, max(0, start), min(end, length)) + "N" * max(0, end - length)
    sequence = re.sub(r"[^ACGTN]", "N", sequence)
    if len(sequence) != 8192:
        raise ValueError("NT window is not 8192 bases")
    return sequence
