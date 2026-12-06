"""Compare regenerated Figure 4 tables and panels with the final manuscript."""
import argparse
import csv
import hashlib
from pathlib import Path
import re

REFERENCE = Path(__file__).parent / "reference"
PAPER_PNG = "cc6ad873a5185769bcef326abbfbc510f5fabee2812fffa94af8a6efd389574e"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.reader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--manuscript-pdf", type=Path, help="The standalone Figure 4 PDF from the manuscript"
    )
    args = parser.parse_args()
    for path in sorted(REFERENCE.glob("*.csv")):
        expected = rows(path)
        if expected != rows(args.output / path.name):
            raise ValueError(f"{path.name} differs from the reference")
        print(f"{path.name}: {len(expected)-1} matching rows")
    digest = hashlib.sha256((args.output / "figure4_combined.png").read_bytes()).hexdigest()
    if digest != PAPER_PNG:
        raise ValueError(f"Figure 4 PNG differs: {digest}")
    if args.manuscript_pdf:
        blobs = [
            p.read_bytes() for p in (args.manuscript_pdf, args.output / "figure4_combined.pdf")
        ]
        stripped = [re.sub(rb"/CreationDate\s*\(D:[^)]*\)", b"", blob) for blob in blobs]
        if stripped[0] != stripped[1]:
            raise ValueError("Figure 4 PDF differs beyond the creation timestamp")
    print("Figure 4 PNG matches.")


if __name__ == "__main__":
    main()
