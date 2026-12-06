"""Compare regenerated Figure 4 tables and panels with the final manuscript."""
import argparse
import csv
import math
import subprocess
import tempfile
from PIL import Image, ImageChops
from pathlib import Path

REFERENCE = Path(__file__).parent / "reference"
PAPER_PNG = REFERENCE.parent / "docs" / "figure4.png"


def compare_pixels(expected, actual):
    with Image.open(expected) as first, Image.open(actual) as second:
        first, second = first.convert("RGB"), second.convert("RGB")
        if first.size != second.size or ImageChops.difference(first, second).getbbox():
            raise ValueError(f"{actual} differs from {expected}")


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
        actual = rows(args.output / path.name)
        if len(expected) != len(actual) or expected[0] != actual[0]:
            raise ValueError(f"{path.name} has different rows or columns")
        for i, (left, right) in enumerate(zip(expected[1:], actual[1:]), 2):
            if len(left) != len(right):
                raise ValueError(f"{path.name}, row {i} has different columns")
            for column, x, y in zip(expected[0], left, right):
                if x == y:
                    continue
                # SciPy's Student-t tail probabilities may differ by a few ULPs.
                if column in {"p_mean", "holm_p_mean"}:
                    value = float(x)
                    if abs(value - float(y)) <= 2 * math.ulp(value):
                        continue
                raise ValueError(f"{path.name}, row {i}, {column}: expected {x}, got {y}")
        print(f"{path.name}: {len(expected)-1} matching rows")
    compare_pixels(PAPER_PNG, args.output / "figure4_combined.png")
    if args.manuscript_pdf:
        with tempfile.TemporaryDirectory() as work:
            png = Path(work) / "reference.png"
            subprocess.run(
                [
                    "gs",
                    "-q",
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-sDEVICE=png16m",
                    "-dTextAlphaBits=4",
                    "-dGraphicsAlphaBits=4",
                    "-r160",
                    f"-sOutputFile={png}",
                    str(args.manuscript_pdf),
                ],
                check=True,
            )
            compare_pixels(png, args.output / "figure4_combined.png")
    print("Figure 4 PNG matches.")


if __name__ == "__main__":
    main()
