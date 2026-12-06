"""Compare regenerated Figure 4 tables and panels with the final manuscript."""
import argparse
import csv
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
        if expected != rows(args.output / path.name):
            raise ValueError(f"{path.name} differs from the reference")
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
