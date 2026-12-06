"""Check every regenerated pattern against the final experiment inputs."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("generated", type=Path)
    args = parser.parse_args()
    jobs = json.loads(Path(__file__).with_name("conditions.json").read_text())
    folders = sorted({job["images"] for job in jobs.values() if job["kind"] == "optical"})
    for folder in folders:
        originals = sorted((args.archive / folder).glob("*.npy"))
        copies = sorted((args.generated / folder).glob("*.npy"))
        if not originals or [p.name for p in originals] != [p.name for p in copies]:
            raise ValueError(f"Pattern coverage differs for {folder}")
        errors = []
        for original, copy in zip(originals, copies):
            expected, actual = np.load(original), np.load(copy)
            np.testing.assert_equal(actual.shape, expected.shape)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
            errors.append(np.max(np.abs(actual - expected)))
        print(f"{folder}: {len(errors)} patterns, max absolute error {max(errors):.8g}")


if __name__ == "__main__":
    main()
