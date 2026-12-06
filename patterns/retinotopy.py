"""Generate the final retinotopic emitter patterns for an image directory."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def generate(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*.png")):
        pixels = np.asarray(Image.open(path))
        image = Image.fromarray(pixels if pixels.ndim == 2 else pixels[:, :, 0])
        w, h = image.size
        width, height = int(w * (11 / 5)), int(h * (11 / 5))
        x, y = (width - w) // 2, (height - h) // 2
        crop = image.resize((width, height), Image.Resampling.LANCZOS).crop((x, y, x + w, y + h))
        np.save(destination / (path.stem + ".npy"), np.flip(np.asarray(crop).T, axis=1) / 255.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    generate(args.source, args.destination)
