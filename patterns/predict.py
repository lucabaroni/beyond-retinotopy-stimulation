"""Generate the frozen protocols in the archive directory layout."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from bcnn import build, normalized_image
from encoding import load_models, cortical_indices, energy_predict, load_image, PIXEL_MIN, PIXEL_MAX
from shuffled import shuffled_grid, sample


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    brcnn, energy, preferences, ids = load_models(args.device)
    lookup = cortical_indices(preferences, args.device)
    shuffled = shuffled_grid(preferences, args.device)
    checkpoint = torch.load(os.environ["BCNN_CHECKPOINT"], map_location="cpu")
    bcnn = build(
        checkpoint["config"], checkpoint["model_state_dict"]["readout.positions"], args.device
    )
    bcnn.load_state_dict(checkpoint["model_state_dict"])
    bcnn.eval()
    normalization = json.loads(Path(__file__).with_name("normalization.json").read_text())
    angle = brcnn.readout["all_sessions"].mu
    original = angle.clone()
    orientation = energy.orientations.clone()
    archive = args.data / "optostim_energy"
    for folder, group in [("gratings", "grating"), ("MNIST_220x220", "mnist")]:
        paths = sorted((args.data / "Images" / folder).glob("*.png"))
        if len(paths) != (4 if group == "grating" else 30):
            raise ValueError(f"Incomplete input set for {folder}")
        images = torch.cat([load_image(p) for p in paths]).to(args.device)
        cnn_inputs = torch.cat([normalized_image(p, normalization) for p in paths]).to(args.device)
        for offset in [0] if group == "grating" else [0, 15, 30, 45, 60]:
            angle.copy_(original)
            angle[..., 2].add_(offset / 180)
            energy.orientations.copy_(orientation - offset * np.pi / 180)
            predictions = {
                "brcnn": torch.cat([brcnn(i[None]).cpu() for i in images]).numpy()[:, lookup],
                "energy": energy_predict(energy, images - (PIXEL_MIN + PIXEL_MAX) / 2)[:, lookup],
            }
            if offset == 0:
                predictions["bcnn"] = torch.cat(
                    [bcnn(batch).cpu() for batch in cnn_inputs.split(4)]
                ).numpy()[:, lookup]
                predictions["shuffled"] = np.stack(
                    [sample(brcnn.core(i[None]), shuffled, (501, 501)) for i in images]
                )
            for family, patterns in predictions.items():
                if offset:
                    dest = (
                        archive / "robustness/patterns" / family / folder / f"orientation_{offset}"
                    )
                elif family in ("brcnn", "energy"):
                    dest = (
                        args.data
                        / "Images_for_optostim"
                        / ("model_x" if family == "brcnn" else family)
                        / folder
                    )
                else:
                    run = {
                        "bcnn": "cnn_trial10_stimulation_20261122",
                        "shuffled": "brcnn_random_orientation_501_20261123",
                    }[family]
                    dest = archive / run / "patterns" / group
                dest.mkdir(parents=True, exist_ok=True)
                for path, pattern in zip(paths, patterns):
                    np.save(
                        dest / (path.stem + ".npy"), np.clip(pattern.astype(np.float64), 0, 5) / 5
                    )


if __name__ == "__main__":
    main()
