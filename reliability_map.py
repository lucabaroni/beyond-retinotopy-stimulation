"""Map the two Figure 4G split-specific rankings onto the L2/3 cortical sheet."""
import csv
import json
import pickle


import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from maps import GEOMETRY
from pooled_figure import SOURCE, POPS, OUT


def visual_strata(trials):
    """Rank using estimated reliability on this half only. Preserve negative estimates."""
    variance = trials.mean(0).var(0, ddof=1)
    noise = trials.var(0, ddof=1).mean(0) / len(trials)
    fraction = np.full_like(variance, -np.inf)
    np.divide(noise, variance, where=variance > 0, out=fraction)
    fraction[variance > 0] = 1 - fraction[variance > 0]
    return np.array_split(np.argsort(fraction, kind="stable"), 5)


def main():
    sources = json.loads((SOURCE / "sources.json").read_text())
    visual = next(row["visual_file"] for row in sources if "mnist" in row["condition"])
    with GEOMETRY.open("rb") as f:
        geometry = pickle.load(f)
    xy = np.column_stack(
        [np.concatenate([geometry[p][key] for p in POPS]) for key in ("pos_x", "pos_y")]
    )
    with h5py.File(visual) as f:
        for p in POPS:
            assert len(geometry[p]["pos_x"]) == len(f[p + "_neuron_ids"])
        trials = np.concatenate([f[p][:] for p in POPS], axis=2)
        np.testing.assert_array_equal(f["trial_ids"][:], np.arange(20))
    assert trials.shape == (20, 30, 46875) and np.max(np.abs(xy)) <= 2.5
    groups = [visual_strata(trials[i::2]) for i in (0, 1)]
    membership = np.zeros((len(xy), 5))
    for split in groups:
        for q, idx in enumerate(split):
            membership[idx, q] += 0.5
    np.testing.assert_equal(membership.sum(1), 1)
    np.testing.assert_equal(membership.sum(0), 9375)
    bins = np.linspace(-2.5, 2.5, 101)

    def density(weights=None):
        hist = np.histogram2d(*xy.T, bins=(bins, bins), weights=weights)[0]
        return gaussian_filter(hist, sigma=2.5, mode="constant")

    total = density()
    maps = np.stack([100 * density(membership[:, q]) / total for q in range(5)])
    np.testing.assert_allclose(maps.sum(0), 100)
    distance = 2.5 - np.abs(xy).max(1)
    regions = {
        "Whole sheet": np.ones(len(xy), dtype=bool),
        "Within 0.5 mm of a border": distance < 0.5,
        "Central 2 x 2 mm": distance >= 1.5,
    }
    path = OUT / "mnist_quintile_border_summary.csv"
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["region", "neurons"] + [f"Q{q}_percent" for q in range(1, 6)])
        for name, mask in regions.items():
            writer.writerow([name, mask.sum(), *(100 * membership[mask].mean(0))])
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.4))
    fig.subplots_adjust(left=0.055, right=0.989, top=0.84, bottom=0.27, wspace=0.14)
    for q, ax in enumerate(axes):
        im = ax.imshow(
            maps[q].T,
            origin="lower",
            extent=(-2.5, 2.5, -2.5, 2.5),
            cmap="viridis",
            vmin=0,
            vmax=100,
            interpolation="nearest",
        )
        ax.set(title=["Q1 · lowest", "Q2", "Q3", "Q4", "Q5 · highest"][q], xticks=[], yticks=[])
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.295, 0.155, 0.41, 0.036]),
        orientation="horizontal",
        ticks=np.arange(0, 101, 20),
    )
    bar.set_label("Local share of neurons in quintile (%)", fontsize=10)
    bar.ax.tick_params(length=2, labelsize=9)
    fig.savefig(
        OUT / "mnist_visual_reliability_spatial_viridis_simple.pdf",
        bbox_inches="tight",
        pad_inches=0.12,
    )
    fig.savefig(
        OUT / "mnist_visual_reliability_spatial_viridis_simple.png",
        dpi=190,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
