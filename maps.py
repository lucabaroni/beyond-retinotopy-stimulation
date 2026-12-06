import os
from io import BytesIO
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import h5py
import numpy as np
from PIL import Image

ROOT = Path(os.environ["STIM_DATA"]).resolve()
BASE = ROOT / "optostim_energy"
OUTPUT = Path(os.environ.get("STIM_OUTPUT", "results")).resolve()
GEOMETRY = Path(os.environ.get("STIM_GEOMETRY", ROOT / "geometry/pos_and_ori.pkl"))
POPS = ["V1_Exc_L23", "V1_Inh_L23"]
GROUPS = ["grating", "mnist"]
MODELS = ["BRCNN", "Energy", "shuffled-orientations\nBRCNN", "BCNN", "Retinotopy"]


def visualize_responses_single(
    resp,
    x,
    y,
    c,
    ax,
    alpha_min=5,
    alpha_max=30,
    show_orientation_panel=False,
    use_black_background=True,
    show_ticks=False,
    size=10,
):
    """
    Visualize responses in a given matplotlib axis.

    Parameters:
    -----------
    resp : array-like
        Response values for each neuron
    x, y : array-like
        x and y coordinates for each neuron
    c : array-like
        Orientation values for each neuron
    ax : matplotlib.axes.Axes
        The axis to plot on
    alpha_min, alpha_max : float
        Min and max values for response normalization
    show_orientation_panel : bool
        Whether to show orientation panel (not implemented when used as subplot)
    use_black_background : bool
        Whether to use black background
    show_ticks : bool
        Whether to show axis ticks

    Example:
    --------
    # Create a figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    # Plot responses in each subplot
    visualize_responses_single(resp1, x1, y1, c1, axes[0,0], alpha_min=3, alpha_max=50)
    visualize_responses_single(resp2, x2, y2, c2, axes[0,1], alpha_min=3, alpha_max=50)
    visualize_responses_single(resp3, x3, y3, c3, axes[1,0], alpha_min=3, alpha_max=50)
    visualize_responses_single(resp4, x4, y4, c4, axes[1,1], alpha_min=3, alpha_max=50)

    plt.tight_layout()
    plt.show()
    """
    # Handle both single axis and array of axes
    if isinstance(ax, np.ndarray):
        ax = ax.flatten()[0]

    if use_black_background:
        ax.set_facecolor("black")
    else:
        ax.set_facecolor("white")

    # Normalize the response values
    v_normalized = (resp - alpha_min) / (alpha_max - alpha_min)
    v_normalized = np.clip(v_normalized, 0, 1)  # Ensure values are between 0 and 1

    # Prepare colors for scatter plot
    norm = plt.Normalize(vmin=np.min(c), vmax=np.max(c))
    cmap = plt.get_cmap("hsv")
    colors = cmap(norm(c))
    colors[:, -1] = v_normalized  # Set alpha channel to normalized response

    # Add scatter plot
    scatter = ax.scatter(x, y, s=size, color=colors)

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal", "box")

    if not show_ticks:
        ax.set_xticks([])
        ax.set_yticks([])

    # Set title with larger font
    # ax.set_title("Single Response Visualization", fontsize=14)

    # Increase font size for all text elements
    for item in (
        [ax.title, ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels()
    ):
        item.set_fontsize(12)


def activation_image(
    response, geometry, function, *, rate_min=5, rate_max=100, alpha_gamma=1.0, background="black"
):
    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    axis.axis("off")
    function(
        response,
        geometry["pos_x"],
        geometry["pos_y"],
        geometry["ori"],
        axis,
        alpha_min=rate_min,
        alpha_max=rate_max,
        size=10,
        use_black_background=(background == "black"),
    )
    if alpha_gamma != 1:
        points = axis.collections[0]
        colors = points.get_facecolors().copy()
        colors[:, 3] **= alpha_gamma
        points.set_facecolors(colors)
    stream = BytesIO()
    figure.savefig(
        stream, format="png", bbox_inches="tight", pad_inches=0, dpi=150, facecolor=background
    )
    stream.seek(0)
    image = np.asarray(Image.open(stream).convert("RGB")).copy()
    plt.close(figure)
    return image


def emitter_drive(pattern, intensity=0.1):
    """Bilinear sampling on the simulator's endpoint-inclusive 501 × 501 array."""
    from scipy.interpolate import RegularGridInterpolator

    grid = [np.linspace(-2500, 2500, n) for n in pattern.shape]
    axis = np.arange(-2500, 2501, 10)
    coords = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
    return intensity * RegularGridInterpolator(grid, pattern)(coords)


def draw_maps(
    fig,
    slot,
    group_idx,
    scores,
    geometry,
    renderer,
    drive_view=False,
    rate_max=50,
    alpha_gamma=1.0,
    background="black",
    mask=slice(None),
    *,
    stimulus=None,
    row_labels=None,
    condition_names=None,
):
    group = GROUPS[group_idx]
    folder, name = [("gratings", "grating_ori=045"), ("MNIST_220x220", "image_00000")][group_idx]
    name = stimulus or name
    if row_labels is None:
        row_labels = group_idx == 0
    grid = slot.subgridspec(6, 2, hspace=0.145 if drive_view else 0.06, wspace=0.025)
    dirs = [
        ROOT / "Images_for_optostim/model_x" / folder,
        ROOT / "Images_for_optostim/energy" / folder,
        BASE / "brcnn_random_orientation_501_20261123/patterns" / group,
        BASE / "cnn_trial10_stimulation_20261122/patterns" / group,
        ROOT / "Images_for_optostim/retinotopic" / folder,
    ]
    names = condition_names
    for i, label in enumerate(["Target"] + MODELS[:5]):
        left, right = (fig.add_subplot(grid[i, j]) for j in range(2))
        for ax in (left, right):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        if row_labels:
            left.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=6)
        if i == 0:
            left.set_title("Visual stimulus" if drive_view else "Input", fontsize=9)
            right.set_title("Response", fontsize=9)
            img = plt.imread(ROOT / "Images" / folder / (name + ".png"))
            left.imshow(img, cmap="gray", vmin=0, vmax=1)
            width = img.shape[0] * 5 / 11
            start = (img.shape[0] - width) / 2
            left.add_patch(
                plt.Rectangle((start, start), width, width, fill=False, color="#d84b40", lw=0.7)
            )
            path = scores[names[0], POPS[0]]["visual_file"]
        else:
            pattern = np.load(dirs[i - 1] / (name + ".npy"))
            intensity = scores[names[i - 1], POPS[0]]["intensity"]
            values = emitter_drive(pattern, intensity) if drive_view else pattern
            left.imshow(
                np.flip(values, axis=1).T,
                cmap="gray",
                vmin=0,
                vmax=0.1 if drive_view else 1,
                interpolation="antialiased",
            )
            if drive_view:
                left.set_xlabel(f"Mean {values.mean():.4f}", fontsize=8, labelpad=0)
            path = scores[names[i - 1], POPS[0]]["optical_file"]
        with h5py.File(path) as f:
            selection = (
                slice(None) if i == 0 else scores[names[i - 1], POPS[0]].get("trials", slice(None))
            )
            idx = f["stimulus_names"].asstr()[:].tolist().index(name)
            rates = f[POPS[0]][selection, idx, :].mean(0)
        tile = activation_image(
            rates[mask],
            geometry,
            renderer,
            rate_min=5,
            rate_max=rate_max,
            alpha_gamma=alpha_gamma,
            background=background,
        )
        right.imshow(tile)
