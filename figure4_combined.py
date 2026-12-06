"""Combined Figure 4 with paired digit-jackknife inference and matched robustness curves."""
import csv
import json
import pickle

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from metrics import correlation
from maps import (
    ROOT,
    BASE,
    OUTPUT,
    GEOMETRY,
    POPS,
    Line2D,
    draw_maps,
    visualize_responses_single,
    plt,
)

CONDITIONS = []
OUT = OUTPUT
RUN = BASE / "robustness_standard_8"
# Figure 3 model colors, with the existing purple for the BRCNN control
# and the gray used for retinotopy in the robustness figures.
PROTOCOL_COLORS = ["#236991", "#be7032", "#70569b", "#40836d", "#666666"]
PRINT_MODELS = ["BRCNN", "Energy", "Shuffled", "BCNN", "Retinotopic"]
FAMILIES = {
    family: (PRINT_MODELS[i], PROTOCOL_COLORS[i])
    for family, i in [("brcnn", 0), ("energy", 1), ("retinotopic", 4)]
}


def export(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def statistics(sources):
    data, comparisons = {}, []
    for group, names in enumerate(CONDITIONS):
        for pop in POPS:
            with h5py.File(sources[names[0], pop]["visual_file"]) as f:
                visual = f[pop][:].mean(0)
                labels = f["stimulus_names"][:]
                ids = f[pop + "_neuron_ids"][:]
            means = []
            for name in names:
                with h5py.File(sources[name, pop]["optical_file"]) as f:
                    np.testing.assert_array_equal(f["stimulus_names"][:], labels)
                    np.testing.assert_array_equal(f[pop + "_neuron_ids"][:], ids)
                    selection = sources[name, pop].get("trials", slice(None))
                    means.append(f[pop][selection].mean(0))
            n = len(labels)
            replicates = []
            for omit in range(-1, n if group else 0):
                keep = np.arange(n) != omit
                target = visual[keep]
                per_axis = [[], []]
                for mean in means:
                    optical = mean[keep]
                    per_axis[0].append(
                        correlation(optical - optical.mean(0), target - target.mean(0), 1)
                    )
                    r = correlation(optical, target, 0)
                    r[(np.ptp(optical, axis=0) == 0) | (np.ptp(target, axis=0) == 0)] = np.nan
                    per_axis[1].append(r)
                estimates = []
                for panel, raw in zip("CD", per_axis):
                    raw = np.asarray(raw)
                    matched = raw[:, np.isfinite(raw).all(0)]
                    estimates.append(matched.mean(1))
                    if omit < 0:
                        for name, values in zip(names, matched):
                            data[name, pop, panel] = dict(
                                values=values, mean=values.mean(), ci=None, star=False
                            )
                replicates.append(estimates)
            if group:
                full, loo = np.array(replicates)[0], np.array(replicates)[1:]
                se = np.sqrt(n - 1) * loo.std(0)
                for j, panel in enumerate("CD"):
                    for k, name in enumerate(names):
                        d = data[name, pop, panel]
                        width = t.ppf(0.975, n - 1) * se[j, k]
                        d["ci"] = (d["mean"] - width, d["mean"] + width)
                        if k:
                            difference = full[j, 0] - full[j, k]
                            delta_se = np.sqrt(n - 1) * (loo[:, j, 0] - loo[:, j, k]).std()
                            comparisons.append(
                                dict(
                                    panel=panel,
                                    population=pop,
                                    condition=name,
                                    brcnn_minus_other=difference,
                                    jackknife_se=delta_se,
                                    p=2 * t.sf(abs(difference / delta_se), n - 1),
                                )
                            )
    ordered = sorted(comparisons, key=lambda x: x["p"])
    adjusted = 0
    for i, row in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, row["p"] * (len(ordered) - i)))
        row["holm_p"] = adjusted
        data[row["condition"], row["population"], row["panel"]]["star"] = adjusted < 0.05
    export("mnist_contrasts.csv", comparisons)
    summaries = []
    for (name, pop, panel), d in data.items():
        low, high = d["ci"] or ("", "")
        values = d["values"]
        summaries.append(
            dict(
                condition=name,
                population=pop,
                panel=panel,
                raw_mean=d["mean"],
                n=len(values),
                ci_low=low,
                ci_high=high,
                minimum=values.min(),
                maximum=values.max(),
            )
        )
    export("panel_scores.csv", summaries)
    return data


PAPER = (210 / 25.4, 297 / 25.4)
POPULATION_R_LABEL = "Centered Pearson r\nacross neurons"


def draw_scores(fig, data):
    from matplotlib.patches import Patch

    axes = []
    columns = [(0.073, 0.316, "Gratings"), (0.353, 0.596, "MNIST")]
    for group, (left, right, heading) in enumerate(columns):
        grid = fig.add_gridspec(
            2, 1, left=left, right=right, top=0.348, bottom=0.074, hspace=1.16, wspace=0.13
        )
        names = CONDITIONS[group]
        for row, (panel, title) in enumerate(
            [
                ("C", "Evoked response fidelity per image"),
                ("D", "Evoked response fidelity per neuron"),
            ]
        ):
            plot_row = row
            title_x = 0.031
            if group == 0:
                y = grid[plot_row, 0].get_position(fig).y1 + (0.028 if row == 0 else 0.014)
                label = title
                fig.text(
                    title_x, y, panel + "  " + label, weight="bold", fontsize=11, gid="score-title"
                )
            for facet in range(1):
                ax = fig.add_subplot(grid[plot_row, facet])
                axes.append(ax)
                for k, name in enumerate(names):
                    for pop in [0, 1]:
                        d = data[name, POPS[pop], panel]
                        x = k + (pop - 0.5) * 0.42
                        color = PROTOCOL_COLORS[k]
                        face = color if pop == 0 else "none"
                        if panel == "C":
                            ax.bar(
                                x,
                                d["mean"],
                                width=0.35,
                                facecolor=face,
                                edgecolor=color,
                                linewidth=0.75,
                            )
                            jitter = np.random.default_rng(48).uniform(-0.1, 0.1, len(d["values"]))
                            ax.scatter(
                                x + jitter,
                                d["values"],
                                s=3,
                                facecolors="white",
                                edgecolors=color,
                                linewidths=0.36,
                                zorder=3,
                            )
                        else:
                            values = d["values"]
                            count, edges = np.histogram(
                                values, bins=100, range=(values.min(), values.max())
                            )
                            density = gaussian_filter1d(count.astype(float), 1.5)
                            width = np.r_[0, 0.18 * density / density.max(), 0]
                            y = np.r_[edges[0], (edges[1:] + edges[:-1]) / 2, edges[-1]]
                            ax.fill_betweenx(
                                y, x - width, x + width, facecolor=face, edgecolor=color, lw=0.65
                            )
                        if d["ci"]:
                            ax.vlines(x, *d["ci"], color="black", lw=0.9, zorder=5)
                        ax.plot(x, d["mean"], "_", ms=3.2, color="black", zorder=6)
                        if d["star"]:
                            ax.text(
                                x,
                                0.79,
                                "*",
                                color="black",
                                fontsize=9.5,
                                ha="center",
                                va="center",
                                transform=ax.get_xaxis_transform(),
                            )
                ax.set(
                    xlim=(-0.59, 4.59),
                    ylim=(-0.25, 1.12) if panel == "C" else (-1.06, 1.72),
                    yticks=[0, 0.4, 0.8] if panel == "C" else [-1, 0, 1],
                    xticks=range(5),
                )
                ax.text(
                    0.5,
                    0.985,
                    heading,
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    weight="bold",
                    fontsize=9,
                )
                ax.set_xticklabels(
                    PRINT_MODELS, rotation=90, color="black", va="top", ha="center", linespacing=0.9
                )
                if facet:
                    ax.tick_params(labelleft=False)
                elif group == 0 or False:
                    ax.set_ylabel(
                        [POPULATION_R_LABEL, "Pearson r\nacross stimuli"][row], labelpad=1
                    )
                ax.tick_params(axis="x", length=0, pad=3)
                ax.axhline(0, lw=0.5, color=".65", zorder=0)
                ax.spines[["top", "right"]].set_visible(False)
    handles = [
        Patch(facecolor=f, edgecolor=".15", label=l)
        for f, l in [(".28", "Excitatory"), ("none", "Inhibitory")]
    ]
    legend_center = (0.541, 0.379)
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=legend_center,
        ncol=1,
        labelspacing=0.1,
        frameon=False,
        fontsize=8.5,
        handlelength=1.2,
    )
    return axes


def examples(fig, sources):
    width, height = fig.get_size_inches()
    left, pair_gap, role_gap, class_gap = (0.49, 0.024, 0.075, 0.19)
    tile = (width - left - 0.13 - 4 * pair_gap - 2 * role_gap - class_gap) / 8
    top = height - 0.72
    positions = {}
    x = left
    group_width = 4 * tile + 2 * pair_gap + role_gap
    for group, heading in enumerate(["Gratings", "MNIST"]):
        heading_y = 0.979
        fig.text(x / width, heading_y, "AB"[group], weight="bold", fontsize=13, va="top")
        fig.text(
            (x + group_width / 2) / width,
            heading_y,
            heading,
            ha="center",
            va="top",
            weight="bold",
            fontsize=13,
        )
        for role, heading in enumerate(["Visual stimulus", "Target response"]):
            center = (x + tile + pair_gap / 2) / width
            fig.text(center, (top + 0.065) / height, heading, ha="center", fontsize=10)
            fig.text(
                center,
                (top - tile - 0.14) / height,
                ["Stimulation pattern", "Evoked response"][role],
                ha="center",
                va="center",
                fontsize=9,
            )
            for j in range(2):
                positions[group, role, j] = x
                x += tile + (pair_gap if j == 0 else 0)
            x += role_gap if role == 0 else class_gap
    with GEOMETRY.open("rb") as f:
        geometry = pickle.load(f)[POPS[0]]
    renderer = visualize_responses_single
    slot = fig.add_gridspec(1, 1)[0]
    for group, pair in enumerate(
        [["grating_ori=045", "grating_ori=000"], ["image_00000", "image_00001"]]
    ):
        for j, name in enumerate(pair):
            start = len(fig.axes)
            draw_maps(
                fig,
                slot,
                group,
                sources,
                geometry,
                renderer,
                True,
                40,
                0.7,
                "gray",
                stimulus=name,
                row_labels=False,
                condition_names=CONDITIONS[group],
            )
            for i, ax in enumerate(fig.axes[start:]):
                row, role = divmod(i, 2)
                row_gap = 0.031
                target_gap = 0.244
                y = top - (row + 1) * tile - row * row_gap - (target_gap if row else 0)
                ax.set_position(
                    [positions[group, role, j] / width, y / height, tile / width, tile / height]
                )
                ax.set_title("")
                ax.set_xlabel("")
                if role == j == 0 and (False or group == 0) and row:
                    label = [
                        "",
                        "BRCNN",
                        "Energy",
                        "Shuffled\norientation\nBRCNN",
                        "BCNN",
                        "Retinotopic",
                    ][row]
                    fig.text(
                        (left - 0.17) / width,
                        (y + tile / 2) / height,
                        label,
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color="black",
                        rotation=90,
                        linespacing=0.94,
                    )
    for x, cmap, title, ticks in [
        (0.254, "gray", "Emitter drive", ["0", ".05", "≥.10"]),
        (0.737, "hsv", "Preferred orientation", ["0°", "90°", "180°"]),
    ]:
        bar_y = 0.416
        ax = fig.add_axes([x, bar_y, 0.12, 0.005])
        ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto", extent=[0, 1, 0, 1])
        ax.set(yticks=[], xticks=[0, 0.5, 1], xticklabels=ticks)
        ax.tick_params(labelsize=8, length=2, pad=1)
        ax.set_title(title, fontsize=8.5, pad=2)


def draw_robustness(fig, curves):
    grid = fig.add_gridspec(
        2, 2, left=0.711, right=0.977, bottom=0.074, top=0.348, wspace=0.17, hspace=1.16
    )
    for col, pop in enumerate(POPS):
        for row, (kind, ticks) in enumerate(
            [("orientation", [0, 30, 60]), ("shift", [0, 500, 1000])]
        ):
            slot = grid[row, :]
            ax = fig.add_subplot(grid[row, col])
            ax.text(
                0.5,
                0.847,
                ["Excitatory", "Inhibitory"][col],
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8,
            )
            if not col:
                fig.text(
                    0.683, slot.get_position(fig).y1 + 0.028, "EF"[row], fontsize=11, weight="bold"
                )
            for family, (model, color) in FAMILIES.items():
                series = sorted(
                    (
                        r
                        for r in curves
                        if r["family"] == family
                        and r["population"] == pop
                        and (r["kind"] in ("baseline", kind))
                    ),
                    key=lambda r: r["level"],
                )
                if len(series) < 2:
                    continue
                x = [r["level"] for r in series]
                ax.fill_between(
                    x,
                    [r["ci_low"] for r in series],
                    [r["ci_high"] for r in series],
                    color=color,
                    alpha=0.22,
                    lw=0,
                )
                ax.plot(
                    x,
                    [r["raw_mean"] for r in series],
                    color=color,
                    marker="o",
                    ms=2,
                    lw=1,
                    label=model,
                )
            ax.text(
                0.5,
                0.985,
                "MNIST",
                transform=ax.transAxes,
                ha="center",
                va="top",
                weight="bold",
                fontsize=9,
            )
            ax.set(ylim=(-0.18, 1.2), xticks=ticks, yticks=[0, 0.3, 0.6])
            if col == 0:
                ax.set_ylabel(POPULATION_R_LABEL, labelpad=1)
            else:
                ax.tick_params(labelleft=False)
            ax.axhline(0, color=".8", lw=0.5, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            if not col:
                ax.legend(
                    loc="upper right",
                    bbox_to_anchor=(1, 0.711),
                    frameon=False,
                    fontsize=8,
                    labelcolor="black",
                    handlelength=1.0,
                    handletextpad=0.35,
                    labelspacing=0.2,
                    borderaxespad=0.12,
                )
                box = slot.get_position(fig)
                fig.text(
                    (box.x0 + box.x1) / 2,
                    box.y0 - 0.026,
                    ["Orientation offset (°)", "Lateral displacement (µm)"][row],
                    ha="center",
                    fontsize=8.5,
                )


def render(sources, data, curves):
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=PAPER)
    examples(fig, sources)
    draw_robustness(fig, curves)
    draw_scores(fig, data)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure4_combined.{ext}", dpi=300)
    plt.close(fig)
