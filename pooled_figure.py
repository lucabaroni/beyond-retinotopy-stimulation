"""Pool L2/3 neurons for the MNIST robustness and reliability panels of Figure 4."""
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t
from maps import OUTPUT
from matplotlib.patches import Rectangle
from figure4_matched_robustness import estimates

SOURCE = OUT = OUTPUT
POPS = ["V1_Exc_L23", "V1_Inh_L23"]


MODELS = ["BRCNN", "Energy", "Shuffled", "BCNN", "Retinotopic"]
COLORS = ["#236991", "#be7032", "#70569b", "#40836d", "#666666"]


def score_interval(values):
    se = np.sqrt(len(values) - 2) * values[1:].std()
    half = t.ppf(0.975, len(values) - 2) * se
    return dict(estimate=values[0], low=values[0] - half, high=values[0] + half, se=se)


def correlation(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.divide((a * b).sum(0), den, out=np.full_like(den, np.nan), where=den > 0)


from itertools import combinations


def distributions():
    sources = [
        s for s in json.loads((SOURCE / "sources.json").read_text()) if "mnist" in s["condition"]
    ]
    assert len(sources) == len(MODELS)
    with h5py.File(sources[0]["visual_file"]) as f:
        images = f["stimulus_names"][:]
        ids = [f[p + "_neuron_ids"][:] for p in POPS]
        trials = np.concatenate([f[p][:] for p in POPS], axis=2)
        assert trials.shape == (20, 30, 46875)
    halves = [trials[i::2].mean(0) for i in (0, 1)]
    noise = [trials[i::2].var(0, ddof=1) / 10 for i in (0, 1)]
    del trials
    optical = []
    for s in sources:
        with h5py.File(s["optical_file"]) as f:
            np.testing.assert_array_equal(images, f["stimulus_names"][:])
            for pop, subset in zip(POPS, ids):
                np.testing.assert_array_equal(f[pop + "_neuron_ids"][:], subset)
            idx = s["optical_trial_ids"]
            np.testing.assert_array_equal(f["trial_ids"][:][idx], np.arange(8))
            optical.append(np.concatenate([f[p][idx].mean(0) for p in POPS], axis=1))
    edges = np.linspace(-1, 1, 201)
    cdfs = np.zeros((31, 5, 5, 199))
    means = np.zeros((31, 5, 5))
    for rep, omit in enumerate(range(-1, 30)):
        keep = np.arange(30) != omit
        for i in (0, 1):
            variance = halves[i][keep].var(0, ddof=1)
            reliability = np.full_like(variance, -np.inf)
            ok = variance > 0
            reliability[ok] = 1 - noise[i][keep].mean(0)[ok] / variance[ok]
            groups = np.array_split(np.argsort(reliability, kind="stable"), 5)
            for m, opt in enumerate(optical):
                r = correlation(halves[1 - i][keep], opt[keep])
                assert np.isfinite(r).all() and np.abs(r).max() <= 1 + 1e-12
                for q, group in enumerate(groups):
                    v = r[group]
                    counts = np.histogram(np.clip(v, -1, 1), bins=edges)[0]
                    assert counts.sum() == len(v) == 9375
                    cdfs[rep, m, q] += 0.5 * np.cumsum(counts)[:-1] / len(v)
                    means[rep, m, q] += 0.5 * v.mean()
    with (OUT / "pooled_reliability_scores.csv").open() as f:
        for r in csv.DictReader(f):
            if r["panel"] == "G":
                np.testing.assert_allclose(
                    means[0, MODELS.index(r["model"]), int(r["level"]) - 1],
                    float(r["estimate"]),
                    atol=1e-12,
                )
    return means, cdfs


def holm(rows, raw, adjusted):
    last = 0
    for j, row in enumerate(sorted(rows, key=lambda v: v[raw])):
        last = max(last, min(1.0, (len(rows) - j) * row[raw]))
        row[adjusted] = last


def compare():
    means, cdfs = distributions()
    pairs = list(combinations(range(5), 2))
    n = len(cdfs) - 1
    draws = 199999
    # A single image weight vector applies to all CDF thresholds in a draw.
    rng = np.random.default_rng(17427)
    weights = rng.standard_normal((draws, n))
    rows = []
    for q in range(5):
        for a, b in pairs:
            delta = cdfs[:, a, q] - cdfs[:, b, q]
            deviations = (delta[1:] - delta[1:].mean(0)) * np.sqrt((n - 1) / n)
            # Integrated squared CDF gap on evenly spaced r thresholds (step 0.01).
            # The low-rank quadratic form avoids materializing draws x thresholds.
            eig, vec = np.linalg.eigh(deviations @ deviations.T)
            norms = ((weights @ vec) ** 2) @ np.maximum(eig, 0.0)
            observed = delta[0] @ delta[0]
            p = (1 + np.count_nonzero(norms >= observed)) / (draws + 1)
            md = means[:, a, q] - means[:, b, q]
            se = md[1:].std() * np.sqrt(n - 1)
            rows.append(
                dict(
                    quintile=q + 1,
                    protocol_a=MODELS[a],
                    protocol_b=MODELS[b],
                    mean_difference=md[0],
                    integrated_squared_cdf_gap=0.01 * observed,
                    max_cdf_gap=np.abs(delta[0]).max(),
                    p_distribution=p,
                    p_mean=2 * t.sf(abs(md[0] / se), n - 1),
                )
            )
    holm(rows, "p_distribution", "holm_p_distribution")
    holm(rows, "p_mean", "holm_p_mean")
    path = OUT / "quintile_distribution_comparisons.csv"
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compute(distributions=None):
    sources = [
        s for s in json.loads((SOURCE / "sources.json").read_text()) if "mnist" in s["condition"]
    ]
    conditions = json.loads((SOURCE / "robustness_sources.json").read_text())
    with h5py.File(sources[0]["visual_file"]) as f:
        images = f["stimulus_names"][:]
        neurons = [f[p + "_neuron_ids"][:] for p in POPS]
        np.testing.assert_array_equal(f["trial_ids"][:], np.arange(20))
        visual = np.concatenate([f[p][:] for p in POPS], axis=2)
    assert visual.shape == (20, 30, 46875)

    def optical(s):
        assert s["visual_file"] == sources[0]["visual_file"]
        with h5py.File(s["optical_file"]) as f:
            np.testing.assert_array_equal(images, f["stimulus_names"][:])
            for p, ids in zip(POPS, neurons):
                np.testing.assert_array_equal(ids, f[p + "_neuron_ids"][:])
            idx = s["optical_trial_ids"]
            np.testing.assert_array_equal(f["trial_ids"][:][idx], np.arange(8))
            return np.concatenate([f[p][idx].mean(0) for p in POPS], axis=1)

    results = []
    vmean = visual.mean(0)
    for s in conditions:
        vals = estimates(optical(s), vmean)
        results.append(
            dict(
                panel="EF",
                model=s["family"],
                kind=s["kind"],
                level=s["level"],
                **score_interval(vals),
            )
        )
    halves = [visual[i::2].mean(0) for i in (0, 1)]
    noises = [visual[i::2].var(0, ddof=1) / 10 for i in (0, 1)]
    del visual
    opts = [optical(s) for s in sources]
    samples = []
    for omit in range(-1, len(images)):
        keep = np.arange(len(images)) != omit
        scores = np.zeros((len(opts), 5))
        for i in (0, 1):
            variance = halves[i][keep].var(0, ddof=1)
            noise = noises[i][keep].mean(0)
            fraction = np.full_like(noise, -np.inf)
            ok = variance > 0
            fraction[ok] = 1 - noise[ok] / variance[ok]
            groups = np.array_split(np.argsort(fraction, kind="stable"), 5)
            for k, opt in enumerate(opts):
                r = correlation(halves[1 - i][keep], opt[keep])
                assert np.isfinite(r).all()
                scores[k] += 0.5 * np.array([r[g].mean() for g in groups])
                if distributions is not None and omit == -1:
                    for q, group in enumerate(groups, 1):
                        distributions.setdefault((MODELS[k], q), []).append(r[group])
        samples.append(scores)
    samples = np.array(samples)
    for k, name in enumerate(MODELS):
        for q in range(5):
            results.append(
                dict(
                    panel="G",
                    model=name,
                    kind="quintile",
                    level=q + 1,
                    **score_interval(samples[:, k, q]),
                )
            )
    return results


# Convert the original A4 score grid into coordinates of the E–G PDF inset.
ROW_HEIGHT = (0.348 - 0.074) / (2 + 1.16)
INSET_HEIGHT = 309 * (595.276 / 560) / (841.89 / 792)
AX_HEIGHT = ROW_HEIGHT * 792 / INSET_HEIGHT
TOP_ROW = (789 - (1 - 0.348 + ROW_HEIGHT) * 792) / INSET_HEIGHT
BOTTOM_ROW = (789 - (1 - 0.074) * 792) / INSET_HEIGHT


def mnist_heading(ax):
    ax.text(
        0.5,
        0.985,
        "MNIST",
        transform=ax.transAxes,
        ha="center",
        va="top",
        weight="bold",
        fontsize=8.5,
    )


def draw_violins(fig, rows, distributions):
    ax = fig.add_axes([0.225, BOTTOM_ROW, 0.747, AX_HEIGHT])
    saved = {(r["model"], r["level"]): r for r in rows if r["panel"] == "G"}
    with (OUT / "quintile_distribution_comparisons.csv").open() as f:
        adjusted = {
            (row["protocol_b"], int(row["quintile"])): float(row["holm_p_mean"])
            for row in csv.DictReader(f)
            if row["protocol_a"] == "BRCNN"
        }
    for k, (model, color) in enumerate(zip(MODELS, COLORS)):
        for q in range(1, 6):
            values = np.concatenate(distributions[model, q])
            result = saved[model, q]
            assert len(values) == 18750
            np.testing.assert_allclose(values.mean(), result["estimate"], atol=1e-12)
            counts, edges = np.histogram(values, bins=85, range=(values.min(), values.max()))
            density = gaussian_filter1d(counts.astype(float), 1.3)
            widths = np.r_[0, 0.062 * density / density.max(), 0]
            y = np.r_[edges[0], (edges[:-1] + edges[1:]) / 2, edges[-1]]
            x = q + (k - 2) * 0.169
            ax.fill_betweenx(y, x - widths, x + widths, facecolor=color, alpha=0.30, linewidth=0)
            ax.plot(x - widths, y, color=color, lw=0.38)
            ax.plot(x + widths, y, color=color, lw=0.38)
            if model != "BRCNN" and adjusted[model, q] < 0.05:
                ax.text(x, 1.15, "*", ha="center", va="center", fontsize=7.5, color="black")
            ax.vlines(x, result["low"], result["high"], color="black", lw=0.9, zorder=5)
            ax.plot(x, result["estimate"], "_", ms=3.2, color="black", zorder=6)
    ax.axhline(0, color=".72", lw=0.5, zorder=0)
    ax.set(
        xlim=(0.52, 5.48),
        ylim=(-1.06, 1.72),
        xticks=range(1, 6),
        yticks=[-1, 0, 1],
        xlabel="Visual-reliability quintile",
        ylabel="Pearson r\nacross stimuli",
    )
    mnist_heading(ax)
    ax.yaxis.set_label_coords(-0.103, 0.5)
    ax.tick_params(labelsize=7, length=2, pad=1.4)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor=c, edgecolor="none", label=m) for m, c in zip(MODELS, COLORS)]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.561, 0.453),
        ncol=5,
        frameon=False,
        fontsize=6.35,
        columnspacing=0.72,
        handlelength=0.78,
        handletextpad=0.3,
        borderpad=0,
    )


def draw(rows, path, distributions):
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.55, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(220 / 72, 309 / 72))
    for x, kind, letter, xlab in [
        (0.225, "orientation", "E", "Orientation\noffset (°)"),
        (0.627, "shift", "F", "Lateral\ndisplacement (µm)"),
    ]:
        fig.text(0.046 if letter == "E" else x - 0.015, 0.956, letter, weight="bold", fontsize=10)
        ax = fig.add_axes([x, TOP_ROW, 0.346, AX_HEIGHT])
        mnist_heading(ax)
        for model, name, col in zip(["brcnn", "energy"], MODELS, COLORS):
            points = [r for r in rows if r["model"] == model and r["kind"] in ("baseline", kind)]
            points.sort(key=lambda r: r["level"])
            xx = [r["level"] for r in points]
            ax.fill_between(
                xx,
                [r["low"] for r in points],
                [r["high"] for r in points],
                color=col,
                alpha=0.22,
                lw=0,
            )
            ax.plot(
                xx, [r["estimate"] for r in points], color=col, marker="o", ms=2.4, lw=1, label=name
            )
        ax.set(
            xlabel=xlab,
            ylim=(-0.25, 1.12),
            yticks=[0, 0.4, 0.8],
            xticks=([0, 30, 60] if kind == "orientation" else [0, 500, 1000]),
        )
        if letter == "E":
            ax.set_ylabel("Centered Pearson r\nacross neurons", fontsize=7)
            ax.yaxis.set_label_coords(-0.237, 0.5)
            ax.legend(
                frameon=False,
                fontsize=6.2,
                loc="upper right",
                bbox_to_anchor=(1, 0.85),
                handlelength=1.05,
                borderpad=0.1,
                handletextpad=0.25,
                labelspacing=0.05,
            )
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=7, length=2, pad=1.4)
        ax.axhline(0, color=".75", lw=0.55, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.046, 0.441, "G", weight="bold", fontsize=10)
    draw_violins(fig, rows, distributions)
    fig.savefig(path)
    plt.close(fig)


def assemble(panel, tmp, stem="figure4_pooled_reliability", orig=None):
    if orig is None:
        orig = SOURCE / "figure4_combined.pdf"
    # Retain original vector panels A–D, replacing the lower right panel area.
    w, h = 595.276, 841.89
    sw, sh = w / 560, h / 792

    def clip(l, t, r, b):
        trim = f"{l*sw}bp {(792-b)*sh}bp {(560-r)*sw}bp {t*sh}bp"
        return rf"\put({l*sw},{-b*sh}){{\includegraphics[trim={{{trim}}},clip,width={(r-l)*sw}bp]{{{orig}}}}}"

    content = "\n".join(
        [
            clip(0, 0, 560, 480),
            clip(0, 480, 340, 792),
            rf"\put({340*sw},{-789*sh}){{\includegraphics[width={220*sw}bp]{{{panel}}}}}",
        ]
    )
    tex = rf"""\documentclass{{article}}
\usepackage[a4paper,margin=0pt]{{geometry}}
\usepackage{{graphicx}}
\pagestyle{{empty}}
\begin{{document}}
\AddToHookNext{{shipout/foreground}}{{\setlength{{\unitlength}}{{1bp}}\begin{{picture}}(0,0)
{content}
\end{{picture}}}}
\null\end{{document}}"""
    (tmp / (stem + ".tex")).write_text(tex)
    subprocess.run(["tectonic", "-X", "compile", stem + ".tex"], cwd=tmp, check=True)
    (OUT / (stem + ".pdf")).write_bytes((tmp / (stem + ".pdf")).read_bytes())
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
            "-sOutputFile=" + str(OUT / (stem + ".png")),
            str(OUT / (stem + ".pdf")),
        ],
        check=True,
    )


def reposition_legend(src, tmp):
    def crop(l, top, r, b, x, dy=0):
        sx, sy = 595.276 / 560, 841.89 / 792
        trim = f"{l*sx}bp {(792-b)*sy}bp {(560-r)*sx}bp {top*sy}bp"
        return rf"\put({x*sx},{-(b+dy)*sy}){{\includegraphics[trim={{{trim}}},clip,width={(r-l)*sx}bp]{{{src}}}}}"

    pieces = [
        crop(0, 0, 560, 445, 0),
        crop(0, 478, 560, 767, 0),
        crop(0, 767, 340, 792, 0),
        crop(358, 767, 551, 782, 364, -126),
        crop(132, 445, 223, 478, 51),
        crop(397, 445, 499, 478, 176),
    ]
    tex = (
        r"""\documentclass{article}
    \usepackage[a4paper,margin=0pt]{geometry}
    \usepackage{graphicx}
    \pagestyle{empty}
    \begin{document}
    \AddToHookNext{shipout/foreground}{\setlength{\unitlength}{1bp}\begin{picture}(0,0)
    """
        + "\n".join(pieces)
        + r"""
    \end{picture}}
    \null\end{document}"""
    )
    (tmp / "legend.tex").write_text(tex)
    compile_pdf(tmp, "legend.tex")


ww, hh = 595.276, 841.89


def coords(x, y):
    return x / 560, 1 - y / 792


def rotate_labels(src, tmp):
    t = tmp
    fig = plt.figure(figsize=(ww / 72, hh / 72))
    fig.patch.set_alpha(0)
    for bottom in [792 * (1 - 0.348 + 0.274 / 3.16), 792 * (1 - 0.074)]:
        for l, r in [(0.073, 0.316), (0.353, 0.596)]:
            xs = [560 * (l + (r - l) * (i + 0.59) / 5.18) for i in range(5)]
            x, y = coords(xs[0] - 8, bottom + 51)
            rect = Rectangle(
                (x, y),
                (xs[-1] - xs[0] + 16) / 560,
                50 / 792,
                transform=fig.transFigure,
                facecolor="white",
                edgecolor="none",
            )
            fig.add_artist(rect)
            for xx, name in zip(xs, ["BRCNN", "Energy", "Shuffled", "BCNN", "Retinotopic"]):
                x, y = coords(xx + 0.5, bottom + 3)
                fig.text(
                    x,
                    y,
                    name,
                    fontsize=8,
                    rotation=45,
                    rotation_mode="anchor",
                    ha="right",
                    va="top",
                )
    plt.rcParams["pdf.fonttype"] = 42
    overlay = t / "labels.pdf"
    fig.savefig(overlay, transparent=True)
    plt.close(fig)
    tex = (
        r"""\documentclass{article}
    \usepackage[a4paper,margin=0pt]{geometry}
    \usepackage{graphicx}
    \pagestyle{empty}
    \begin{document}
    \AddToHookNext{shipout/foreground}{\setlength{\unitlength}{1bp}\begin{picture}(0,0)
    """
        + "\n".join(
            r"\put(0,-841.89){\includegraphics[width=595.276bp]{" + str(f) + "}}"
            for f in (src, overlay)
        )
        + r"""
    \end{picture}}
    \null\end{document}"""
    )
    (tmp / "rotate.tex").write_text(tex)
    compile_pdf(tmp, "rotate.tex")


def compile_pdf(folder, name):
    subprocess.run(["tectonic", "-X", "compile", name], cwd=folder, check=True)


def finish():
    distributions_by_model = {}
    scores = compute(distributions_by_model)
    with (OUT / "pooled_reliability_scores.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)
    compare()
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        panel = tmp / "panel.pdf"
        with plt.rc_context(plt.rcParamsDefault):
            draw(scores, panel, distributions_by_model)
        # Recreate the manuscript composition from the freshly rendered maps and scores.
        assemble(panel, tmp, "intermediate", orig=OUT / "figure4_combined.pdf")
        intermediate = OUT / "intermediate.pdf"
        reposition_legend(intermediate, tmp)
        with plt.rc_context(plt.rcParamsDefault):
            rotate_labels(tmp / "legend.pdf", tmp)
        assemble(panel, tmp, "figure4_combined", orig=tmp / "rotate.pdf")
        intermediate.unlink()
        (OUT / "intermediate.png").unlink()
