"""Score the MNIST robustness series directly from the eight optical repetitions."""
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.stats import t
from metrics import correlation


def estimates(rates, visual):
    result = []
    for omit in range(-1, len(visual)):
        keep = np.arange(len(visual)) != omit
        a, v = rates[keep], visual[keep]
        result.append(correlation(a - a.mean(0), v - v.mean(0), axis=1).mean())
    assert np.isfinite(result).all()
    return np.asarray(result)


def uncertainty(values):
    n = len(values) - 1
    se = np.sqrt(n - 1) * values[1:].std()
    half = t.ppf(0.975, n - 1) * se
    return dict(raw_mean=values[0], ci_low=values[0] - half, ci_high=values[0] + half), se


def calculate(figure, sources, data):
    manifest = json.loads((Path(__file__).parent / "offsets.json").read_text())
    jobs = [
        j
        for j in manifest["jobs"]
        if j["kind"] in ("shift", "orientation") and j["family"] in ("brcnn", "energy")
    ]
    curves, tests, provenance = [], [], []
    for family, index in [("brcnn", 0), ("energy", 1)]:
        series = [j for j in jobs if j["family"] == family]
        if not series:
            continue
        name = figure.CONDITIONS[1][index]
        source = sources[name, figure.POPS[0]]
        optical = source["optical_file"]
        intensity = source["intensity"]
        conditions = [("baseline", 0, optical, intensity)]
        for j in series:
            assert j["parameters"]["experiments.num_trials"] == 8
            (level,) = j["parameters"]["experiments.intensities"]
            assert level == intensity
            conditions.append(
                (j["kind"], j["level"], figure.RUN / (j["name"] + "_responses.h5"), level)
            )
        with h5py.File(source["visual_file"]) as ref:
            np.testing.assert_array_equal(ref["trial_ids"][:], np.arange(20))
            for pop in figure.POPS:
                target = ref[pop][:].mean(0)
                for kind, level, path, drive in conditions:
                    with h5py.File(path) as f:
                        np.testing.assert_array_equal(
                            f["stimulus_names"][:], ref["stimulus_names"][:]
                        )
                        np.testing.assert_array_equal(
                            f[pop + "_neuron_ids"][:], ref[pop + "_neuron_ids"][:]
                        )
                        np.testing.assert_array_equal(f["trial_ids"][:8], np.arange(8))
                        if kind != "baseline":
                            assert len(f["trial_ids"]) == 8
                        reps = estimates(f[pop][:8].mean(0), target)
                    stats, se = uncertainty(reps)
                    common = dict(
                        family=family, kind=kind, level=level, population=pop, intensity=drive
                    )
                    curves.append(dict(**common, **stats))
                    if pop == figure.POPS[0]:
                        provenance.append(
                            dict(
                                **common,
                                optical_file=str(path),
                                visual_file=str(source["visual_file"]),
                                optical_trial_ids=list(range(8)),
                                visual_trials=20
                            )
                        )
                    if kind == "baseline":
                        baseline = reps
                        if family != "retinotopic":
                            panel = data[name, pop, "C"]
                            np.testing.assert_allclose(
                                [stats["raw_mean"], stats["ci_low"], stats["ci_high"]],
                                [panel["mean"], *panel["ci"]],
                                rtol=0,
                                atol=1e-12,
                            )
                    else:
                        diff = baseline - reps
                        dstats, se = uncertainty(diff)
                        tests.append(
                            dict(
                                **common,
                                baseline_minus_offset=diff[0],
                                ci_low=dstats["ci_low"],
                                ci_high=dstats["ci_high"],
                                p=2 * t.sf(abs(diff[0] / se), len(target) - 1)
                            )
                        )
    adjusted = 0.0
    for rank, row in enumerate(sorted(tests, key=lambda x: x["p"])):
        adjusted = max(adjusted, min(1.0, (len(tests) - rank) * row["p"]))
        row["holm_p"] = adjusted
    figure.export("robustness_scores.csv", curves)
    figure.export("robustness_contrasts.csv", tests)
    (figure.OUT / "robustness_sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return curves
