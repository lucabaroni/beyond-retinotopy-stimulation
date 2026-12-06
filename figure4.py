"""Render the paper layout with matched eight-repeat optical MNIST conditions."""
import os
from pathlib import Path
import json

import h5py
import numpy as np
import figure4_combined as figure
from figure4_matched_robustness import calculate

BASE = Path(os.environ.get("STIM_RESPONSES", figure.ROOT)) / "optostim_energy"
figure.RUN = BASE / "robustness_standard_8"
extension = BASE / "grating_extension_20261126"
slow = BASE / "mnist_followup_slow8_20261127"
mnist = BASE / "comparison/mnist"
calibration = BASE / "calibration"
protocols = [
    (0.10, calibration / "brcnn_intensity_0.10", mnist / "brcnn_mnist"),
    (0.10, calibration / "energy_intensity_0.10", mnist / "energy_mnist"),
    (0.25, extension / "brcnn_random501_grating_i0.25", slow / "brcnn_random501_mnist_i0.25_8tr"),
    (0.30, extension / "cnn10_grating_i0.3", BASE / "mnist_selected_20261126/cnn10_mnist_i0.3_8tr"),
    (
        0.05,
        BASE / "retinotopic_calibration/retinotopic_intensity_0.05",
        slow / "retinotopic_mnist_i0.05_8tr",
    ),
]


def main():
    figure.OUT = figure.OUTPUT
    selected = protocols
    figure.OUT.mkdir(parents=True, exist_ok=True)
    sources, records = {}, []
    figure.CONDITIONS = [[], []]
    for group, reference in enumerate([calibration, mnist]):
        visual = reference / "visual_responses.h5"
        for intensity, grating, digit in selected:
            prefix = (grating, digit)[group]
            name = prefix.name
            optical = prefix.parent / (name + "_responses.h5")
            count = (20, 8)[group]
            with h5py.File(optical) as f, h5py.File(visual) as v:
                np.testing.assert_array_equal(v["trial_ids"][:], np.arange(20))
                np.testing.assert_array_equal(f["trial_ids"][:count], np.arange(count))
                assert len(v["stimulus_names"]) == (4, 30)[group]
                np.testing.assert_array_equal(f["stimulus_names"][:], v["stimulus_names"][:])
                for pop in figure.POPS:
                    np.testing.assert_array_equal(
                        f[pop + "_neuron_ids"][:], v[pop + "_neuron_ids"][:]
                    )
                    sources[name, pop] = dict(
                        optical_file=optical,
                        visual_file=visual,
                        intensity=intensity,
                        trials=slice(0, count),
                    )
            figure.CONDITIONS[group].append(name)
            records.append(
                dict(
                    condition=name,
                    intensity=intensity,
                    optical_file=str(optical),
                    visual_file=str(visual),
                    optical_trial_ids=list(range(count)),
                    visual_trials=20,
                )
            )
    (figure.OUT / "sources.json").write_text(json.dumps(records, indent=2) + "\n")
    data = figure.statistics(sources)
    curves = calculate(figure, sources, data)
    figure.render(sources, data, curves)
    from pooled_figure import finish
    finish()


if __name__ == "__main__":
    main()
