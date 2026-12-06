# Beyond Retinotopy · stimulation experiments

This is the companion repository for the stimulation experiments in *Beyond retinotopy: exploiting native visual representations in cortical neuroprostheses for vision loss remediation* by Luca Baroni, Martin Picek, Saumil Patel, Andreas S. Tolias, and Jan Antolik. The code for the encoding experiments is available in the [encoding repository](https://github.com/lucabaroni/brcnn-cortical-prostheses).

![Figure 4. Visually and optogenetically evoked responses to gratings and MNIST digits, stimulation fidelity across five protocols, and sensitivity to orientation and position errors.](docs/figure4.png)

## Inputs

Obtain `beyond-retinotopy-stimulation-inputs-0.05.tar.gz` (408 MB) from the shared directory beside this checkout or request it from the authors. It contains the saved responses, stimuli, emitter patterns, neuron geometry and model checkpoints. From the repository root:

```bash
export REPO="$PWD"
export STIM_DATA="$REPO/../stimulation-inputs"
export STIM_OUTPUT="$REPO/../paper-panels"
mkdir -p "$STIM_DATA"
tar -xzf "$REPO/../beyond-retinotopy-stimulation-inputs-0.05.tar.gz" -C "$STIM_DATA"
(cd "$STIM_DATA" && sha256sum --quiet -c "$REPO/reference/inputs.sha256")
```

## Regenerate Figure 4 from saved responses

Install Tectonic and Ghostscript on your PATH for PDF assembly and rasterization. The CPU workflow writes Figure 4 and its score and comparison tables. Panels E–F pool excitatory and inhibitory neurons. Panel G compares the five protocols within visual-reliability quintiles.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python figure4.py
.venv/bin/python verify.py "$STIM_OUTPUT"
.venv/bin/python reliability_map.py  # supplementary spatial reliability map (S2)
```

## Rerun the LSV1M simulations

Activate the paper’s simulation environment or follow the [environment setup](docs/reproduction.md#build-the-simulation-environment). Each Slurm job requests one exclusive node, 16 MPI ranks, one CPU per rank and 512000 MB of memory. Archived BCNN runs took about 8 hours for gratings and 13 hours for MNIST. Use paths visible to the compute nodes and one shared budget directory per account. The launcher submits jobs held and counts other allocations toward the eight-node, half-cluster cap.

```bash
export STIM_WORK="$REPO/../stimulation-runs"
export STIM_EXPORT="$REPO/../new-responses"
export STIM_BUDGET="$REPO/../stimulation-budget"

python simulate.py retinotopic_intensity_0.05 --first-image  # one image, one trial
python simulate.py retinotopic_intensity_0.05                # full grating condition
```

For **panels A–D**, pass one condition name to `simulate.py`. Intensities below are the calibrated values used in the manuscript figure.

| Protocol | Intensity | Grating condition | MNIST condition |
|---|---:|---|---|
| Natural vision | — | `visual_grating` | `visual_mnist` |
| BRCNN | 0.10 | `brcnn_intensity_0.10` | `brcnn_mnist` |
| Energy | 0.10 | `energy_intensity_0.10` | `energy_mnist` |
| Shuffled-orientation BRCNN | 0.25 | `brcnn_random501_grating_i0.25` | `brcnn_random501_mnist_i0.25_8tr` |
| BCNN | 0.30 | `cnn10_grating_i0.3` | `cnn10_mnist_i0.3_8tr` |
| Retinotopic | 0.05 | `retinotopic_intensity_0.05` | `retinotopic_mnist_i0.05_8tr` |

Visual targets and optical gratings use 20 trials. For MNIST the figure uses optical trials 0–7, including the first eight of the 20 recorded BRCNN and Energy baseline trials.

For **panels E–F**, BRCNN and Energy each use four orientation offsets (15°, 30°, 45°, 60°) and four lateral shifts (100, 250, 500, 1000 µm). Example condition names are `brcnn_mnist_orientation_15` and `energy_mnist_shift_500`. To submit all 28 conditions once, start with fresh work and export directories:

```bash
python -c 'import json; print(*json.load(open("conditions.json")), sep="\n")' |
while IFS= read -r condition; do python simulate.py "$condition" || exit 1; done

# Once all response exports are complete:
STIM_RESPONSES="$STIM_EXPORT" OPENBLAS_NUM_THREADS=1 .venv/bin/python figure4.py
```

The [condition registry](conditions.json) lists every input and response file. See the [reproduction details](docs/reproduction.md) for emitter-pattern generation, provenance and validation.
