# Beyond Retinotopy · stimulation experiments

Reproduce the optogenetic stimulation results in *Beyond Retinotopy: Exploiting Native Visual Representations in Cortical Neuroprostheses for Vision Loss Remediation*. This repository follows the November 28, 2026 shared manuscript build. Figure 4 includes five stimulation protocols and two map-error experiments. Figures 2, 3D–F and S1 report encoding results. In particular, S1 perturbs the encoder’s map and scores held-out predictions, whereas Figure 4E–F apply perturbations during stimulation and score simulated spikes. The encoding experiments have a [companion repository](https://github.com/lucabaroni/brcnn-cortical-prostheses).

## Paper conditions

| Protocol | Simulator intensity, gratings and digits | Emitter pattern |
|---|---:|---|
| BRCNN | 0.10 | Frozen rotation-equivariant core, retinotopic position and orientation |
| Energy | 0.10 | Frozen energy model in the same cortical layout |
| Shuffled-orientation BRCNN | 0.25 | Independent uniform orientation per 501 × 501 output pixel, seed 0, fixed across images |
| BCNN | 0.30 | Fixed-position readout, trial 10, epoch 18 |
| Retinotopic | 0.025 | Central five degrees of luminance mapped to cortex |

Figure 4A–D uses four gratings (0°, 45°, 90°, 135°) and 30 standard MNIST digits. The gratings are the calibration set. The normal-vision reference has 20 trials. All five optical grating series have 20 trials. For MNIST the figure uses optical trials 0–7. The underlying BRCNN and Energy baseline runs have 20 trials and the other three have eight. A full rerun preserves those original lengths.

Figure 4E–F uses the same standard MNIST targets. BRCNN and Energy at 0.10 each have four positive orientation offsets (15°, 30°, 45°, 60°) and four lateral shifts (100, 250, 500, 1000 µm). Each nonzero condition has eight trials. Each curve shares its zero-offset point with the baseline in panel C. The shift acts on the interpolated emitter drive with zero fill at the boundary. The 10 µm emitter pitch is fixed throughout.

The Figure 4 caption, final figure script, response-file trial IDs and archived simulation parameters support these values. The Methods still describe 20 optical trials for MNIST and a shared calibrated intensity. The older project notes also give 0.0125 for retinotopic stimulation. Use the values above to reproduce the actual figure. The saved source PDF has SHA-256 `2d8f66124a6b52efce5eedede1d8f8377ad2c4092daa6998ae93d07019d71027`.

## Inputs

Obtain **beyond-retinotopy-stimulation-inputs.tar.gz** from the shared directory containing this checkout, or request that file from the authors. The local bundle is 406,001,267 bytes. It contains all 28 saved response HDF5 files, the final emitter patterns, the 34 input PNGs, the neuron geometry and the three frozen checkpoints. It uses the original relative data layout so each result can be traced to its source. `reference/inputs.sha256` lists individual files. The code repository also includes the 34 input images, the cortical orientation map and the light-propagation profile.

From the repository root, set paths to suit your system. Use a shared filesystem for simulation inputs and outputs on a cluster.

```bash
export REPO="$PWD"
export INPUT_BUNDLE="$REPO/../beyond-retinotopy-stimulation-inputs.tar.gz"
export STIM_DATA="$REPO/../stimulation-inputs"
export STIM_OUTPUT="$REPO/../paper-panels"
echo "ad21e19193f1bf2c5a85d64d6b9474188076612867fb47a23a04e3a41774ceb8  $INPUT_BUNDLE" | sha256sum -c -
mkdir -p "$STIM_DATA"
tar -xzf "$INPUT_BUNDLE" -C "$STIM_DATA"
(cd "$STIM_DATA" && sha256sum --quiet -c "$REPO/reference/inputs.sha256")
```

## Regenerate figures from saved responses

Use Python 3.12 and the pinned plotting dependencies. This path runs on CPU without Slurm, NEST, model training or simulation. Allow a few minutes and several GB of RAM. Use `STIM_GEOMETRY` to override the bundled geometry if necessary.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python figure4.py
.venv/bin/python verify.py "$STIM_OUTPUT"
```

- **Figure 4A–B** shows targets, emitter drive and visually or optically evoked excitatory responses. Examples are gratings 045 and 000 and digits 00000 and 00001.
- **Figure 4C** centers each neuron across stimuli separately for vision and stimulation, then correlates the two populations within each image. **Figure 4D** correlates each neuron’s tuning across images and uses a common finite-neuron mask across protocols. `panel_scores.csv` contains 40 rows across both populations, stimulus sets and metrics.
- **Figure 4C–D inference** uses paired leave-one-image-out estimates on MNIST. `mnist_contrasts.csv` contains the 16 BRCNN comparisons, with Holm correction across that family.
- **Figure 4E–F** uses the panel C metric, including recentering after omitting each image. `robustness_scores.csv` contains 36 points, including the shared baselines. `robustness_contrasts.csv` contains all 32 paired baseline-versus-offset tests, Holm corrected together. Both files include excitatory and inhibitory results.

`verify.py` checks the reference tables and Figure 4 PNG. To compare the PDF with a manuscript checkout, append `--manuscript-pdf /path/to/figures/figure_4_calibrated.pdf`. This comparison ignores PDF creation time.

## Generate the stimulation patterns again

Use a separate Python 3.9 environment for the checkpoint-era model code. The figure bundle includes each model’s trained state. The training code belongs to the companion project. Run in a new destination to keep the archived input patterns available for comparison.

```bash
python3.9 -m venv "$REPO/../pattern-env"
PRED="$REPO/../pattern-env/bin/python"
"$PRED" -m pip install -r patterns/requirements.txt
export STIM_GEOMETRY="$STIM_DATA/geometry/pos_and_ori.pkl"
export BRCNN_CHECKPOINT="$STIM_DATA/weights/brcnn.pth"
export ENERGY_CHECKPOINT="$STIM_DATA/weights/energy.pth"
export BCNN_CHECKPOINT="$STIM_DATA/weights/bcnn.pt"
export GENERATED="$REPO/../generated-stimulation-inputs"
mkdir -p "$GENERATED"
cp -R "$REPO/Images" "$GENERATED/"
for folder in gratings MNIST_220x220; do
  "$PRED" patterns/retinotopy.py "$GENERATED/Images/$folder" "$GENERATED/Images_for_optostim/retinotopic/$folder"
done
"$PRED" patterns/predict.py "$GENERATED" --device cpu
```

The learned predictors use original image normalization, electrode-to-neuron lookup and clipping. The orientation perturbations change the BRCNN readout angle or the Energy model orientation before the forward pass. Lateral displacement is applied in the simulator, so those jobs reuse the baseline patterns. For an independent numerical check, use `python compare_patterns.py "$STIM_DATA" "$GENERATED"` in the plotting environment. Floating-point kernels can vary by hardware.

## Run the LSV1M simulations

The recorded stack used NEST 3.4 with MPI, Open MPI 4.1.6, the NEST step-current module, and Python 3.12.3. On the shared cluster use the existing paper simulation environment. For a new installation, build NEST with Python bindings, MPI, OpenMP and GSL, install the step-current module against that same NEST, and install the pinned Python dependencies into that environment. Keep the NEST/MPI runtime libraries visible to Slurm workers. The Python requirements pin the laboratory PyNN, Imagen and Mozaik revisions. The Mozaik revision matches the installed simulator and datastore Python modules used here.

```bash
# Start in a Python 3.12 virtual environment with a C++ toolchain, CMake,
# Open MPI development headers and GSL development headers.
# Skip the NEST build on a host that already has the paper runtime.
python -m pip install numpy==1.26.4 Cython==3.0.11
git clone --branch v3.4 --depth 1 https://github.com/nest/nest-simulator.git "$REPO/../nest-src"
cmake -S "$REPO/../nest-src" -B "$REPO/../nest-build" \
  -DCMAKE_INSTALL_PREFIX="$VIRTUAL_ENV" -DPython_EXECUTABLE="$(command -v python)" \
  -Dwith-python=ON -Dwith-mpi=ON -Dwith-openmp=ON -Dwith-gsl=ON -Dwith-optimize=-O3
cmake --build "$REPO/../nest-build" -j 4
cmake --install "$REPO/../nest-build"
source "$VIRTUAL_ENV/bin/nest_vars.sh"

# Install the extension using the matching nest-config.
git clone https://github.com/CSNG-MFF/nest-step-current-module.git "$REPO/../stepcurrent-src"
git -C "$REPO/../stepcurrent-src" checkout fe91c0345a602d564a74ebe0ea2c66d9a4157005
cmake -S "$REPO/../stepcurrent-src" -B "$REPO/../stepcurrent-build" -Dwith-nest="$(command -v nest-config)" -Dwith-mpi=ON
cmake --build "$REPO/../stepcurrent-build" -j 4
cmake --install "$REPO/../stepcurrent-build"
python -m pip install -r LSV1M/requirements.txt
python -c 'import nest; nest.Install("stepcurrentmodule")'
```

Each simulation reserves **one exclusive node, 16 MPI ranks, one CPU and thread per rank, and 512000 MB requested memory**. Simulations present each stimulus for 560 ms with 150 ms blank intervals after a 270 ms initialization. The archived BCNN calibration grating job took 7 h 38 min including export, and its eight-trial MNIST job took 12 h 46 min. Durations depend on the node and condition. Allow several GB of shared storage per raw datastore. The launcher submits jobs held and invokes `optostim_energy/node_budget.py start`. Admission counts the user’s other allocations and caps reservations at eight nodes and half the configured cluster. Use one shared `STIM_BUDGET` directory across all launchers for this account.

```bash
export STIM_WORK="$REPO/../stimulation-runs"
export STIM_EXPORT="$REPO/../new-responses"
export STIM_BUDGET="$REPO/../stimulation-budget"
# STIM_DATA can point to the extracted bundle or to GENERATED above.
# STIM_MPI defaults to pmix_v5. Set it to the site's Open MPI-compatible srun plugin.
python simulate.py visual_grating                 # visual target for A, C and D
python simulate.py retinotopic_intensity_0.025    # optical grating comparison
python simulate.py visual_mnist                   # target for B–F
python simulate.py brcnn_mnist_orientation_15     # one nonzero point in E
python simulate.py energy_mnist_shift_500         # one nonzero point in F
```

Individual Figure 4A–D reruns use the following arguments to `python simulate.py`.

| Protocol | Four gratings | Thirty MNIST digits |
|---|---|---|
| Natural vision | `visual_grating` | `visual_mnist` |
| BRCNN | `brcnn_intensity_0.10` | `brcnn_mnist` |
| Energy | `energy_intensity_0.10` | `energy_mnist` |
| Shuffled BRCNN | `brcnn_random501_grating_i0.25` | `brcnn_random501_mnist_i0.25_8tr` |
| BCNN | `cnn10_grating_i0.3` | `cnn10_mnist_i0.3_8tr` |
| Retinotopic | `retinotopic_intensity_0.025` | `retinotopic_mnist_i0.025_8tr` |

For panels E and F use `{brcnn,energy}_mnist_orientation_{15,30,45,60}` and `{brcnn,energy}_mnist_shift_{100,250,500,1000}`, passing one expanded condition name per job.

For a new full production run, use fresh work and export directories and submit every entry exactly once. The registry includes two natural-vision series, ten baseline optical series and sixteen perturbed optical series. Calibration gratings and MNIST runs use the intensities in the table. To check installation with one image and one trial, add `--first-image` to either a visual or an optical command. Its output is isolated in a `-smoke` directory.

```bash
python -c 'import json; print(*json.load(open("conditions.json")), sep="\n")' |
while IFS= read -r condition; do python simulate.py "$condition" || break; done
# After all jobs have completed and exported their responses:
export STIM_RESPONSES="$STIM_EXPORT"
OPENBLAS_NUM_THREADS=1 "$REPO/.venv/bin/python" figure4.py
```

`LSV1M/export.py` computes rates in Hz from the archived pre/main/post spike segments in the half-open [0, 560) ms window, aligns neurons by recorded IDs, and writes trial × stimulus × neuron arrays. Set `STIM_RESPONSES` only when supplying a complete alternative response tree. The figure scripts still obtain patterns and images from `STIM_DATA`. The reference checksum checks are for reconstruction from the original saved inputs.

## Verification on the shared cluster

A clean Git clone and a newly installed Python 3.12 plotting environment regenerated the complete figure from the separately extracted input bundle. The Figure 4 PNG matched byte-for-byte, the PDF matched after ignoring its creation timestamp, and all 124 rows of the four output tables matched the archived tables exactly. The input bundle passed all 476 SHA-256 checks.

All 410 emitter arrays were regenerated on CPU. The largest absolute deviation in normalized drive was 0.00000396. The 34 retinotopic arrays and the 120 Energy orientation-offset arrays matched exactly. A new installation of the pinned simulator Python packages, using the existing MPI-enabled NEST and step-current binaries, constructed all 26 optical experiment schedules and verified all 6,160 presentations against their patterns, intensities and trial IDs.

A fresh export from the archived retinotopic calibration spikes reproduced all 3,750,000 firing rates exactly (20 trials × 4 gratings × 46,875 neurons), along with the neuron IDs, trial IDs and stimulus names. Recomputing panel C from those rates gave −0.0531766343 for excitatory and −0.0512919767 for inhibitory neurons.

Fresh natural-vision and retinotopic simulations each presented the 0° grating once, using one exclusive node and 16 MPI ranks. Both completed through spike export (13 min 56 s visual, 21 min 15 s optical). The new optical rates at 0.025 matched the corresponding first archived presentation for every excitatory and inhibitory neuron, with zero maximum error. Visual presentation order in the 20-trial reference was shuffled, so the single visual run has a different stimulus history. The complete figure and multi-trial score checks above use archived recordings. Production-scale simulations and a new native NEST build were outside this verification run.


## Provenance

The paper inputs are identified by content because the working manuscript included uncommitted changes. The November 28 working `main.tex` SHA-256 is `21fb1dec345179542a193ca78ae2e30598b868c791cd7959faff179b0cf63a63` and the compiled manuscript SHA-256 is `15b573bfb4da70d23b16df128e8474b470404ac0532c4fca70c4ae444f254f8d`. The full stimulation figure was the default `figure4_combined.pdf` in the `figure4_calibrated_mnist_8tr` output directory.

| Result or stage | Source used in the paper archive | Reproduction entry point |
|---|---|---|
| Normal-vision targets and optical spiking model | LSV1M model, param_nat_img, static-image and optogenetic experiment factories | `LSV1M/`, `simulate.py` |
| Retinotopic, BRCNN, Energy, BCNN and shuffled patterns | Image-creation notebook, create_energy_patterns, create_cnn_patterns and create_random_orientation_patterns | `patterns/` |
| Orientation offsets and displacements | robustness_patterns and robustness_runtime, standard eight-trial MNIST manifest | `patterns/predict.py`, `LSV1M/shifts.py`, `offsets.json` |
| Spike-to-rate extraction | analyze_calibration and verify_pilot window, trial and identity handling | `LSV1M/export.py` |
| Figure 4A–B | figure4_calibrated_mnist, figure4_combined, render_figure4_ret_low_preview, original notebook response renderer | `figure4.py`, `maps.py` |
| Figure 4C–F | figure4_combined and figure4_matched_robustness, final source and score tables | `figure4.py`, `figure4_combined.py`, `figure4_matched_robustness.py` |

`conditions.json` maps every condition to its input directory, trial count and response file. `reference/datastores.json` records the originating raw datastore and the hash of its actual modified parameters. Those paths are relative to the original archive. Raw spike datastores are needed only to repeat the spike extraction independently of simulation. The author-supplied HDF5 exports in the bundle suffice for all figure commands.
