# Reproduction details

Run these commands from the repository root after setting the paths in the [README](../README.md#inputs).

## Build the simulation environment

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

## Regenerate emitter patterns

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

## Verification on the shared cluster

A clean Git clone and a newly installed Python 3.12 plotting environment regenerated the complete figure from the separately extracted input bundle. The Figure 4 PNG matched byte-for-byte, the PDF matched after ignoring its creation timestamp, and all 124 rows of the four output tables matched the archived tables exactly. The input bundle passed all 476 SHA-256 checks.

All 410 emitter arrays were regenerated on CPU. The largest absolute deviation in normalized drive was 0.00000396. The 34 retinotopic arrays and the 120 Energy orientation-offset arrays matched exactly. A new installation of the pinned simulator Python packages, using the existing MPI-enabled NEST and step-current binaries, constructed all 26 optical experiment schedules and verified all 6,160 presentations against their patterns, intensities and trial IDs.

A fresh export from the archived retinotopic calibration spikes reproduced all 3,750,000 firing rates exactly (20 trials × 4 gratings × 46,875 neurons), along with the neuron IDs, trial IDs and stimulus names. Recomputing panel C from those rates gave −0.0531766343 for excitatory and −0.0512919767 for inhibitory neurons.

Fresh natural-vision and retinotopic simulations each presented the 0° grating once, using one exclusive node and 16 MPI ranks. Both completed through spike export (13 min 56 s visual, 21 min 15 s optical). The new optical rates at 0.025 matched the corresponding first archived presentation for every excitatory and inhibitory neuron, with zero maximum error. Visual presentation order in the 20-trial reference was shuffled, so the single visual run has a different stimulus history. The complete figure and multi-trial score checks above use archived recordings. Production-scale simulations and a new native NEST build were outside this verification run.


## Provenance

The paper inputs are identified by content because the working manuscript included uncommitted changes. The SHA-256 of the manuscript source (`main.tex`) is `21fb1dec345179542a193ca78ae2e30598b868c791cd7959faff179b0cf63a63` and the compiled manuscript SHA-256 is `15b573bfb4da70d23b16df128e8474b470404ac0532c4fca70c4ae444f254f8d`. The full stimulation figure was the default `figure4_combined.pdf` in the `figure4_calibrated_mnist_8tr` output directory.

| Result or stage | Source used in the paper archive | Reproduction entry point |
|---|---|---|
| Normal-vision targets and optical spiking model | LSV1M model, param_nat_img, static-image and optogenetic experiment factories | `LSV1M/`, `simulate.py` |
| Retinotopic, BRCNN, Energy, BCNN and shuffled patterns | Image-creation notebook, create_energy_patterns, create_cnn_patterns and create_random_orientation_patterns | `patterns/` |
| Orientation offsets and displacements | robustness_patterns and robustness_runtime, standard eight-trial MNIST manifest | `patterns/predict.py`, `LSV1M/shifts.py`, `offsets.json` |
| Spike-to-rate extraction | analyze_calibration and verify_pilot window, trial and identity handling | `LSV1M/export.py` |
| Figure 4A–B | figure4_calibrated_mnist, figure4_combined, render_figure4_ret_low_preview, original notebook response renderer | `figure4.py`, `maps.py` |
| Figure 4C–F | figure4_combined and figure4_matched_robustness, final source and score tables | `figure4.py`, `figure4_combined.py`, `figure4_matched_robustness.py` |

`conditions.json` maps every condition to its input directory, trial count and response file. `reference/datastores.json` records the originating raw datastore and the hash of its actual modified parameters. Those paths are relative to the original archive. Raw spike datastores are needed only to repeat the spike extraction independently of simulation. The author-supplied HDF5 exports in the bundle suffice for all figure commands.
