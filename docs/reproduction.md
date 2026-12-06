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

## Manuscript and reference outputs

The supplied manuscript PDF has SHA-256 `8008e023665ca81157b7a1a9fbae04854b0728c6bd18758b7f1ffd9bf89895a6`. Its Methods specify retinotopic intensity 0.05 for gratings and MNIST. The archived figure source is `figure4_reliability_drafts/figure4_retinotopic_0_05_mean_ci.png`. The reference tables come from `figure4_calibrated_mnist_8tr_ret_005` and `figure4_reliability_drafts/retinotopic_0.05_analysis`.

A clean checkout regenerated Figure 4 byte-for-byte from the 476 checksum-verified bundle files (Python 3.12, Ghostscript 10.02.1 and Tectonic 0.17). All 217 rows of the six tables agreed with the archived values. Three Student-t probability cells differed by at most two floating-point units in the last place. The supplementary spatial map matched the archived viridis map pixel for pixel, and its three regional summaries matched exactly.

A fresh LSV1M simulation presented the 0° grating once at 0.05. Simulation and spike export took 21 min 15 s on one exclusive node with 16 MPI ranks. All 37,500 excitatory and 9,375 inhibitory neuron IDs and firing rates matched the archived trial exactly. The full grating and MNIST comparisons above used saved multi-trial responses.

| Result or stage | Source used in the paper archive | Reproduction entry point |
|---|---|---|
| Normal-vision targets and optical spiking model | LSV1M model, param_nat_img, static-image and optogenetic experiment factories | `LSV1M/`, `simulate.py` |
| Retinotopic, BRCNN, Energy, BCNN and shuffled patterns | Image-creation notebook, create_energy_patterns, create_cnn_patterns and create_random_orientation_patterns | `patterns/` |
| Orientation offsets and displacements | robustness_patterns and robustness_runtime, standard eight-trial MNIST manifest | `patterns/predict.py`, `LSV1M/shifts.py`, `offsets.json` |
| Spike-to-rate extraction | analyze_calibration and verify_pilot window, trial and identity handling | `LSV1M/export.py` |
| Figure 4A–B | figure4_calibrated_mnist, figure4_combined, render_figure4_ret_low_preview, original notebook response renderer | `figure4.py`, `maps.py` |
| Figure 4C–D and population-specific robustness tables | figure4_combined and figure4_matched_robustness, final source and score tables | `figure4.py`, `figure4_combined.py`, `figure4_matched_robustness.py` |
| Figure 4E–G | figure4_pooled_reliability, compare_mnist_quintile_distributions and manuscript layout | `pooled_figure.py` |
| Supplementary cortical reliability map | map_mnist_reliability_quintiles | `reliability_map.py` |

`conditions.json` maps every condition to its input directory, trial count and response file. `reference/datastores.json` records the originating raw datastore and the hash of its actual modified parameters. Those paths are relative to the original archive. Raw spike datastores are needed only to repeat the spike extraction independently of simulation. The author-supplied HDF5 exports in the bundle suffice for all figure commands.
