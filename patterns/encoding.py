"""Generate energy-model patterns in the historical Model X cortical layout."""

import inspect
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import os
import pickle
from models import BRCNN_no_scaling, EnergyModel

BRCNN_CHECKPOINT = Path(os.environ["BRCNN_CHECKPOINT"])
ENERGY_CHECKPOINT = Path(os.environ["ENERGY_CHECKPOINT"])
PREFERENCES = Path(os.environ["STIM_GEOMETRY"])
PIXEL_MIN, PIXEL_MAX = -1.8347, 2.1465


def get_neuron_indices(neurons_subset):
    """Get excitatory and inhibitory neuron indices based on subset."""
    neuron_ranges = {
        "0": (np.arange(20000), np.arange(5000)),
        "1": (np.arange(20000, 37500), np.arange(5000, 9375)),
        "both": (np.arange(37500), np.arange(9375)),
    }

    if neurons_subset not in neuron_ranges:
        raise ValueError("neurons_subset must be '0', '1', or 'both'")

    return neuron_ranges[neurons_subset]


def get_population_indices(population, exc_neuron_idxs, inh_neuron_idxs):
    """Get combined neuron indices based on population type."""
    if population == "both":
        return list(exc_neuron_idxs) + list(inh_neuron_idxs + 37500)
    elif population == "exc":
        return list(exc_neuron_idxs)
    elif population == "inh":
        return list(inh_neuron_idxs + 37500)
    else:
        raise ValueError("population must be 'both', 'exc', or 'inh'")


def get_positions_and_orientations(pos_ori_path, neuron_idxs):
    """Load and process positions and orientations for neurons."""
    with open(pos_ori_path, "rb") as stream:
        pos_ori = pickle.load(stream)

    pos_x = np.concatenate([pos_ori["V1_Exc_L23"]["pos_x"], pos_ori["V1_Inh_L23"]["pos_x"]])
    pos_y = np.concatenate([pos_ori["V1_Exc_L23"]["pos_y"], pos_ori["V1_Inh_L23"]["pos_y"]])
    ori = np.concatenate([pos_ori["V1_Exc_L23"]["ori"], pos_ori["V1_Inh_L23"]["ori"]])

    pos_x = torch.Tensor(pos_x)[neuron_idxs]
    pos_y = torch.Tensor(pos_y)[neuron_idxs]
    ori = torch.Tensor(ori)[neuron_idxs]

    return pos_x, pos_y, ori


def data_info(count):
    return {
        "all_sessions": dict(
            input_dimensions=(1, 1, 55, 55), input_channels=1, output_dimension=count
        )
    }


def load_models(device):
    exc_indices, inh_indices = get_neuron_indices("0")
    neuron_ids = get_population_indices("both", exc_indices, inh_indices)
    pos1, pos2, orientation = get_positions_and_orientations(str(PREFERENCES), neuron_ids)
    preferences = torch.stack((pos1 / 5.5, -pos2 / 5.5, orientation / np.pi), -1)
    checkpoint = torch.load(BRCNN_CHECKPOINT, map_location="cpu")
    config = {
        key: value
        for key, value in checkpoint["config"].items()
        if key in inspect.signature(BRCNN_no_scaling).parameters
    }
    config.update(
        num_rotations=32,
        stride=1,
        input_regularizer="LaplaceL2norm",
        input_kern=checkpoint["config"].get("input_kern", 3),
        upsampling=checkpoint["config"].get("upsampling", 1),
        use_avg_reg=False,
        data_info=data_info(len(neuron_ids)),
    )
    brcnn = BRCNN_no_scaling({}, seed=0, **config)
    missing = brcnn.load_state_dict(checkpoint["core_state_dict"], strict=False)
    assert not missing.unexpected_keys
    assert all(key.startswith("readout.") for key in missing.missing_keys)
    brcnn.readout["all_sessions"].mu.data[0, 0, :, 0].copy_(preferences)
    brcnn.to(device).eval().requires_grad_(False)

    checkpoint = torch.load(ENERGY_CHECKPOINT, map_location="cpu")
    config = dict(checkpoint["model_config"], data_info=data_info(len(neuron_ids)))
    energy = EnergyModel({}, seed=0, **config)
    energy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    torch.testing.assert_close(energy.positions_x, -pos2, rtol=0, atol=0)
    torch.testing.assert_close(energy.positions_y, pos1, rtol=0, atol=0)
    torch.testing.assert_close(energy.orientations, -orientation, rtol=0, atol=0)
    energy.to(device).eval().requires_grad_(False)
    return brcnn, energy, preferences, np.asarray(neuron_ids)


def load_image(path):
    image = Image.open(path).convert("L").resize((55, 55), Image.Resampling.BILINEAR)
    return torch.tensor(
        np.asarray(image) / 255 * (PIXEL_MAX - PIXEL_MIN) + PIXEL_MIN, dtype=torch.float32
    )[None, None]


def cortical_indices(preferences, device):
    """Reproduce the notebook's float32 nearest-neuron lookup and vertical flip."""
    positions = preferences[:, :2].cpu()
    row_min, row_max = positions[:, 0].min(), positions[:, 0].max()
    col_min, col_max = positions[:, 1].min(), positions[:, 1].max()
    rows = torch.stack([-(row_min + (row_max - row_min) * index / 219) for index in range(220)])
    columns = torch.stack([-(col_min + (col_max - col_min) * index / 219) for index in range(220)])
    row_grid, column_grid = torch.meshgrid(rows, columns, indexing="ij")
    queries = torch.stack((row_grid.flatten(), column_grid.flatten()), -1).to(device)
    positions = positions.to(device)
    indices = []
    for start in range(0, len(queries), 128):
        query = queries[start : start + 128]
        distance = torch.sqrt(
            (positions[None, :, 1] - query[:, None, 1]) ** 2
            + (positions[None, :, 0] - query[:, None, 0]) ** 2
        )
        indices.append(distance.argmin(1).cpu())
    lookup = torch.cat(indices).reshape(220, 220)
    for row, column in [(0, 0), (0, 219), (219, 0), (219, 219), (73, 146), (110, 110)]:
        distance = torch.sqrt(
            (preferences[:, 1] - columns[column]) ** 2 + (preferences[:, 0] - rows[row]) ** 2
        )
        assert lookup[row, column] == distance.argmin()
    return np.flipud(lookup.numpy()).copy()


def energy_predict(model, images, chunk=512):
    """Evaluate the native EnergyModel forward in neuron blocks."""
    predictions = []
    saved = {
        key: getattr(model, key)
        for key in ("positions_x", "positions_y", "orientations", "meshgrid_x", "meshgrid_y")
    }
    try:
        for start in range(0, model.num_neurons, chunk):
            for key, value in saved.items():
                setattr(model, key, value[start : start + chunk])
            predictions.append(model(images).cpu())
    finally:
        for key, value in saved.items():
            setattr(model, key, value)
    return torch.cat(predictions, 1).numpy()
