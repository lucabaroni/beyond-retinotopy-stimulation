from models import Encoder_no_scale
from neuralpredictors.layers.cores.conv2d import Stacked2dCore
from torch import nn
import torch.nn.functional as F
import torch
import numpy as np
from PIL import Image


class FixedPositionReadout(nn.Module):
    """Sample one shared scalar map; position is the only neuron-specific quantity."""

    def __init__(self, positions):
        super().__init__()
        assert positions.ndim == 2 and positions.shape[1] == 2
        self.register_buffer("positions", positions.detach().clone())

    def forward(self, x, data_key=None, **kwargs):
        assert x.ndim == 4 and x.shape[1] == 1
        grid = self.positions[None, :, None, :].expand(len(x), -1, -1, -1)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)[
            :, 0, :, 0
        ]

    def regularizer(self, data_key=None):
        return self.positions.new_zeros(())


def build(config, prefs, device):
    assert config["output_channels"] == 1 and config["readout_type"] == "fixed_position_only"
    core = Stacked2dCore(
        input_channels=1,
        hidden_channels=[config["feature_channels"]] * (config["layers"] - 1)
        + [config["output_channels"]],
        input_kern=config["input_kern"],
        hidden_kern=config["hidden_kern"],
        layers=config["layers"],
        stack=-1,
        gamma_input=config.get("gamma_input", 0.001),
        gamma_hidden=config.get("gamma_hidden", 0.0),
        input_regularizer="LaplaceL2norm",
        depth_separable=False,
    )
    # Deliberately never pass orientations to the CNN readout.
    return Encoder_no_scale(core, FixedPositionReadout(prefs[:, :2])).to(device)


def normalized_image(path, manifest):
    image = Image.open(path).convert("L").resize((55, 55), Image.Resampling.BILINEAR)
    raw = (np.asarray(image, dtype=np.float64) / 255 * 100).astype(np.float32)
    raw -= manifest["image_mean"]
    raw /= manifest["image_std"]
    return torch.from_numpy(raw)[None, None]
