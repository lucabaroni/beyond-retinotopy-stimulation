import numpy as np
import torch
import torch.nn.functional as F


def shuffled_grid(preferences, device):
    size = 501
    positions = preferences[:, :2]
    axes = [
        torch.stack([-(v.min() + (v.max() - v.min()) * i / (size - 1)) for i in range(size)])
        for v in positions.T
    ]
    queries = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2).to(device)
    positions = positions.to(device)
    indices = []
    for query in queries.split(128):
        distance = torch.sqrt(
            (positions[None, :, 1] - query[:, None, 1]) ** 2
            + (positions[None, :, 0] - query[:, None, 0]) ** 2
        )
        indices.append(distance.argmin(1).cpu())
    output_lookup = np.flipud(torch.cat(indices).reshape(size, size).numpy()).copy()
    random_grid = preferences[output_lookup.ravel()].to(device).clone()
    angles = np.random.default_rng(0).uniform(0, 180, size=(size, size)).astype(np.float32)
    # Preserve the historical Model X angle convention: theta/pi = degrees/180.
    random_grid[:, 2] = torch.from_numpy(angles.ravel() / 180).to(device)

    return random_grid


def sample(features, grid, output_shape):
    volume = torch.cat((features, features[:, :1]), dim=1)[:, None]
    return (
        F.grid_sample(
            volume,
            grid[None, None, :, None],
            align_corners=True,
            padding_mode="border",
            mode="bilinear",
        )
        .reshape(output_shape)
        .cpu()
        .numpy()
    )
