import numpy as np


def sampled_image(coor_x, coor_y, parameters, shift_um=0):
    from scipy.interpolate import interp2d

    array = np.load(parameters.image_path, allow_pickle=False)
    if array.ndim != 2 or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError("Invalid image")
    # Preserve interp2d historical output axes: rows are queried y, columns x.
    # Consequently rightward in the saved/displayed pattern shifts array axis 1,
    # which the mixing code maps to cortical y (not cortical x).
    return (
        interp2d(
            np.linspace(-2500, 2500, array.shape[0]),
            np.linspace(-2500, 2500, array.shape[1]),
            array,
            fill_value=0,
        )(coor_x[:, 0] - shift_um, coor_y[0, :])
        * parameters.intensity
    )
