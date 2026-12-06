import numpy as np


def correlation(a, b, axis):
    a = a - a.mean(axis=axis, keepdims=True)
    b = b - b.mean(axis=axis, keepdims=True)
    denominator = np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis)
    return np.divide(
        np.sum(a * b, axis=axis),
        denominator,
        out=np.full(denominator.shape, np.nan),
        where=denominator > 0,
    )
