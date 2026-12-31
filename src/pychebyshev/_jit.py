"""Barycentric interpolation shared by NumPy and optional Numba builds."""

import numpy as np


def normalized_weights(diff, weights, distance):
    """Use the nearest gap as a common factor before dividing by node gaps."""
    terms = weights * (distance / diff)
    return terms / terms.sum()


def barycentric_interpolate_jit(x, nodes, values, weights, skip_check=False):
    diff = x - nodes
    nearest = np.abs(diff).argmin()
    distance = abs(diff[nearest])
    if not skip_check and distance == 0:
        return float(values[nearest])
    return float(np.dot(normalized_weights(diff, weights, distance), values))


try:
    from numba import njit
except ImportError:
    HAS_NUMBA = False
else:
    HAS_NUMBA = True
    normalized_weights = njit(cache=True)(normalized_weights)
    barycentric_interpolate_jit = njit(cache=True)(barycentric_interpolate_jit)
