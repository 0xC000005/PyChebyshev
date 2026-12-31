"""Scalar barycentric interpolation with an optional Numba implementation."""

import numpy as np


def normalized_weights(diff, weights, distance):
    """Use the nearest gap as a common factor before dividing by node gaps."""
    terms = weights * (distance / diff)
    return terms / terms.sum()


try:
    from numba import njit

    @njit(cache=True)
    def barycentric_interpolate_jit(x, nodes, values, weights, skip_check=False):
        distance = np.inf
        for i in range(len(nodes)):
            gap = abs(x - nodes[i])
            if not skip_check and gap == 0:
                return values[i]
            distance = min(distance, gap)

        numerator = 0.0
        denominator = 0.0
        for i in range(len(nodes)):
            term = weights[i] * (distance / (x - nodes[i]))
            numerator += term * values[i]
            denominator += term
        return numerator / denominator

    HAS_NUMBA = True

except ImportError:

    def barycentric_interpolate_jit(x, nodes, values, weights, skip_check=False):
        diff = x - nodes
        nearest = np.abs(diff).argmin()
        distance = abs(diff[nearest])
        if not skip_check and distance == 0:
            return float(values[nearest])
        return float(np.dot(normalized_weights(diff, weights, distance), values))

    HAS_NUMBA = False
