"""Sobol indices from Chebyshev coefficients, for independent inputs.

Each axis moves to polynomials that are orthonormal under the law of that input. The
first one is constant, so means are first coefficients and energies are sums of squares.

Reference: Sobol (2001), "Global sensitivity indices for nonlinear mathematical models".
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.special import ndtr

from pychebyshev.barycentric import _validate_length
from pychebyshev.tensor_train import _orth_left_core, _orth_right_core

# Variance this far below the squared mean is rounding noise from a constant.
# ChebyshevSharp uses the same floor.
_NOISE_FLOOR = 1e-28


def _near_tail(law, lo, hi):
    """Return the probability beyond [lo, hi] in the nearer tail, that of [lo, hi], and
    the quantile function of that tail.
    """
    if law.cdf(lo) > 0.5:  # Far above the median every cdf value rounds to 1.
        return law.sf(hi), law.sf(lo) - law.sf(hi), law.isf
    return law.cdf(lo), law.cdf(hi) - law.cdf(lo), law.ppf


def _input_laws(distributions, domain):
    """Return one law per dimension. None means uniform."""
    if distributions is None:
        return [None] * len(domain)
    _validate_length("distributions", distributions, len(domain))
    for d, (law, (lo, hi)) in enumerate(zip(distributions, domain, strict=True)):
        if law is not None and not _near_tail(law, lo, hi)[1] > 0:
            raise ValueError(f"distributions[{d}] has no probability in [{lo}, {hi}]")
    return distributions


def _orthonormal_transform(law, lo, hi, n):
    """Return the probability of [lo, hi] and the matrix that takes n Chebyshev
    coefficients to polynomials orthonormal under the law within [lo, hi].
    """
    # Trapezoid rule in a standard normal z, mapped through the quantile function.
    # It needs no density, and narrow laws and long tails keep their accuracy.
    z = np.linspace(-8, 8, 20 * n + 200)
    weights = np.exp(-z * z / 2)
    weights /= weights.sum()
    if law is None:
        probability, t = hi - lo, 2 * ndtr(z) - 1
    else:
        beyond, probability, quantile = _near_tail(law, lo, hi)
        x = np.clip(quantile(beyond + probability * ndtr(z)), lo, hi)
        t = ((x - lo) - (hi - x)) / (hi - lo)
    r = np.linalg.qr(np.sqrt(weights)[:, None] * chebvander(t, n - 1), mode="r")
    # Pieces with different degrees share a basis only if its signs are fixed.
    return probability, np.copysign(1.0, np.diag(r))[:, None] * r


def _compute_chebyshev_coefficients(
    tensor_values: np.ndarray, num_dimensions: int
) -> np.ndarray:
    """Convert tensor of function values at Chebyshev Type-I nodes to
    Chebyshev expansion coefficients using the canonical PyChebyshev DCT
    convention.

    Each axis is processed with the same convention used by
    ``ChebyshevApproximation._chebyshev_coefficients_1d``:
    reverse along the axis, apply DCT-II, divide by n, and halve c_0.

    Parameters
    ----------
    tensor_values : np.ndarray
        Shape (n_0, ..., n_{d-1}).  Values at tensor-product Type-I nodes.
    num_dimensions : int
        Number of dimensions (equals ``tensor_values.ndim``).

    Returns
    -------
    np.ndarray
        Chebyshev coefficient tensor of the same shape.
    """
    from scipy.fft import dct

    coeffs = tensor_values.copy().astype(np.float64)
    for axis in range(num_dimensions):
        n = coeffs.shape[axis]
        reversed_along = np.flip(coeffs, axis=axis)
        coeffs = dct(reversed_along, type=2, axis=axis) / n
    # Halve c_0 along every axis (per PyChebyshev convention)
    for d in range(num_dimensions):
        slicer = [slice(None)] * num_dimensions
        slicer[d] = 0
        coeffs[tuple(slicer)] *= 0.5
    return coeffs


def _piecewise_sobol(pieces, shape, domain, distributions):
    """Conditional energies of a grid of pieces. A dense model is one piece."""
    ndim = len(shape)
    laws = _input_laws(distributions, domain)
    transform = cache(_orthonormal_transform)
    blocks = []
    for index, piece in zip(np.ndindex(shape), pieces, strict=True):
        axes = [
            transform(law, lo, hi, n)
            for law, (lo, hi), n in zip(laws, piece.domain, piece.n_nodes, strict=True)
        ]
        volume = math.prod(probability for probability, _ in axes)
        if volume == 0:
            continue
        # Remove a common offset before the DCT. Subtracting a separate offset
        # per piece would also remove genuine jumps in the conditional means.
        if not blocks:
            offset = float(piece.tensor_values.flat[0])
        c = _compute_chebyshev_coefficients(piece.tensor_values - offset, ndim)
        if not np.isfinite(c).all():
            raise ValueError("sobol_indices() requires finite spectral coefficients")
        for axis, (_, r) in enumerate(axes):
            c = np.moveaxis(np.tensordot(r, c, (1, axis)), 0, axis)
        blocks.append((index, volume, c))

    mass = math.fsum(v for _, v, _ in blocks)
    mean = math.fsum(v * c.flat[0] for _, v, c in blocks) / mass
    for _, _, c in blocks:
        c.flat[0] -= mean
    # Centering only the constant mode retains both within- and between-piece energy.
    energy = math.fsum(v * np.sum(c * c) for _, v, c in blocks)
    if energy <= _NOISE_FLOOR * mass * (offset + mean) ** 2:
        energy = 0.0

    def constant_modes(keep):
        # Integrating out an axis selects its constant mode. Group the pieces that
        # differ only in the omitted intervals.
        groups = {}
        selection = tuple(slice(None) if d in keep else 0 for d in range(ndim))
        for index, volume, c in blocks:
            key = tuple(index[d] for d in keep)
            groups.setdefault(key, []).append((volume, c[selection]))

        return groups.values()

    def average(group):
        # Adaptive pieces can have different degrees on a shared interval.
        size = tuple(map(max, zip(*(p.shape for _, p in group), strict=True)))
        projected = np.zeros(size)
        for volume, p in group:
            projected[tuple(slice(n) for n in p.shape)] += volume * p
        mass = math.fsum(v for v, _ in group)
        return mass, projected / mass

    def first_energy(d):
        return sum(
            mass * np.sum(mean**2) for mass, mean in map(average, constant_modes((d,)))
        )

    def total_energy(d):
        # Everything that averaging over axis d removes: its nonconstant modes and
        # the differences between its intervals. Subtracting energies would lose weak inputs.
        result = sum(v * np.sum(np.moveaxis(c, d, 0)[1:] ** 2) for _, v, c in blocks)
        for group in constant_modes(tuple(i for i in range(ndim) if i != d)):
            _, mean = average(group)
            for volume, p in group:
                change = mean.copy()
                change[tuple(slice(n) for n in p.shape)] -= p
                result += volume * np.sum(change**2)
        return result

    first = dict.fromkeys(range(ndim), 0.0)
    total = first.copy()
    if ndim == 1:
        # Every nonconstant univariate function has a single main effect.
        first[0] = total[0] = float(energy > 0)
    elif energy > 0:
        for d in range(ndim):
            # Rounding can break first <= total <= 1 by one unit in the last place.
            total[d] = min(1.0, float(total_energy(d) / energy))
            first[d] = min(total[d], float(first_energy(d) / energy))
    return {"first_order": first, "total_order": total, "variance": energy / mass}


def _compute_sobol_from_tt_cores(cores: list, domain, laws) -> dict:
    """Compute first-order + total-order Sobol indices from TT coefficient cores.

    Gives the same result as the dense grid without forming it.

    Parameters
    ----------
    cores : list of np.ndarray
        TT cores in Chebyshev coefficient space. Each core has shape
        (r_{k-1}, n_k, r_k) with cores[0] starting from r_0=1 and
        cores[-1] ending at r_d=1.
    domain, laws : list
        Bounds and law of the input of each core.

    Returns
    -------
    dict
        ``{"first_order": {d: index}, "total_order": {d: index}, "variance": float}``
        where keys are storage-frame dim indices (0..len(cores)-1).
    """
    d = len(cores)
    cores = [
        np.einsum("mn,inj->imj", _orthonormal_transform(law, lo, hi, core.shape[1])[1], core)
        for core, (lo, hi), law in zip(cores, domain, laws, strict=True)
    ]
    # Orthonormal cores on the right keep the energy in the remaining core. Summing
    # squares there never cancels a large constant, unlike products of Gram matrices.
    for k in range(d - 1, 0, -1):
        cores[k - 1], cores[k] = _orth_right_core(cores[k - 1], cores[k])

    # Chains of degree-zero slices to the right of each axis.
    right = [np.array([1.0])]
    for core in reversed(cores):
        right.insert(0, core[:, 0, :] @ right[0])

    first_order_energy = {}
    total_order_energy = {}
    variance = 0.0
    left = np.array([1.0])
    center = cores[0]
    for j, core in enumerate(cores):
        # Partition nonconstant coefficients by their first positive degree.
        projected = np.einsum("i,ipa->pa", left, core[:, 1:, :])
        variance += float(np.sum(projected**2))
        first_order_energy[j] = float(np.sum((projected @ right[j + 1]) ** 2))
        total_order_energy[j] = float(np.sum(center[:, 1:, :] ** 2))
        left = left @ core[:, 0, :]
        if j + 1 < d:
            _, center = _orth_left_core(center, cores[j + 1])

    if variance <= _NOISE_FLOOR * float(left[0]) ** 2:
        return {
            "first_order": dict.fromkeys(range(d), 0.0),
            "total_order": dict.fromkeys(range(d), 0.0),
            "variance": 0.0,
        }

    return {
        "first_order": {j: first_order_energy[j] / variance for j in range(d)},
        "total_order": {j: total_order_energy[j] / variance for j in range(d)},
        "variance": float(variance),
    }
