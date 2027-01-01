"""Sobol index computation from Chebyshev spectral coefficients.

References
----------
- Sobol (2001) — "Global sensitivity indices for nonlinear mathematical models"
- Chebyshev expansion variance: ⟨T_n, T_n⟩ = 1/2 (n ≥ 1) or 1 (n = 0) under
  weight ω(x) = 1/(π sqrt(1-x²)) on [-1, 1]. Multi-D: product of 1-D weights.
"""
from __future__ import annotations

import math

import numpy as np

# Variance this far below the squared mean is rounding noise from a constant.
# ChebyshevSharp uses the same floor.
_NOISE_FLOOR = 1e-28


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


def _chebyshev_norm_squared(degree: int) -> float:
    """⟨T_n, T_n⟩ for Chebyshev T_n under weight ω(x) = 1/(π sqrt(1-x²))."""
    return 1.0 if degree == 0 else 0.5


def _multi_index_norm_squared(alpha) -> float:
    """Multi-D inner product = product of per-dim norms squared."""
    result = 1.0
    for d in alpha:
        result *= _chebyshev_norm_squared(int(d))
    return result


def _compute_sobol_from_coeffs(
    coeffs: np.ndarray, num_dimensions: int
) -> dict:
    """Compute first-order and total-order Sobol indices from a tensor of
    Chebyshev coefficients.

    Parameters
    ----------
    coeffs : np.ndarray
        Shape (n_0, ..., n_{d-1}). coeffs[α] = c_α for multi-index α.
    num_dimensions : int

    Returns
    -------
    dict
        {"first_order": {dim: index}, "total_order": {dim: index}, "variance": float}
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    if not np.isfinite(coeffs).all():
        raise ValueError(
            "coefficients contain NaN or Inf; sobol_indices() requires finite "
            "spectral coefficients"
        )
    if num_dimensions == 1:
        coeffs = coeffs.reshape(-1)
        first_order = {0: 0.0}
        total_order = {0: 0.0}
        variance = 0.0
        for i in range(1, len(coeffs)):
            energy = coeffs[i] * coeffs[i] * _chebyshev_norm_squared(i)
            variance += energy
        if variance <= _NOISE_FLOOR * coeffs[0] ** 2:
            variance = 0.0
        else:
            first_order[0] = 1.0
            total_order[0] = 1.0
        return {
            "first_order": first_order,
            "total_order": total_order,
            "variance": float(variance),
        }

    first_order_energy = {d: 0.0 for d in range(num_dimensions)}
    total_order_energy = {d: 0.0 for d in range(num_dimensions)}
    variance = 0.0

    for idx in np.ndindex(*coeffs.shape):
        if all(i == 0 for i in idx):
            continue
        c = coeffs[idx]
        if c == 0:
            continue
        energy = float(c * c * _multi_index_norm_squared(idx))
        variance += energy
        nonzero_dims = [d for d, deg in enumerate(idx) if deg > 0]
        if len(nonzero_dims) == 1:
            first_order_energy[nonzero_dims[0]] += energy
        for d in nonzero_dims:
            total_order_energy[d] += energy

    if variance <= _NOISE_FLOOR * coeffs.flat[0] ** 2:
        return {
            "first_order": {d: 0.0 for d in range(num_dimensions)},
            "total_order": {d: 0.0 for d in range(num_dimensions)},
            "variance": 0.0,
        }

    return {
        "first_order": {
            d: first_order_energy[d] / variance for d in range(num_dimensions)
        },
        "total_order": {
            d: total_order_energy[d] / variance for d in range(num_dimensions)
        },
        "variance": variance,
    }


def _piecewise_sobol(pieces, shape):
    """Conditional energies for independent, length-weighted local Chebyshev laws."""
    ndim = len(shape)
    # Remove a common offset before the DCT. Subtracting a separate offset
    # per piece would also remove genuine jumps in the conditional means.
    offset = float(pieces[0].tensor_values.flat[0])
    widths = [last[1] - first[0] for first, last in zip(
        pieces[0].domain, pieces[-1].domain, strict=True
    )]
    blocks = []
    for index, piece in zip(np.ndindex(shape), pieces, strict=True):
        volume = math.prod((hi - lo) / widths[i] for i, (lo, hi) in enumerate(piece.domain))
        c = _compute_chebyshev_coefficients(piece.tensor_values - offset, ndim)
        if not np.isfinite(c).all():
            raise ValueError("sobol_indices() requires finite spectral coefficients")
        # In the normalized local measure every nonconstant mode has norm² 1/2.
        for axis in range(ndim):
            np.moveaxis(c, axis, 0)[1:] /= math.sqrt(2)
        blocks.append((index, volume, c))

    mass = math.fsum(v for _, v, _ in blocks)
    mean = math.fsum(v * c.flat[0] for _, v, c in blocks) / mass
    for _, _, c in blocks:
        c.flat[0] -= mean
    # Centering only the constant mode retains both within- and between-piece energy.
    energy = math.fsum(v * np.sum(c * c) for _, v, c in blocks)

    def conditional_energy(keep):
        # Integrating out an axis selects its constant mode. Average across
        # the omitted intervals *before* squaring the projected coefficients.
        groups = {}
        selection = tuple(slice(None) if d in keep else 0 for d in range(ndim))
        for index, volume, c in blocks:
            key = tuple(index[d] for d in keep)
            groups.setdefault(key, []).append((volume, c[selection]))

        result = 0.0
        for group in groups.values():
            # Adaptive pieces can have different degrees on a shared interval.
            size = tuple(max(p.shape[i] for _, p in group) for i in range(len(keep)))
            projected = np.zeros(size)
            for volume, p in group:
                projected[tuple(slice(n) for n in p.shape)] += volume * p
            result += np.sum(projected**2) / math.fsum(v for v, _ in group)
        return float(result)

    first = dict.fromkeys(range(ndim), 0.0)
    total = first.copy()
    if ndim == 1:
        # Every nonconstant univariate function has a single main effect.
        first[0] = total[0] = float(energy > 0)
    elif energy > 0:
        for d in range(ndim):
            first[d] = conditional_energy((d,)) / energy
            others = tuple(i for i in range(ndim) if i != d)
            total[d] = max(0.0, 1 - conditional_energy(others) / energy)
    return {"first_order": first, "total_order": total, "variance": energy / mass}


def _compute_sobol_from_tt_cores(cores: list) -> dict:
    """Compute first-order + total-order Sobol indices from TT coefficient cores.

    Mathematically equivalent to ``_compute_sobol_from_coeffs`` applied to the
    dense coefficient tensor, but contracts through TT cores in coefficient
    space without materializing the dense grid.

    Parameters
    ----------
    cores : list of np.ndarray
        TT cores in Chebyshev coefficient space. Each core has shape
        (r_{k-1}, n_k, r_k) with cores[0] starting from r_0=1 and
        cores[-1] ending at r_d=1.

    Returns
    -------
    dict
        Same shape as ``_compute_sobol_from_coeffs``:
        ``{"first_order": {d: index}, "total_order": {d: index}, "variance": float}``
        where keys are storage-frame dim indices (0..len(cores)-1).
    """
    d = len(cores)
    n_per_dim = [c.shape[1] for c in cores]
    w_full = []
    for n_k in n_per_dim:
        w = np.full(n_k, 0.5)
        w[0] = 1.0
        w_full.append(w)

    # L and R contract unrestricted prefixes and suffixes, respectively.
    # Build L[0..d]
    L = [None] * (d + 1)
    L[0] = np.array([[1.0]])
    for k in range(d):
        A_k = cores[k]
        Aw_k = A_k * w_full[k][None, :, None]
        L[k + 1] = np.einsum("ij,ipa,jpb->ab", L[k], Aw_k, A_k)

    # Cache the all-zero suffix alongside the unrestricted contraction.
    right = [None] * (d + 1)
    right[d] = np.array([1.0])
    R = [None] * (d + 1)
    R[d] = np.array([[1.0]])
    for k in range(d - 1, -1, -1):
        A_k = cores[k]
        Aw_k = A_k * w_full[k][None, :, None]
        right[k] = A_k[:, 0, :] @ right[k + 1]
        R[k] = np.einsum("ab,ipa,jpb->ij", R[k + 1], Aw_k, A_k)

    first_order_energy = {}
    total_order_energy = {}

    variance = 0.0
    left = np.array([1.0])
    for j, core in enumerate(cores):
        # Partition nonconstant coefficients by their first positive degree.
        # This avoids subtracting a potentially huge squared mean.
        active = core[:, 1:, :]
        projected = np.einsum("i,ipa->pa", left, active)
        variance += 0.5 * float(np.einsum("pa,pb,ab->", projected, projected, R[j + 1]))

        first_order_energy[j] = 0.5 * float(np.sum((projected @ right[j + 1]) ** 2))
        total_order_energy[j] = 0.5 * float(
            np.einsum("ij,ipa,jpb,ab->", L[j], active, active, R[j + 1])
        )
        left = left @ core[:, 0, :]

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
