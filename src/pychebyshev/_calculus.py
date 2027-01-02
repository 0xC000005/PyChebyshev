"""Shared helpers for Chebyshev calculus operations (integration, roots, optimization).

References
----------
- Waldvogel (2006), "Fast Construction of the Fejér and Clenshaw–Curtis
  Quadrature Rules", BIT Numerical Mathematics 46(1):195–202.
- Trefethen (2013), "Approximation Theory and Approximation Practice",
  SIAM, Chapters 18–21.
- Good (1961), "The colleague matrix, a Chebyshev analogue of the companion
  matrix", Quarterly J. Math. 12(1):61–68.
"""

from __future__ import annotations

import numpy as np


def _compute_fejer1_weights(n: int) -> np.ndarray:
    """Compute Fejér-1 quadrature weights for *n* Type I Chebyshev nodes.

    Returns weights in **ascending** node order (PyChebyshev convention)
    such that ``sum(w * f(nodes)) ≈ ∫_{-1}^{1} f(x) dx``.

    Uses the O(n log n) algorithm of Waldvogel (2006) via DCT-III.

    Parameters
    ----------
    n : int
        Number of Chebyshev Type I nodes.

    Returns
    -------
    ndarray of shape (n,)
        Quadrature weights on [-1, 1], ascending node order.
    """
    from scipy.fft import dct

    # Integration moments: I_k = ∫_{-1}^{1} T_k(x) dx
    #   I_k = 2/(1-k²) for k even, 0 for k odd
    moments = np.zeros(n)
    for k in range(0, n, 2):
        moments[k] = 2.0 / (1.0 - k * k)

    # DCT-III computes: y[j] = x[0] + 2*Σ_{k≥1} x[k]*cos(πk(2j+1)/(2n))
    # Dividing by n gives the Fejér-1 weights in descending node order.
    weights_desc = dct(moments, type=3) / n

    # Reverse to ascending order (PyChebyshev convention)
    return weights_desc[::-1].copy()


def _quadrature_weights(nodes, domain, bounds=None):
    """Weights that integrate the interpolant on ``nodes`` over ``bounds``, or over ``domain``.

    For a part of the domain, interpolate to the nodes of that part. Its width then comes
    from the bounds themselves, so a narrow part of a wide domain keeps its digits.
    """
    from pychebyshev._extrude_slice import _make_nodes_for_dim
    from pychebyshev.barycentric import _interpolation_rows, _root_weights

    n = len(nodes)
    lo, hi = bounds or domain
    weights = _compute_fejer1_weights(n) * ((hi - lo) / 2.0)
    if bounds:
        weights = weights @ _interpolation_rows(
            _make_nodes_for_dim(lo, hi, n), nodes, _root_weights(nodes)
        )
    return weights


def _integration_dims(dims, count):
    """Return dims as a list. Each dimension may appear once, and not all of them."""
    if dims is None:
        return list(range(count))
    dims = [dims] if isinstance(dims, int) else list(dims)
    for i, dim in enumerate(dims):
        if dim in dims[:i]:
            raise ValueError(f"dim {dim} is given more than once")
    if set(dims) >= set(range(count)):
        raise ValueError(
            "dims holds every dimension. For the number, call integrate() or "
            "integrate(bounds=...) without dims."
        )
    return dims


def _normalize_bounds(dims, bounds, domain):
    """Normalize and validate the *bounds* parameter for ``integrate()``.

    Parameters
    ----------
    dims : list of int
        Dimensions in the same order as the supplied bounds.
    bounds : None, tuple, or list
        User-provided bounds specification.
    domain : list
        Per-dimension ``[lo, hi]`` bounds.

    Returns
    -------
    list of (lo, hi) or None
        One entry per dim in *dims*.  ``None`` means full domain.

    Raises
    ------
    ValueError
        If bounds are outside domain, ``lo > hi``, or length mismatch.
    """
    if bounds is None:
        return [None] * len(dims)

    # Single tuple for a single dim
    if isinstance(bounds, tuple) and len(bounds) == 2 and not isinstance(bounds[0], (list, tuple)):
        bounds = [bounds]

    if len(bounds) != len(dims):
        raise ValueError(
            f"bounds length {len(bounds)} != dims length {len(dims)}"
        )

    result = []
    for d, bd in zip(dims, bounds, strict=True):
        if bd is None:
            result.append(None)
            continue
        lo, hi = map(float, bd)
        if not lo <= hi:
            raise ValueError(f"bounds ({lo}, {hi}) must satisfy lo <= hi for dim {d}")
        dom_lo, dom_hi = domain[d]
        if lo < dom_lo - 1e-14 or hi > dom_hi + 1e-14 or lo > dom_hi or hi < dom_lo:
            raise ValueError(
                f"bounds ({lo}, {hi}) outside domain [{dom_lo}, {dom_hi}] "
                f"for dim {d}"
            )
        lo = max(lo, dom_lo)
        hi = min(hi, dom_hi)
        result.append((lo, hi))
    return result


def _roots_1d(values: np.ndarray, domain: tuple) -> np.ndarray:
    """Find all real roots of a 1-D Chebyshev interpolant within its domain.

    Parameters
    ----------
    values : ndarray of shape (n,)
        Function values at ascending Chebyshev Type I nodes.
    domain : (float, float)
        Physical domain ``[a, b]``.

    Returns
    -------
    ndarray
        Sorted real roots in ``[a, b]``.
    """
    from numpy.polynomial.chebyshev import chebroots, chebval

    from pychebyshev.barycentric import ChebyshevApproximation

    coeffs = ChebyshevApproximation._chebyshev_coefficients_1d(values)
    raw_roots = chebroots(coeffs)

    # Keep only real roots inside [-1, 1]. One just outside counts only if the
    # polynomial is zero at the endpoint, up to rounding.
    tol = 1e-10
    noise = 1e-13 * np.abs(coeffs).sum()
    real_roots = []
    for r in raw_roots:
        if abs(r.imag) < tol and abs(r.real) <= 1.0 + tol:
            t = np.clip(r.real, -1.0, 1.0)
            if t == r.real or abs(chebval(t, coeffs)) <= noise:
                real_roots.append(t)

    if len(real_roots) == 0:
        return np.array([], dtype=float)

    # Map from [-1, 1] to [a, b]
    a, b = domain
    physical = np.clip(0.5 * (a + b) + 0.5 * (b - a) * np.array(real_roots), a, b)

    # Sort and deduplicate (tolerance for near-identical roots)
    physical = np.sort(physical)
    if len(physical) > 1:
        mask = np.concatenate([[True], np.diff(physical) > 1e-10 * (b - a)])
        physical = physical[mask]

    return physical


def _optimize_1d(values: np.ndarray, nodes: np.ndarray,
                 bary_weights: np.ndarray, diff_matrix: np.ndarray,
                 domain: tuple, mode: str = "min") -> tuple:
    """Find the minimum or maximum of a 1-D Chebyshev interpolant.

    Parameters
    ----------
    values : ndarray of shape (n,)
        Function values at ascending Chebyshev Type I nodes.
    nodes : ndarray of shape (n,)
        Chebyshev nodes in the physical domain.
    bary_weights : ndarray of shape (n,)
        Barycentric weights.
    diff_matrix : ndarray of shape (n, n)
        Spectral differentiation matrix.
    domain : (float, float)
        Physical domain ``[a, b]``.
    mode : {'min', 'max'}
        Whether to find the minimum or maximum.

    Returns
    -------
    (value, location) : (float, float)
    """
    # Derivative values at nodes
    deriv_values = diff_matrix @ values

    # Critical points: roots of the derivative
    critical = _roots_1d(deriv_values, domain)

    # Candidates: critical points + domain endpoints
    a, b = domain
    candidates = np.concatenate([[a], critical, [b]])

    from pychebyshev.barycentric import barycentric_interpolate

    vals = [
        barycentric_interpolate(x, nodes, values, bary_weights) for x in candidates
    ]

    idx = np.argmin(vals) if mode == "min" else np.argmax(vals)
    return float(vals[idx]), float(candidates[idx])


def _validate_calculus_args(ndim, dim, fixed, domain):
    """Validate arguments for roots/minimize/maximize.

    Parameters
    ----------
    ndim : int
        Number of dimensions of the interpolant.
    dim : int or None
        Target dimension.
    fixed : dict or None
        ``{dim_index: value}`` for all other dimensions.
    domain : list
        Per-dimension ``[lo, hi]`` bounds.

    Returns
    -------
    (dim, slice_params) : (int, list of (int, float))
        Validated target dim and list of slice parameters.

    Raises
    ------
    ValueError
        If *dim* is out of range, *fixed* is incomplete, or values are
        out of domain.
    """
    if ndim == 1:
        dim = 0 if dim is None else dim
        if dim != 0:
            raise ValueError(f"dim must be 0 for 1-D interpolant, got {dim}")
        if fixed and len(fixed) > 0:
            raise ValueError("fixed must be empty for 1-D interpolant")
        return dim, []

    if dim is None:
        raise ValueError("dim is required for multi-D interpolant")
    if dim < 0 or dim >= ndim:
        raise ValueError(f"dim {dim} out of range [0, {ndim - 1}]")

    if fixed is None:
        fixed = {}
    expected = set(range(ndim)) - {dim}
    provided = set(fixed.keys())
    if provided != expected:
        missing = expected - provided
        raise ValueError(f"fixed must specify all dims except {dim}; missing {missing}")

    slice_params = []
    for d, v in fixed.items():
        v = float(v)
        lo, hi = domain[d]
        if not lo <= v <= hi:
            raise ValueError(
                f"Fixed value {v} for dim {d} outside domain [{lo}, {hi}]"
            )
        slice_params.append((d, v))

    return dim, slice_params


def _slider_partition_intersect(
    group_dims: list[int], integrate_dims: list[int]
) -> tuple[str, list[int]]:
    """Classify a slide group against an integration set.

    Parameters
    ----------
    group_dims : list[int]
        Dimensions covered by the slide group.
    integrate_dims : list[int]
        Dimensions being integrated over.

    Returns
    -------
    kind : str
        One of: "full" (entire group integrated), "partial" (some dims
        integrated), "none" (no group dims integrated).
    kept : list[int]
        Dimensions of the group NOT being integrated. Empty for "full".
    """
    group_set = set(group_dims)
    integrate_set = set(integrate_dims)
    overlap = group_set & integrate_set
    if not overlap:
        return "none", list(group_dims)
    if overlap == group_set:
        return "full", []
    return "partial", [d for d in group_dims if d not in integrate_set]


def _integrate_tt_along_dim(core: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Contract a single TT core along its node axis with quadrature weights.

    Parameters
    ----------
    core : np.ndarray
        Shape ``(r_left, n, r_right)``.
    weights : np.ndarray
        Shape ``(n,)`` — quadrature weights scaled to the dim's domain.

    Returns
    -------
    np.ndarray
        Shape ``(r_left, r_right)`` — the contracted matrix
        ``M = sum_j core[:, j, :] * weights[j]``.
    """
    return np.einsum("rjs,j->rs", core, weights)
