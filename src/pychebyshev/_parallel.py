"""Parallel function evaluation at build time via ProcessPoolExecutor."""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def _finite(value, point):
    """Return what the function gave at ``point``: a float, or a flat array of floats.

    NaN and infinity are errors.
    """
    if not isinstance(value, float) and np.ndim(value) > 0:  # np.ndim is slow on a float.
        value = np.array(value, dtype=np.float64)  # A copy, as the function may reuse its array.
        if value.ndim > 1:
            raise ValueError(
                f"the function must return a number or a flat array, got shape {value.shape}"
            )
        for bad in value[~np.isfinite(value)]:
            _finite(bad, point)
        return value
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(
            f"the function returned a non-finite value ({value}) at {[float(x) for x in point]}"
        )
    return value


def _normalize_n_workers(n_workers, vectorized):
    """Validate and normalize n_workers ctor arg.

    Returns
    -------
    int | None
        None for sequential; positive int for parallel pool size.

    Raises
    ------
    ValueError
        If n_workers is 0, < -1, or not an int, or if the function is vectorized.
    """
    if n_workers is None:
        return None
    if vectorized:
        raise ValueError(
            "n_workers sends one point at a time, so it cannot be used with vectorized=True. "
            "Split the points inside your function instead."
        )
    if not isinstance(n_workers, int) or isinstance(n_workers, bool):
        raise ValueError(f"n_workers must be int or None, got {type(n_workers).__name__}")
    if n_workers == 0:
        raise ValueError("n_workers must be >= 1, -1 for cpu_count, or None for sequential")
    if n_workers == -1:
        return os.cpu_count() or 1
    if n_workers < -1:
        raise ValueError(f"n_workers={n_workers} not allowed (use -1, 1, or positive int)")
    return n_workers


def _evaluate_points(function, points, vectorized=False, n_workers=None, several_outputs=False):
    """Evaluate ``function`` at every row of ``points``, a list or an (m, d) array.

    All builds call the function here. A vectorized function gets every row in one call.
    Otherwise it gets one list of floats per call, in ``n_workers`` processes if there
    are several. Returns m finite values. Only dense builds allow ``several_outputs``,
    which then have shape (m, outputs).
    """
    points = np.asarray(points, dtype=np.float64)
    if vectorized:
        # Copies, because the function may change its input or reuse its output array.
        values = np.array(function(points.copy()), dtype=np.float64)
        if values.ndim not in (1, 2) or len(values) != len(points):
            raise ValueError(
                f"a vectorized function must return one result per row, {len(points)} "
                f"for points of shape {points.shape}, got shape {values.shape}"
            )
        bad = np.argwhere(~np.isfinite(values))
        if bad.size:
            _finite(values[tuple(bad[0])], points[bad[0, 0]])
    elif n_workers is None or n_workers == 1:
        rows = (p.tolist() for p in points)
        values = np.array([_finite(function(p), p) for p in rows])
    else:
        points = points.tolist()
        # Slow points are often neighbours. Small chunks spread them over the workers.
        chunksize = max(1, len(points) // (32 * n_workers))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = pool.map(function, points, chunksize=chunksize)
            values = np.array([_finite(y, p) for y, p in zip(results, points, strict=True)])
    if values.ndim > 1 and not several_outputs:
        raise ValueError(
            f"the function must return one number per point here, got an array of "
            f"length {values.shape[1]}. Only ChebyshevApproximation takes several outputs"
        )
    return values
