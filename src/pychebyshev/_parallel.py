"""Parallel function evaluation at build time via ProcessPoolExecutor."""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def _finite(value, point):
    """Return what the function gave at ``point`` as a float. NaN and infinity are errors."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(
            f"the function returned a non-finite value ({value}) at {[float(x) for x in point]}"
        )
    return value


def _finite_outputs(value, point):
    """As ``_finite``, but the function may also return a flat array of numbers."""
    if np.ndim(value) == 0:
        return _finite(value, point)
    value = np.array(value, dtype=float)  # A copy, as the function may reuse its array.
    if value.ndim > 1:
        raise ValueError(
            f"the function must return a number or a flat array, got shape {value.shape}"
        )
    bad = value[~np.isfinite(value)]
    if bad.size:
        _finite(bad[0], point)
    return value


def _normalize_n_workers(n_workers):
    """Validate and normalize n_workers ctor arg.

    Returns
    -------
    int | None
        None for sequential; positive int for parallel pool size.

    Raises
    ------
    ValueError
        If n_workers is 0, < -1, or not an int.
    """
    if n_workers is None:
        return None
    if not isinstance(n_workers, int) or isinstance(n_workers, bool):
        raise ValueError(f"n_workers must be int or None, got {type(n_workers).__name__}")
    if n_workers == 0:
        raise ValueError("n_workers must be >= 1, -1 for cpu_count, or None for sequential")
    if n_workers == -1:
        return os.cpu_count() or 1
    if n_workers < -1:
        raise ValueError(f"n_workers={n_workers} not allowed (use -1, 1, or positive int)")
    return n_workers


def _evaluate_in_parallel(function, points, n_workers):
    """Evaluate ``function(point)`` at every point.

    Parameters
    ----------
    function : callable
        Takes a point and returns a number or a flat array. Picklable if there are
        several workers.
    points : iterable of points
        Iterable of point lists or arrays.
    n_workers : int | None
        Effective worker count (already normalized via _normalize_n_workers).

    Returns
    -------
    np.ndarray
        Float64 array of shape (N,), or (N, m) if the function returns m numbers.
    """
    if n_workers is None or n_workers == 1:
        return np.array([_finite_outputs(function(p), p) for p in map(list, points)])
    points_list = [list(p) for p in points]
    # Slow points are often neighbours. Small chunks spread them over the workers.
    chunksize = max(1, len(points_list) // (32 * n_workers))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = pool.map(function, points_list, chunksize=chunksize)
        values = [_finite_outputs(y, p) for y, p in zip(results, points_list, strict=True)]
    return np.array(values)
