"""Multi-dimensional Chebyshev approximation via barycentric interpolation.

This module implements the core algorithm: dimensional decomposition of an
N-dimensional tensor using the barycentric interpolation formula. Barycentric
weights depend only on node positions, enabling full pre-computation across
all dimensions.

References
----------
- Berrut & Trefethen (2004), "Barycentric Lagrange Interpolation",
  SIAM Review 46(3):501-517
- Gaß et al. (2018), "Chebyshev Interpolation for Parametric Option Pricing",
  Finance and Stochastics 22(3):701-731
"""

from __future__ import annotations

import math
import os
import pickle
import time
import warnings
from collections.abc import Callable, Sequence
from functools import reduce

import numpy as np
from numpy.polynomial.chebyshev import chebpts1, chebval, chebvander
from numpy.typing import ArrayLike
from scipy.fft import dct
from scipy.linalg import khatri_rao

from pychebyshev._parallel import _evaluate_points, _normalize_n_workers
from pychebyshev._types import (
    AutoNodesLike,
    Domain,
    DomainLike,
    KnotsLike,
    NodesLike,
    Ns,
    PointLike,
    SpecialPoints,
)


def compute_barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    """Compute barycentric weights for given nodes.

    Parameters
    ----------
    nodes : ndarray
        Interpolation nodes of shape (n,).

    Returns
    -------
    ndarray
        Barycentric weights w_i = 1 / prod_{j!=i} (x_i - x_j).
    """
    n = len(nodes)
    weights = np.ones(n)
    for i in range(n):
        for j in range(n):
            if j != i:
                weights[i] /= (nodes[i] - nodes[j])
    return weights


def _root_weights(nodes: np.ndarray) -> np.ndarray:
    """Barycentric weights for the stored (rounded) first-kind grid."""
    if len(nodes) == 1:
        return np.ones(1)
    if np.any(np.diff(nodes) == 0):
        raise ValueError("Grid nodes coincide at double precision.")
    # The ideal sine weights lose accuracy when a large offset rounds the
    # roots. Scale the span to four and accumulate products in log space.
    span = nodes[-1] - nodes[0]
    logs = np.empty(len(nodes))
    for i, x in enumerate(nodes):
        distances = 4 * (np.abs(x - nodes) / span)
        distances[i] = 1
        logs[i] = -np.log(distances).sum()
    weights = np.exp(logs - logs.max())
    weights[1::2] *= -1
    return weights


def compute_differentiation_matrix(nodes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute spectral differentiation matrix for barycentric interpolation.

    Based on Berrut & Trefethen (2004), Section 9.3.

    Parameters
    ----------
    nodes : ndarray
        Interpolation nodes of shape (n,).
    weights : ndarray
        Barycentric weights of shape (n,).

    Returns
    -------
    ndarray
        Differentiation matrix D of shape (n, n) such that D @ f gives
        derivative values at nodes.
    """
    c = nodes[:, np.newaxis] - nodes
    np.fill_diagonal(c, 1.0)
    c = weights / (c * weights[:, np.newaxis])
    np.fill_diagonal(c, 0.0)
    d = -c.sum(axis=1)
    np.fill_diagonal(c, d)
    return c


def _normalized_weights(diff, weights, distance):
    """Use the nearest gap as a common factor before dividing by node gaps."""
    terms = weights * (distance / diff)
    return terms / np.add.reduce(terms)


def barycentric_interpolate(x: float, nodes: np.ndarray, values: np.ndarray,
                            weights: np.ndarray, skip_check: bool = False) -> float:
    """Evaluate barycentric interpolation at a single point.

    Parameters
    ----------
    x : float
        Evaluation point.
    nodes : ndarray
        Interpolation nodes.
    values : ndarray
        Function values at nodes.
    weights : ndarray
        Barycentric weights.
    skip_check : bool, optional
        If True, skip node coincidence check (faster but may divide by zero).

    Returns
    -------
    float
        Interpolated value p(x).
    """
    diff = x - nodes
    nearest = np.abs(diff).argmin()
    distance = abs(diff[nearest])
    if not skip_check and distance == 0:
        return float(values[nearest])
    return float(np.dot(_normalized_weights(diff, weights, distance), values))


def _interpolation_basis(x, nodes, weights=None):
    """Return an exact node index or a normalized vector for contraction."""
    diff = x - nodes
    nearest = np.abs(diff).argmin()
    distance = abs(diff[nearest])
    if distance == 0:
        return int(nearest), None
    if weights is None:
        weights = _root_weights(nodes)
    return None, _normalized_weights(diff, weights, distance)


def _interpolation_rows(xs, nodes, weights):
    """Return one row of weights per point. A point on a node selects that node exactly."""
    diff = np.asarray(xs)[:, np.newaxis] - nodes
    rows = (diff == 0).astype(float)
    off = ~rows.any(axis=1)
    diff = diff[off].T
    rows[off] = _normalized_weights(diff, weights[:, np.newaxis], np.abs(diff).min(axis=0)).T
    return rows


def _resample(values, axis, xs, nodes, weights):
    """Evaluate the interpolant at ``xs`` along one axis and leave the others on their nodes."""
    return _contract(_interpolation_rows(xs, nodes, weights), values, axis)


def _contract(rows, values, axis):
    """Multiply by a matrix along one axis."""
    return np.moveaxis(np.tensordot(rows, values, (1, axis)), 0, axis)


def _grid_points(axes):
    """Every point of the grid, one per row. The last axis changes fastest."""
    return np.column_stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")])


def _probe(index, domain):
    """Irregular point *index* inside the domain, from the square roots of the primes.

    No sum of multiples of these roots is zero, so a function that vanishes when the
    inputs add up in some simple way does not vanish here.
    """
    d = len(domain)
    primes = [p for p in range(2, 20 * d) if all(p % k for k in range(2, p))][index * d:]
    lo, hi = np.array(domain).T
    t = np.sqrt(primes[:d]) % 1
    # On a very narrow domain the result can round to an endpoint.
    return np.clip((1 - t) * lo + t * hi, np.nextafter(lo, hi), np.nextafter(hi, lo)).tolist()


def _validate_refinement(threshold, max_n):
    if threshold is not None and (not np.isfinite(threshold) or threshold <= 0):
        raise ValueError("error_threshold must be finite and positive")
    if not isinstance(max_n, (int, np.integer)) or max_n < 3:
        raise ValueError(f"max_n must be at least 3 and an integer, got {max_n}")


def _tail_start(n):
    """First of the last two coefficients, leaving out the constant term."""
    return max(n - 2, min(1, n - 1))


def _axis_operators(nodes):
    """Barycentric weights and differentiation matrix for every axis."""
    weights = [_root_weights(axis) for axis in nodes]
    return weights, [
        compute_differentiation_matrix(axis, w)
        for axis, w in zip(nodes, weights, strict=True)
    ]


def _validate_domain(domain):
    for d, (lo, hi) in enumerate(domain):
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(
                f"domain[{d}] must have finite bounds with lo < hi; got [{lo}, {hi}]"
            )


def _plain_counts(n):
    """Copy a node count, or a list of them, with NumPy integers as int."""
    if isinstance(n, (list, tuple, np.ndarray)):
        return [_plain_counts(k) for k in n]
    return int(n) if isinstance(n, np.integer) else n


def _own_grid(domain, n_nodes):
    """Copy the domain and node counts, after checking there is one entry per dimension.

    The bounds become Python floats, so that NumPy types cannot overflow or round later.
    """
    bounds = domain.bounds if isinstance(domain, Domain) else domain
    domain = [[float(x) for x in b] for b in bounds]
    if isinstance(n_nodes, Ns):
        n_nodes = n_nodes.counts
    if n_nodes is not None:
        n_nodes = [_plain_counts(n) for n in n_nodes]
        _validate_length("n_nodes", n_nodes, len(domain))
    _validate_domain(domain)
    return domain, n_nodes


def _own_values(values, domain, max_output_axes=0):
    """Copy the values on a grid and its domain. Return them with the node counts."""
    values = np.array(values, dtype=float, order="C")
    domain, _ = _own_grid(domain, None)
    if not 0 <= values.ndim - len(domain) <= max_output_axes:
        raise ValueError(f"values has shape {values.shape}, expected {len(domain)} axes")
    _validate_counts(values.shape)
    if not np.isfinite(values).all():
        raise ValueError("values contains NaN or Inf")
    return values, domain, list(values.shape[: len(domain)])


def _validate_length(name, values, num_dimensions):
    if len(values) != num_dimensions:
        raise ValueError(f"{name} has {len(values)} entries but num_dimensions={num_dimensions}")


def _check_orders(orders, model):
    """Return the derivative orders as a list of int, or raise ValueError."""
    orders, max_order = list(orders), model.max_derivative_order
    _validate_length("derivative_order", orders, model.num_dimensions)
    for d, order in enumerate(orders):
        if not isinstance(order, (int, np.integer)):
            raise ValueError(f"derivative_order[{d}] must be int, got {type(order).__name__}")
        if not 0 <= order <= max_order:
            raise ValueError(f"derivative_order[{d}]={order} out of range [0, {max_order}]")
        orders[d] = int(order)
    return orders


def _check_point(point, domain):
    """Return the point as a list of float. Raise ValueError unless it is in the domain."""
    point = [float(x) for x in point]
    _validate_length("point", point, len(domain))
    for d, (x, (lo, hi)) in enumerate(zip(point, domain, strict=True)):
        if not lo <= x <= hi:
            raise ValueError(f"point[{d}]={x} is outside domain [{lo}, {hi}]")
    return point


def _validate_points(points, domain):
    """Return the rows as a float array. Raise ValueError unless all are in the domain."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 1 and len(domain) == 1:
        points = points[:, np.newaxis]
    if points.ndim != 2 or points.shape[1] != len(domain):
        raise ValueError(f"points must have shape (N, {len(domain)}), got {points.shape}")
    lo, hi = np.array(domain, dtype=float).T
    inside = (lo <= points) & (points <= hi)
    if not inside.all():
        i, d = np.argwhere(~inside)[0]
        raise ValueError(f"points[{i}, {d}]={points[i, d]} is outside domain [{lo[d]}, {hi[d]}]")
    return points


def _validate_counts(counts):
    if any(n is not None and (not isinstance(n, (int, np.integer)) or n <= 0) for n in counts):
        raise ValueError("Expected positive int n_nodes entries for fixed axes")


class _Interpolant:
    """What all four model classes share.

    A class supplies ``_evaluate(point, orders)``, one result per order, and
    ``_evaluate_batch(points, orders)``, one column per order. Both get arguments
    that were checked here.
    """

    built: bool = False
    """Whether the model is ready to evaluate."""

    descriptor: str = ""
    """A free text label. Pickles keep it, and ``print()`` shows it."""

    vectorized: bool = False
    """Whether ``function`` takes an array of points instead of one point."""

    _output_shape: tuple[int, ...] = ()  # A dense model of m outputs has (m,).

    _derivative_orders: tuple[tuple[int, ...], ...] = ()  # The index is the derivative id.

    @property
    def num_dimensions(self) -> int:
        """Number of inputs."""
        return len(self.domain)

    def _heading(self, details: str) -> str:
        text = f"{type(self).__name__} ({details})"
        return f"{text}\n  Descriptor:  {self.descriptor}" if self.descriptor else text

    def _check_built(self) -> None:
        if not self.built:
            raise RuntimeError("Call build() first")

    def _check_function(self) -> None:
        if self.function is None:
            raise RuntimeError(
                "Cannot build: no function assigned. Loaded, copied and derived models "
                "have none. Set model.function first."
            )

    def _order(self, derivative_order, derivative_id):
        """Return the order that the two arguments ask for, the value if there is none."""
        if derivative_id is None:
            if derivative_order is None:
                return [0] * self.num_dimensions
            return _check_orders(derivative_order, self)
        if derivative_order is not None:
            raise ValueError("provide derivative_order or derivative_id, not both")
        if not 0 <= derivative_id < len(self._derivative_orders):
            raise KeyError(
                f"unknown derivative_id {derivative_id}; register via get_derivative_id() first"
            )
        return list(self._derivative_orders[derivative_id])

    def eval(
        self,
        point: PointLike,
        derivative_order: Sequence[int] | None = None,
        *,
        derivative_id: int | None = None,
    ) -> float | np.ndarray:
        """Evaluate the value or a derivative at one point.

        Parameters
        ----------
        point : list of float
            Query point inside the domain, one coordinate per dimension.
        derivative_order : list of int, optional
            Derivative order per dimension, from 0 to ``max_derivative_order``.
            Without it, the result is the value.
        derivative_id : int, optional
            An id from ``get_derivative_id()``, in place of ``derivative_order``.

        Returns
        -------
        float or ndarray of shape (m,)
            Value or derivative at the point. An array if the model is a
            ``ChebyshevApproximation`` of a function that returns m numbers.

        Raises
        ------
        RuntimeError
            If the model has not been built.
        ValueError
            If both ``derivative_order`` and ``derivative_id`` are given, if an
            order is not an integer from 0 to ``max_derivative_order``, if the
            point is outside the domain, or if a spline is differentiated along
            a dimension in which the point sits on a knot.
        KeyError
            If ``derivative_id`` is not registered.
        """
        self._check_built()
        order = self._order(derivative_order, derivative_id)
        return self._evaluate(_check_point(point, self.domain), [order])[0]

    def eval_batch(
        self,
        points: ArrayLike,
        derivative_order: Sequence[int] | Sequence[Sequence[int]] | None = None,
        *,
        derivative_id: int | None = None,
    ) -> np.ndarray:
        """Evaluate the value, one derivative or several at many points.

        Parameters
        ----------
        points : array_like of shape (N, num_dimensions)
            Query points. A model with one input also accepts a flat array.
        derivative_order : list of int or list of list of int, optional
            As in ``eval()``, or a list of such orders, as in ``eval_multi()``.
            One call for several orders shares the work they have in common.
        derivative_id : int, optional
            As in ``eval()``.

        Returns
        -------
        ndarray of shape (N,), or (N, k) for a list of k orders
            Value or derivative at each point, with one column per order. For a
            function that returns m numbers, m is an extra last axis.

        Raises
        ------
        RuntimeError
            If the model has not been built.
        ValueError
            As in ``eval()``, for any of the points, or if ``points`` has the
            wrong shape.
        KeyError
            If ``derivative_id`` is not registered.
        """
        self._check_built()
        if derivative_order is not None:
            derivative_order = list(derivative_order)  # an iterator can be read only once
        several = derivative_order is not None and any(map(np.iterable, derivative_order))
        if several and derivative_id is None:
            orders = [_check_orders(order, self) for order in derivative_order]
        else:
            orders = [self._order(derivative_order, derivative_id)]
        results = self._evaluate_batch(_validate_points(points, self.domain), orders)
        return results if several else results[:, 0]

    def eval_grid(
        self,
        axes: Sequence[ArrayLike],
        derivative_order: Sequence[int] | None = None,
        *,
        derivative_id: int | None = None,
    ) -> np.ndarray:
        """Evaluate the value or one derivative at every combination of the given coordinates.

        On a ``ChebyshevApproximation`` with two or more inputs this is much faster than
        ``eval_batch()`` for many points. The other classes take the same time.

        Parameters
        ----------
        axes : list of array_like
            One flat list of coordinates per dimension, in any order. Use a list of
            one number to hold an input fixed.
        derivative_order : list of int, optional
            As in ``eval()``.
        derivative_id : int, optional
            As in ``eval()``.

        Returns
        -------
        ndarray of shape (len(axes[0]), len(axes[1]), ...)
            Entry ``[i, j, ...]`` belongs to the point ``(axes[0][i], axes[1][j], ...)``.
            A model with m outputs adds a last axis of length m.

        Raises
        ------
        RuntimeError
            If the model has not been built.
        ValueError
            As in ``eval()``, for any of the points, or if ``axes`` is not one
            flat list per dimension.
        KeyError
            If ``derivative_id`` is not registered.
        """
        self._check_built()
        order = self._order(derivative_order, derivative_id)
        _validate_length("axes", axes, self.num_dimensions)
        axes = [np.asarray(xs, dtype=float) for xs in axes]
        for d, (xs, (lo, hi)) in enumerate(zip(axes, self.domain, strict=True)):
            if xs.ndim != 1 or not ((lo <= xs) & (xs <= hi)).all():
                raise ValueError(f"axes[{d}] must be a flat list of numbers in [{lo}, {hi}]")
        return self._evaluate_grid(axes, order)

    def _evaluate_grid(self, axes, order):
        return self._evaluate_batch(_grid_points(axes), [order]).reshape([len(xs) for xs in axes])

    def eval_multi(
        self, point: PointLike, derivative_orders: Sequence[Sequence[int]]
    ) -> list[float] | list[np.ndarray]:
        """Evaluate several derivatives at one point, sharing the work they have in common.

        Parameters
        ----------
        point : list of float
            Query point inside the domain, one coordinate per dimension.
        derivative_orders : list of list of int
            One derivative order per result, each as in ``eval()``.

        Returns
        -------
        list of float or of ndarray
            One result per derivative order, each as in ``eval()``.

        Raises
        ------
        RuntimeError
            If the model has not been built.
        ValueError
            As in ``eval()``, for any of the orders.
        """
        self._check_built()
        orders = [_check_orders(order, self) for order in derivative_orders]
        return self._evaluate(_check_point(point, self.domain), orders)

    def get_derivative_id(self, derivative_order: Sequence[int]) -> int:
        """Register a derivative order and return a number that stands for it.

        The same order always gets the same id. Ids count up from 0. They are
        kept in pickles but not in ``.pcb`` files, and a model derived from this
        one starts without any.

        Parameters
        ----------
        derivative_order : list of int
            Derivative order per dimension, from 0 to ``max_derivative_order``.

        Returns
        -------
        int
            The id, for ``eval()`` and ``eval_batch()``.

        Raises
        ------
        ValueError
            If the order has the wrong length or an entry is out of range.
        """
        order = tuple(_check_orders(derivative_order, self))
        if order not in self._derivative_orders:
            self._derivative_orders += (order,)
        return self._derivative_orders.index(order)

    def __getstate__(self) -> dict:
        """Return picklable state, excluding the original function."""
        from pychebyshev._version import __version__

        return {**self.__dict__, "function": None, "_pychebyshev_version": __version__}

    def __setstate__(self, state: dict) -> None:
        """Restore state from a pickled dict."""
        from pychebyshev._version import __version__

        saved_version = state.pop("_pychebyshev_version", None)
        if "num_dimensions" in state:  # Now a property, so only older versions store it.
            raise ValueError(
                f"This model was pickled by pychebyshev {saved_version or '(unknown version)'}, "
                "which stored other fields. Build it again. A dense model, or a spline "
                "with one node count per dimension, can also be loaded with the old "
                "version and saved with format='binary'. Those files still load."
            )
        if saved_version != __version__:
            warnings.warn(
                f"This object was saved with pychebyshev {saved_version}, "
                f"but you are loading it with {__version__}. "
                f"Evaluation results may differ if internal data layout changed.",
                UserWarning,
                stacklevel=2,
            )
        self.__dict__.update(state)


class ChebyshevApproximation(_Interpolant):
    """Multi-dimensional Chebyshev approximation using barycentric interpolation.

    Pre-computes barycentric weights for all dimensions at build time,
    so a query needs only tensor contractions.
    Supports analytical derivatives via spectral differentiation matrices.

    Parameters
    ----------
    function : callable
        Function to approximate. Signature: ``f(point) -> float``
        where ``point`` is a list of floats. It may also return a flat array of m
        numbers, such as one price per strike. It is still called once per node, and
        evaluation then returns m numbers.
    domain : list of (float, float)
        Bounds [(lo, hi), ...] for each dimension.
    n_nodes : list of (int or None), optional
        Number of Chebyshev nodes per dimension. Entries may be None
        when ``error_threshold`` is set, signalling auto-N mode for
        that dimension. If omitted entirely, ``error_threshold`` must
        be provided. Default is None.
    max_derivative_order : int, optional
        Maximum derivative order to support. Default is 2.
    error_threshold : float, optional
        When set, enables error-driven auto-N construction: any
        dimension with an unresolved (None) entry in ``n_nodes`` is
        refined via the build-time doubling loop until the sup-norm
        error estimate falls below this threshold (or ``max_n`` is
        reached). With several outputs, the worst one counts. Default is None.
    max_n : int, optional
        Upper cap on per-dimension node count when the doubling loop
        refines auto dims. Default is 64.
    special_points : list of list of float, optional
        Per-dimension kinks or discontinuities.  When any dimension has at
        least one point, construction transparently returns a
        ``ChebyshevSpline`` via ``__new__`` dispatch (precedent:
        ``pathlib.Path``).  Each inner list must be strictly inside
        its domain interval, sorted, and free of duplicates.  When set,
        ``n_nodes`` must be nested as ``List[List[int | None]]`` with
        ``len(n_nodes[d]) == len(special_points[d]) + 1``.  Default is
        ``None``.
    defer_build : bool, optional
        If True, make the grid only, for values that come later through
        ``set_original_function_values()``. ``function`` must be None. Default is False.
    n_workers : int, optional
        Number of processes that call ``function``, one point at a time. -1 uses
        every core. Cannot be combined with ``vectorized``. Default is None, no processes.
    vectorized : bool, optional
        If True, ``function`` takes an array of shape ``(m, num_dimensions)``, one
        point per row, and returns ``m`` values, or an array of shape ``(m, outputs)``.
        The build then needs few calls. A fixed grid is one call, so split it inside
        ``function`` if memory is short. Default is False.

    Examples
    --------
    >>> import math
    >>> def f(x):
    ...     return math.sin(x[0]) + math.sin(x[1])
    >>> cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [11, 11]).build()
    >>> round(float(cheb.eval([0.5, 0.3])), 4)
    0.7749

    Notes
    -----
    When ``special_points`` is provided with any kink, the return value is
    a ``ChebyshevSpline`` instance — not a ``ChebyshevApproximation``.
    Use ``type(obj)`` or ``isinstance(obj, ChebyshevSpline)`` to distinguish
    if needed.  All downstream features (eval, integrate, algebra,
    extrude/slice, save/load) work identically on either type.
    """

    # Defaults for derived models, which are created without __init__.
    error_threshold: float | None = None
    max_n: int = 64

    def __new__(
        cls,
        function: Callable | None = None,
        domain: DomainLike | None = None,
        n_nodes: AutoNodesLike | None = None,
        *,
        max_derivative_order: int = 2,
        error_threshold: float | None = None,
        max_n: int = 64,
        special_points: SpecialPoints | KnotsLike | None = None,
        defer_build: bool = False,
        n_workers: int | None = None,
        vectorized: bool = False,
    ):
        """Dispatch to ChebyshevSpline when special_points declares any kink.

        Python skips ``__init__`` on this class when ``__new__`` returns an
        instance that is not an instance of ``cls`` (or subclass).
        ChebyshevSpline is not a subclass of ChebyshevApproximation, so the
        spline's own ``__init__`` (already run inside the return expression
        below) is not overwritten.

        All parameters default to ``None`` so pickle/copy protocols can call
        ``__new__(cls)`` without positional arguments; real construction
        still goes through ``__init__``.
        """
        if isinstance(special_points, SpecialPoints):
            special_points = [list(k) for k in special_points.knots_per_dim]
        if special_points is not None:
            # Outer validation runs whether or not any dim is non-empty, so
            # typos like special_points=[[]] on a 2D problem or
            # special_points=[0.0] (missing inner list) surface immediately.
            domain, _ = _own_grid(domain, None)
            if len(special_points) != len(domain):
                raise ValueError(
                    f"special_points must have {len(domain)} entries, "
                    f"got {len(special_points)}"
                )
            for d, sp in enumerate(special_points):
                if not isinstance(sp, (list, tuple)):
                    raise ValueError(
                        f"special_points[{d}] must be a list/tuple of floats, "
                        f"got {type(sp).__name__}: {sp!r}"
                    )
            if any(len(sp) > 0 for sp in special_points):
                from pychebyshev.spline import ChebyshevSpline
                domain, n_nodes = _own_grid(domain, n_nodes)
                if n_nodes is not None and not any(isinstance(n, list) for n in n_nodes):
                    raise ValueError(
                        "n_nodes must be nested as List[List[int]] when special_points "
                        f"is present; got {n_nodes!r}"
                    )
                return ChebyshevSpline(
                    function,
                    domain,
                    n_nodes=n_nodes,
                    knots=special_points,
                    max_derivative_order=max_derivative_order,
                    error_threshold=error_threshold,
                    max_n=max_n,
                    defer_build=defer_build,
                    n_workers=n_workers,
                    vectorized=vectorized,
                )
        return super().__new__(cls)

    def __init__(
        self,
        function: Callable,
        domain: DomainLike,
        n_nodes: AutoNodesLike | None = None,
        *,
        max_derivative_order: int = 2,
        error_threshold: float | None = None,
        max_n: int = 64,
        special_points: SpecialPoints | KnotsLike | None = None,
        defer_build: bool = False,
        n_workers: int | None = None,
        vectorized: bool = False,
    ):
        if isinstance(special_points, SpecialPoints):
            special_points = special_points.knots_per_dim
        if special_points is not None:
            special_points = [list(k) for k in special_points]
        self.function = function
        self.domain, n_nodes = _own_grid(domain, n_nodes)
        _validate_refinement(error_threshold, max_n)
        self.error_threshold = error_threshold
        self.max_n = max_n
        self.max_derivative_order = max_derivative_order
        self.special_points = special_points
        self.vectorized = vectorized
        self.n_workers = _normalize_n_workers(n_workers, vectorized)

        # Normalize n_nodes — None means "auto this dim"
        if n_nodes is None:
            if error_threshold is None and not defer_build:
                raise ValueError(
                    "Must provide either n_nodes (explicit) or error_threshold "
                    "(auto-N). Got neither."
                )
            n_nodes = [None] * self.num_dimensions
        elif any(n is None for n in n_nodes) and error_threshold is None:
            raise ValueError(
                "None entries in n_nodes require error_threshold to be set "
                "(auto-N mode)."
            )

        _validate_counts(n_nodes)
        self.n_nodes = n_nodes
        # Preserve the user's original intent (None sentinels intact) so
        # a second build() call after the doubling loop has resolved all
        # Ns can still dispatch to the auto-N path when the user
        # tightens error_threshold and rebuilds.
        self._original_n_nodes: list[int | None] = list(self.n_nodes)

        self.tensor_values: np.ndarray | None = None
        self.weights: list[np.ndarray] | None = None
        self.diff_matrices: list[np.ndarray] | None = None
        self.build_time: float = 0.0
        self.n_evaluations: int = 0
        self._cached_error_estimate: float | None = None

        # Deferred-build path: grid metadata only, no function evaluation.
        if defer_build:
            if function is not None:
                raise ValueError(
                    "defer_build=True requires function=None (the deferred-construction "
                    "workflow expects values to be supplied via "
                    "set_original_function_values() later)"
                )
            if self.n_nodes is None or any(
                not isinstance(n, int) or n <= 0 for n in self.n_nodes
            ):
                raise ValueError(
                    "defer_build=True requires explicit positive int n_nodes; "
                    "auto-N (error_threshold) is not supported in deferred mode"
                )
            self._initialize_grid_only()
            return

        # Generate nodes only if n_nodes is fully resolved; otherwise
        # _build_with_threshold() generates them on each iteration.
        self.node_arrays: list[np.ndarray] = []
        if all(n is not None for n in self.n_nodes):
            self._generate_nodes()

    def _generate_nodes(self) -> None:
        """Populate self.node_arrays (Chebyshev grid, sorted) from self.n_nodes.

        Weights and differentiation matrices are generated by build(),
        not here.
        """
        self.node_arrays = []
        for d in range(self.num_dimensions):
            nodes_std = chebpts1(self.n_nodes[d])
            a, b = self.domain[d]
            nodes_scaled = 0.5 * (a + b) + 0.5 * (b - a) * nodes_std
            self.node_arrays.append(np.sort(nodes_scaled))

    def _initialize_grid_only(self) -> None:
        """Populate nodes, weights, and diff_matrices without evaluating
        the function.

        Creates the same grid as ``from_values()``.
        """
        from pychebyshev._extrude_slice import _make_nodes_for_dim

        self.node_arrays = []
        for d in range(self.num_dimensions):
            lo, hi = self.domain[d]
            self.node_arrays.append(_make_nodes_for_dim(lo, hi, self.n_nodes[d]))

        self.weights, self.diff_matrices = _axis_operators(self.node_arrays)

    def set_original_function_values(self, values) -> None:
        """In-place mutator: populate this interpolant's tensor with explicit
        function values.  After this call the interpolant is fully evaluable.

        Use this instead of ``build()`` when the values are computed elsewhere.
        It works with or without ``defer_build=True``, and is an in-place
        alternative to ``from_values()``. The node counts must be fixed.

        Parameters
        ----------
        values : array_like
            Tensor of shape ``tuple(self.n_nodes)`` containing the function
            values at the points returned by ``get_evaluation_points()``,
            laid out in C-order (matching ``nodes()`` output). For a function
            with m outputs, add a last axis of length m.

        Raises
        ------
        RuntimeError
            If this interpolant is already constructed (``build()`` was called,
            or this method was already called).
        ValueError
            On shape mismatch or if *values* contains NaN or Inf.
        """
        if self.tensor_values is not None:
            raise RuntimeError(
                "interpolant is already constructed; "
                "set_original_function_values() is for models without values"
            )
        arr = np.asarray(values, dtype=np.float64)
        expected_shape = tuple(self.n_nodes)
        # As in from_values(), one more axis holds several outputs.
        if arr.ndim > self.num_dimensions + 1 or arr.shape[: self.num_dimensions] != expected_shape:
            raise ValueError(
                f"values shape {arr.shape} does not match expected {expected_shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("values contains NaN or Inf (must be finite)")
        self._initialize_grid_only()
        self.tensor_values = arr.copy()
        self.function = None  # function-less interpolant

    def build(
        self, *, verbose: bool | int = False, check_points: ArrayLike | None = None
    ) -> ChebyshevApproximation:
        """Build the Chebyshev approximation by evaluating the function on the grid.

        If ``error_threshold`` was provided to ``__init__``, runs the
        doubling loop until the target precision is reached (or
        ``max_n`` is hit on all auto dims). Otherwise builds on the
        fixed grid specified by ``n_nodes``.

        Parameters
        ----------
        verbose : bool or int, optional
            If True or 1, print build progress. If 2, also show a tqdm
            progress bar (requires ``pychebyshev[viz]``). Default is False.
        check_points : array_like of shape (N, num_dimensions), optional
            Points that an automatic grid must also fit within ``error_threshold``,
            such as a narrow peak that the built-in checks can miss. Models with
            knots (``special_points``) do not take them.

        Returns
        -------
        ChebyshevApproximation
            This model, so that you can write ``model = ChebyshevApproximation(...).build()``.

        Notes
        -----
        In auto-N mode (``error_threshold`` set), ``n_evaluations``
        and ``build_time`` are **accumulated across doubling
        iterations** and reflect the total work performed, not just
        the final iteration. In fixed-N mode they reflect a single
        build.

        Dispatch keys off the user's *original* ``n_nodes``
        (preserved as ``_original_n_nodes``), so a second
        ``build()`` after mutating ``error_threshold`` correctly
        re-runs the doubling loop instead of silently bypassing it.

        Raises
        ------
        RuntimeError
            If ``function`` is None (e.g., object was produced via
            ``from_values()``, ``load()``, algebra, ``slice``, or
            ``extrude`` — use those factories directly).
        ValueError
            If ``check_points`` is given but every node count is fixed, or if one of
            the points is outside the domain.
        """
        self._check_function()
        # Derived models have no recorded request; their counts are resolved.
        automatic = any(n is None for n in getattr(self, "_original_n_nodes", self.n_nodes))
        if check_points is None:
            check_points = ()
        elif automatic:
            check_points = _validate_points(check_points, self.domain)
        else:
            raise ValueError("check_points needs automatic node counts (error_threshold)")
        if automatic:
            previous = self.__dict__.copy()
            try:
                self._build_with_threshold(verbose, check_points)
            except Exception:
                self.__dict__ = previous
                raise
        else:
            self._build_fixed_grid(verbose=verbose)
        return self

    def _sample(self, points):
        """Evaluate the function at every row of ``points``. It may return several outputs."""
        return _evaluate_points(
            self.function, points, self.vectorized, self.n_workers, several_outputs=True
        )

    def _validate_auto_grid(self, auto_dims, check_points=()):
        """Check the next grid, retaining only the worst growable axis's samples."""
        errors = [0.0] * self.num_dimensions
        worst, sampled, calls = -1.0, None, 0

        def residual(expected, fit):
            diff = float(np.abs(expected - fit).max())
            if not np.isfinite(diff):
                raise ValueError("Non-finite residual during adaptive validation")
            return diff

        for dim in auto_dims:
            n = self.n_nodes[dim]
            lo, hi = self.domain[dim]
            capped = n >= self.max_n
            axes = self.node_arrays.copy()
            if capped:
                # Interlace the roots without sampling either boundary.
                axis = lo + (hi - lo) * (0.5 - 0.5 * np.cos(np.pi * np.arange(n + 1) / n))
                axis[0] = lo + (self.node_arrays[dim][0] - lo) / 2
                axis[-1] = hi - (hi - self.node_arrays[dim][-1]) / 2
                # A half-gap can round back onto an endpoint or a stored root.
                axis = np.setdiff1d(axis[(lo < axis) & (axis < hi)], self.node_arrays[dim])
                if not axis.size:
                    raise ValueError("No distinct interior validation points at double precision")
                axes[dim] = axis
            else:
                nodes = chebpts1(min(2 * n, self.max_n))
                axes[dim] = 0.5 * (lo + hi) + 0.5 * (hi - lo) * nodes
                self._check_interior_roots(dim, axes[dim])
            shape = tuple(map(len, axes))
            points = _grid_points(axes)
            values = self._sample(points).reshape(*shape, *self._output_shape)
            calls += len(points)
            # The probe grid differs from the fitted grid along ``dim`` only.
            fit = _resample(
                self.tensor_values, dim, axes[dim], self.node_arrays[dim], self.weights[dim]
            )
            errors[dim] = residual(values, fit)
            if not capped and errors[dim] > worst:
                worst, sampled = errors[dim], values

        # Nested roots can alias the same mode, and a product of modes can vanish
        # on every single axis. Check two irregular points and the caller's as well.
        if max(errors) <= self.error_threshold:
            probes = np.array([_probe(0, self.domain), _probe(1, self.domain), *check_points])
            diff = residual(
                self._sample(probes), self._evaluate_batch(probes, [[0] * self.num_dimensions])[:, 0]
            )
            calls += len(probes)
            if diff > self.error_threshold:
                errors[min(auto_dims, key=self.n_nodes.__getitem__)] = diff
                sampled = None
        return errors, calls, sampled

    def _check_interior_roots(self, dim, roots):
        lo, hi = self.domain[dim]
        if roots[0] <= lo or roots[-1] >= hi:
            raise ValueError("Adaptive grid lacks distinct interior coordinates at double precision")

    def _build_with_threshold(self, verbose: bool | int = False, check_points=()) -> None:
        """Iteratively double auto-dim Ns until error_estimate <= threshold.

        Refine the largest coefficient tail, then check off-grid residuals.
        A failed probe can trigger further refinement up to max_n.
        Accumulates ``n_evaluations`` and ``build_time`` across
        iterations so the post-build counters reflect the *total*
        work done, not just the final iteration.
        """
        assert self.error_threshold is not None
        assert any(n is None for n in self._original_n_nodes), (
            "_build_with_threshold called with all Ns resolved"
        )

        # Resolve: ints stay, None starts at 3
        current: list[int] = [
            n if n is not None else 3 for n in self._original_n_nodes
        ]
        auto_dims = [
            i for i, n in enumerate(self._original_n_nodes) if n is None
        ]

        total_evals = 0
        total_build_time = 0.0

        sampled = None
        while True:
            self.n_nodes = list(current)
            self._cached_error_estimate = None
            self._generate_nodes()
            for dim, roots in enumerate(self.node_arrays):
                self._check_interior_roots(dim, roots)
            self._build_fixed_grid(verbose=verbose, sampled=sampled)
            sampled = None
            total_evals += self.n_evaluations
            total_build_time += self.build_time

            # Compute per-dim errors once per iteration; derive the
            # total from their sum and seed the cache so any external
            # error_estimate() call on the final object hits the cache.
            per_dim = self._error_estimate_per_dim(last_only=True)
            err = float(sum(per_dim))
            self._cached_error_estimate = err

            if verbose:
                print(f"[auto-N] n_nodes={current}, error={err:.3e}")

            if err <= self.error_threshold:
                start = time.perf_counter()
                per_dim, calls, sampled = self._validate_auto_grid(auto_dims, check_points)
                total_evals += calls
                total_build_time += time.perf_counter() - start
                err = max(err, max(per_dim))
                self._cached_error_estimate = err
                if err <= self.error_threshold:
                    break

            # Pick worst auto dim not yet at max_n
            candidates = [
                (per_dim[i], i)
                for i in auto_dims
                if current[i] < self.max_n
            ]
            if not candidates:
                warnings.warn(
                    f"max_n={self.max_n} reached on all auto dims "
                    f"before error_threshold={self.error_threshold:.2e} "
                    f"satisfied (last error={err:.3e}). "
                    f"Increase max_n or relax error_threshold.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                break

            # Largest per-dim error first; ties → lowest index
            candidates.sort(key=lambda t: (-t[0], t[1]))
            worst_dim = candidates[0][1]
            # Double the worst axis.
            current[worst_dim] = min(2 * current[worst_dim], self.max_n)

        # Commit accumulated counters (overwrite per-iteration values)
        self.n_evaluations = total_evals
        self.build_time = total_build_time

    def _build_fixed_grid(self, verbose: bool | int = False, sampled=None) -> None:
        """Build tensor values on the already-resolved (all-int) grid.

        Called by build() for fixed node counts, and by _build_with_threshold()
        for each grid it tries. Both check that a function is assigned.
        """
        total = math.prod(map(int, self.n_nodes))
        if verbose:
            print(f"Building {self.num_dimensions}D Chebyshev approximation "
                  f"({total:,} evaluations)...")

        start = time.time()

        # Reuse an already evaluated probe grid when that axis wins.
        if sampled is not None:
            tensor_values = sampled
        else:
            values = self._sample(_grid_points(self.node_arrays))
            tensor_values = values.reshape(*self.n_nodes, *values.shape[1:])

        weights, diff_matrices = _axis_operators(self.node_arrays)

        self.tensor_values = tensor_values
        self.weights = weights
        self.diff_matrices = diff_matrices
        self._cached_error_estimate = None
        self.n_evaluations = total if sampled is None else 0
        self.build_time = time.time() - start

        if verbose:
            total_weights = sum(len(w) for w in self.weights)
            print(f"  Built in {self.build_time:.3f}s "
                  f"({total_weights} weights, {total_weights * 8} bytes)")

    def _rows(self, dim, xs, order):
        """One row per entry of ``xs``. Times values on the nodes of ``dim``, it evaluates there."""
        rows = _interpolation_rows(xs, self.node_arrays[dim], self.weights[dim])
        for _ in range(order):
            rows = rows @ self.diff_matrices[dim]
        return rows

    def basis(
        self, points: ArrayLike, derivative_order: Sequence[int] | None = None
    ) -> np.ndarray:
        """Return the matrix that turns values on the grid into values at *points*.

        For ``B = model.basis(points)``, ``B @ model.tensor_values.ravel()`` is
        ``model.eval_batch(points)``. With m outputs, use ``reshape(-1, m)`` in place of
        ``ravel()``. The matrix does not depend on the values, so it can be
        used to solve for them, as in a Bellman, Euler or pricing equation. A model made with
        ``defer_build=True`` is enough: it has a grid and no function. Once the values are
        known, pass them to ``set_original_function_values()``. With several inputs, pass
        ``values.reshape(model.n_nodes)``.

        Parameters
        ----------
        points : array_like of shape (N, num_dimensions)
            Points inside the domain. A model with one input also accepts a flat array.
        derivative_order : list of int, optional
            As in ``eval()``.

        Returns
        -------
        ndarray of shape (N, prod(n_nodes))
            One row per point and one column per row of ``get_evaluation_points()``. All of
            it is stored, so this is for small grids.

        Raises
        ------
        RuntimeError
            If the model has no grid yet.
        ValueError
            As in ``eval_batch()``.

        Examples
        --------
        Solve v(x) = x + 0.5 v(x / 2). The answer is v(x) = 4x / 3.

        >>> model = ChebyshevApproximation(None, [[0, 1]], [3], defer_build=True)
        >>> x = model.get_evaluation_points()
        >>> v = np.linalg.solve(np.eye(3) - 0.5 * model.basis(x / 2), x[:, 0])
        >>> model.set_original_function_values(v)
        >>> round(model.eval([0.6]), 10)
        0.8
        """
        if self.weights is None:
            raise RuntimeError("Call build() first, or make the model with defer_build=True")
        order = self._order(derivative_order, None)
        points = _validate_points(points, self.domain)
        # The last input changes fastest, as in the grid.
        return reduce(
            khatri_rao, [self._rows(d, xs, order[d]).T for d, xs in enumerate(points.T)]
        ).T

    def _evaluate_batch(self, points, orders):
        """Evaluate at points that have already been checked, one column per order."""
        first = self.tensor_values.reshape(self.n_nodes[0], -1)
        # Keep each intermediate array below about 32 MB.
        chunk = max(1, 2**22 // max(first.shape[1], *self.n_nodes))
        results = np.empty((len(points), len(orders), *self._output_shape))
        for start in range(0, len(points), chunk):
            block = slice(start, start + chunk)
            rows = [
                _interpolation_rows(points[block, d], self.node_arrays[d], self.weights[d])
                for d in range(self.num_dimensions)
            ]

            # Contract one axis at a time, once for all orders that agree so far.
            partial = {(): first}
            for d, row in enumerate(rows):
                before, partial = partial, {}
                for prefix in {tuple(order[: d + 1]) for order in orders}:
                    weights, current = row, before[prefix[:-1]]
                    for _ in range(prefix[-1]):
                        weights = weights @ self.diff_matrices[d]
                    if d > 0:
                        weights = weights[:, np.newaxis]
                        current = current.reshape(*row.shape, -1)
                    partial[prefix] = weights @ current
            for column, order in enumerate(orders):
                results[block, column] = partial[tuple(order)].reshape(-1, *self._output_shape)
        return results

    def _evaluate_grid(self, axes, order):
        """Evaluate along one axis at a time, those that shrink the array most first."""
        result = self.tensor_values
        for d in sorted(range(len(axes)), key=lambda d: len(axes[d]) / self.n_nodes[d]):
            result = _contract(self._rows(d, axes[d], order[d]), result, d)
        return result

    def _evaluate(self, point, derivative_orders):
        """Evaluate several derivatives at a point that has already been checked."""
        dim_info = [
            _interpolation_basis(point[d], self.node_arrays[d], self.weights[d])
            for d in range(self.num_dimensions)
        ]

        results = []
        for deriv_order in derivative_orders:
            # Contract the first axis each time, with the rest flattened for BLAS.
            # An output axis comes last, so it is what remains.
            current = self.tensor_values
            for d, (exact_idx, w_norm) in enumerate(dim_info):
                current = current.reshape(self.n_nodes[d], -1)
                if exact_idx is not None and deriv_order[d] == 0:
                    current = current[exact_idx]
                    continue
                # Differentiating the row of weights is cheaper than the whole tensor.
                row = np.eye(1, self.n_nodes[d], exact_idx)[0] if w_norm is None else w_norm
                for _ in range(deriv_order[d]):
                    row = row @ self.diff_matrices[d]
                current = row @ current
            # At a node, current can still be a view of the stored values.
            results.append(current.copy() if self._output_shape else float(current[0]))
        return results

    @property
    def _output_shape(self) -> tuple[int, ...]:
        """``(m,)`` if the function returns m numbers, and ``()`` if it returns one."""
        return self.tensor_values.shape[self.num_dimensions :]

    def _check_one_output(self) -> None:
        self._check_built()
        if self._output_shape:
            raise ValueError("this needs a model with one output; take one with output(j)")

    def output(self, j: int) -> ChebyshevApproximation:
        """Return a model of output *j* alone, for a function that returns several numbers.

        The result is an ordinary model with one output. Use it where only one makes
        sense: ``roots()``, ``minimize()``, ``maximize()``, ``sobol_indices()``, the
        2-D plots and the binary file format.

        Parameters
        ----------
        j : int
            Position of the output in the array that the function returns.

        Returns
        -------
        ChebyshevApproximation
            A built model with ``function=None``.

        Raises
        ------
        RuntimeError
            If the model has not been built.
        ValueError
            If the function returns a plain number.
        IndexError
            If there is no output *j*.
        """
        self._check_built()
        if not self._output_shape:
            raise ValueError("the model has a single output already")
        return self._from_grid(self, self.tensor_values[..., j].copy())

    @property
    def built(self) -> bool:
        """Whether the model is ready to evaluate."""
        return self.tensor_values is not None

    def get_constructor_type(self) -> str:
        """Return the class name."""
        return type(self).__name__

    @staticmethod
    def is_dimensionality_allowed(num_dimensions: int) -> bool:
        """Return whether this interpolant class supports the given number of
        dimensions. Returns True for any ``num_dimensions >= 1``. Provided as
        a hook for future per-class capability caps."""
        return isinstance(num_dimensions, int) and num_dimensions >= 1

    def get_special_points(self) -> list[list[float]] | None:
        """Return the special points (kinks/knots) declared at construction.

        Returns ``None`` if no ``special_points`` was passed. If
        ``special_points`` declared any non-empty list, ``__new__``
        dispatched to ``ChebyshevSpline``; this getter on a
        ``ChebyshevApproximation`` therefore returns either ``None``
        or a list-of-empty-lists.
        """
        return self.special_points

    # ------------------------------------------------------------------
    # Error estimation
    # ------------------------------------------------------------------

    @staticmethod
    def _chebyshev_coefficients_1d(values: np.ndarray) -> np.ndarray:
        """Compute Chebyshev expansion coefficients from values at Type I nodes.

        Uses DCT-II (`scipy.fft.dct`) matching the Type I (``chebpts1``)
        node distribution used by this library.

        Parameters
        ----------
        values : ndarray of shape (n,)
            Function values at Chebyshev Type I nodes in ascending order.

        Returns
        -------
        ndarray of shape (n,)
            Chebyshev coefficients c_0, c_1, ..., c_{n-1}.

        References
        ----------
        Ruiz & Zeron (2022), Section 3.4 — Ex Ante Error Estimation.
        """
        n = len(values)
        # Reverse to decreasing-node order for DCT-II convention
        coeffs = dct(values[::-1], type=2) / n
        coeffs[0] /= 2
        return coeffs

    def _error_estimate_per_dim(self, last_only=False) -> list[float]:
        """Per-dimension max magnitudes of the last two coefficients.

        Returns one float per dimension; ``error_estimate()`` returns the sum.
        Automatic sizing passes ``last_only`` because it also checks residuals
        between the nodes, and the second coefficient would only enlarge grids.
        A fixed axis with one node has only a constant term, which is then left out.
        Split out so ``_build_with_threshold`` can pick the worst-contributing
        dim to refine.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()

        per_dim: list[float] = []
        for d, n in enumerate(self.n_nodes):
            # Nodes run in decreasing order in the DCT-II convention.
            coeffs = dct(np.flip(self.tensor_values, d), type=2, axis=d)
            start = max(1, n - 1) if last_only else _tail_start(n)
            tail = np.abs(np.moveaxis(coeffs, d, 0)[start:]).max(initial=0)
            per_dim.append(float(tail) / (n if n > 1 else 2))  # The constant term is halved.
        return per_dim

    def error_estimate(self) -> float:
        """Estimate the supremum-norm interpolation error.

        After adaptive construction the cached estimate also includes the
        largest validation residual on the accepted or capped grid.

        Computes Chebyshev expansion coefficients via DCT-II for each
        1-D slice of the tensor, and returns the sum of per-dimension
        maximum magnitudes of the last two coefficients. One of the two is
        zero for an even or odd function. The constant term is not counted:

        $$\\hat{E} = \\sum_{d=1}^{D}
        \\max_{\\text{slices along } d} \\max(|c_{n_d - 2}|, |c_{n_d - 1}|)$$

        This adapts the ex ante error estimation from Ruiz & Zeron (2022),
        Section 3.4, which uses only the last coefficient.

        Returns
        -------
        float
            Estimated maximum interpolation error (sup-norm). With several outputs,
            one number that covers them all; use ``output(j)`` for a single one.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        if self._cached_error_estimate is not None:
            return self._cached_error_estimate
        total = float(sum(self._error_estimate_per_dim()))
        self._cached_error_estimate = total
        return total

    def sobol_indices(self, distributions: Sequence | None = None) -> dict:
        """Compute first-order and total-order Sobol sensitivity indices.

        They are computed from the model's coefficients, without random sampling.

        Parameters
        ----------
        distributions : sequence, optional
            One entry per dimension: a frozen continuous ``scipy.stats`` distribution, or
            None for uniform on the domain. By default every input is uniform. The inputs
            are independent. A model knows nothing outside its domain, so each
            distribution is conditioned on the domain.

        Returns
        -------
        dict
            ``{"first_order": {dim: index}, "total_order": {dim: index},
            "variance": float}``

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If a distribution has no probability in the domain, or the count is wrong.

        Examples
        --------
        >>> from scipy import stats
        >>> model = ChebyshevApproximation(lambda x: x[0] + x[1], [[0, 1], [0, 1]], [3, 3])
        >>> model = model.build()
        >>> print(f"{model.sobol_indices()['first_order'][0]:.3f}")
        0.500
        >>> laws = [stats.norm(0.5, 0.05), None]
        >>> print(f"{model.sobol_indices(laws)['first_order'][0]:.3f}")
        0.029
        """
        from pychebyshev._sensitivity import _piecewise_sobol

        self._check_one_output()

        return _piecewise_sobol([self], (1,) * self.num_dimensions, self.domain, distributions)

    def get_num_evaluation_points(self) -> int:
        """Return the number of points where ``f`` was (or will be) evaluated.

        This is ``prod(n_nodes)``. Automatic node counts are known only after ``build()``.

        Returns
        -------
        int
            Total number of grid points at which ``f`` is evaluated.

        Raises
        ------
        RuntimeError
            If a node count is automatic and the model is not built.
        """
        if None in self.n_nodes:
            self._check_built()
        return math.prod(map(int, self.n_nodes))

    def get_evaluation_points(self) -> np.ndarray:
        """Return the grid of points where ``f`` was (or will be) evaluated.

        Automatic node counts are known only after ``build()``.

        Returns
        -------
        np.ndarray
            Shape ``(N, num_dimensions)`` where ``N = prod(n_nodes)``. Points
            are listed in C-order: dim-0 outermost, dim-(d-1) innermost.

        Raises
        ------
        RuntimeError
            If a node count is automatic and the model is not built.
        """
        if None in self.n_nodes:
            self._check_built()
        return _grid_points(self.node_arrays)

    def clone(self) -> ChebyshevApproximation:
        """Return an independent deep copy of this interpolant.

        All mutable state (tensors, descriptor, derivative-id
        registry) is duplicated. Mutating the clone does not
        affect the original.

        Note
        ----
        Like ``save()`` / ``load()``, the source ``function`` callable is
        not duplicated -- the clone has ``function = None``. Evaluation,
        algebra and saving still work; ``build()`` needs a function.

        Returns
        -------
        ChebyshevApproximation
            A new instance with deep-copied state.
        """
        import copy
        return copy.deepcopy(self)

    def plot_convergence(self, target_error=None, max_n=64, ax=None):
        """Plot convergence: builds at increasing N, plots error decay.

        Requires the optional ``pychebyshev[viz]`` dependency group.

        Parameters
        ----------
        target_error : float | None
            If provided, draws a horizontal dashed line at this level.
        max_n : int
            Largest N to try. N starts at 4, or at ``max_n`` if that is less, and
            doubles. Each step builds a full grid of ``N ** num_dimensions`` points,
            so this suits one or two inputs.
        ax : matplotlib.axes.Axes | None
            Pre-existing axes to plot into. Creates a new figure if None.

        Returns
        -------
        matplotlib.axes.Axes
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "plot_convergence requires matplotlib; install with "
                "`pip install pychebyshev[viz]`"
            )

        if self.function is None:
            raise RuntimeError(
                "plot_convergence requires a function-bound interpolant "
                "(this object has function=None — built via from_values, algebra, or load)"
            )

        ns = [max(1, min(4, max_n))]
        while 2 * ns[-1] <= max_n:
            ns.append(2 * ns[-1])
        errors = []
        for n in ns:
            cheb = ChebyshevApproximation(
                self.function, self.domain, [n] * self.num_dimensions,
                vectorized=self.vectorized,
            )
            cheb.build()
            errors.append(cheb.error_estimate())

        if ax is None:
            _, ax = plt.subplots()
        ax.semilogy(ns, errors, marker="o")
        ax.set_xlabel("Number of nodes per dimension (N)")
        ax.set_ylabel("Error estimate (log scale)")
        ax.set_title(f"Convergence — {self.num_dimensions}-D Chebyshev")
        if target_error is not None:
            ax.axhline(target_error, linestyle="--", color="red", label=f"target={target_error}")
            ax.legend()
        return ax

    def plot_1d(self, ax=None, n_points=200, fixed=None):
        """Plot the 1-D slice of this interpolant.

        Requires the optional ``pychebyshev[viz]`` dependency group.

        Parameters
        ----------
        ax : matplotlib.axes.Axes | None
            Pre-existing axes (creates a new figure if None).
        n_points : int
            Number of sample points along the free dim.
        fixed : dict[int, float] | None
            Map of dim → value to constrain other dims, leaving exactly one free.

        Returns
        -------
        matplotlib.axes.Axes
        """
        from pychebyshev._viz import _plot_1d_impl
        return _plot_1d_impl(self, ax=ax, n_points=n_points, fixed=fixed)

    def plot_2d_surface(self, ax=None, n_points=50, fixed=None):
        """Plot a 3-D surface for the 2-D slice. Requires matplotlib."""
        self._check_one_output()
        from pychebyshev._viz import _plot_2d_surface_impl
        return _plot_2d_surface_impl(self, ax=ax, n_points=n_points, fixed=fixed)

    def plot_2d_contour(self, ax=None, n_points=50, n_levels=20, fixed=None):
        """Plot a filled-contour 2-D slice. Requires matplotlib."""
        self._check_one_output()
        from pychebyshev._viz import _plot_2d_contour_impl
        return _plot_2d_contour_impl(
            self, ax=ax, n_points=n_points, n_levels=n_levels, fixed=fixed
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        # Loading recomputes these from the nodes. The matrices can dwarf the samples.
        if self.weights is not None:
            state["weights"] = state["diff_matrices"] = []
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        if self.weights is not None:
            self.weights, self.diff_matrices = _axis_operators(self.node_arrays)

    def save(
        self,
        path: str | os.PathLike,
        format: str = "pickle",
    ) -> None:
        """Save the built interpolant to a file.

        The original function is **not** saved — only the numerical data
        needed for evaluation. The saved file can be loaded with
        ``load()`` without access to the original function.

        Parameters
        ----------
        path : str or path-like
            Destination file path.
        format : {'pickle', 'binary'}, optional
            ``'pickle'`` (default) writes the standard Python pickle
            stream. ``'binary'``
            writes the portable ``.pcb`` format documented at
            ``docs/user-guide/binary-format.md``, which can be read by
            C and other languages.

        Raises
        ------
        RuntimeError
            If the interpolant has not been built yet.
        ValueError
            If ``format`` is not ``'pickle'`` or ``'binary'``.
        """
        if self.tensor_values is None:
            raise RuntimeError(
                "Cannot save an unbuilt ChebyshevApproximation. Call build() first."
            )

        from pychebyshev import _binary

        if format == "pickle":
            _binary.write_file(path, _binary.write_pickle, self)
        elif format == "binary":
            _binary.write_file(path, _binary.write_approx, self)
        else:
            raise ValueError(
                f"format must be 'pickle' or 'binary', got {format!r}"
            )

    @classmethod
    def load(cls, path: str | os.PathLike) -> ChebyshevApproximation:
        """Load a previously-saved interpolant from a file.

        The file format is auto-detected by inspecting the first 4 bytes:
        files beginning with the magic ``b"PCB\\x00"`` are read as the
        portable binary format; everything else is read as a
        Python pickle stream.

        Parameters
        ----------
        path : str or path-like
            Source file path.

        Returns
        -------
        ChebyshevApproximation
            The loaded interpolant. ``function`` is always ``None`` —
            re-bind it manually if you need to call ``build()`` again.

        Raises
        ------
        ValueError
            If the file is a pickle from version 0.21.1 or older.

        Notes
        -----
        Only load files you trust. A file without the binary header is
        loaded with pickle, which can run code, whatever its name ends in.
        """
        from pychebyshev import _binary
        fmt = _binary.detect_format(path)
        if fmt == "binary":
            with open(path, "rb") as f:
                return _binary.read_approx(f)
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(
                f"Expected a {cls.__name__} instance, got {type(obj).__name__}"
            )
        return obj

    @staticmethod
    def peek_format_version(filename: str) -> int:
        """Read a .pcb file's header and return its major format version
        integer. Does not deserialize the body.

        See ``docs/user-guide/binary-format.md`` for the format spec.

        Parameters
        ----------
        filename : str
            Path to a .pcb file.

        Returns
        -------
        int
            The major format version (currently 1).

        Raises
        ------
        ValueError
            If the file's first 4 bytes do not match the .pcb magic, or if
            the file is shorter than the 12-byte header.
        FileNotFoundError
            If the file does not exist.
        IOError
            If the file cannot be opened.
        """
        from pychebyshev._binary import peek_format_version
        return peek_format_version(filename)

    # ------------------------------------------------------------------
    # Pre-computed values: nodes first, values later
    # ------------------------------------------------------------------

    @staticmethod
    def nodes(
        domain: DomainLike,
        n_nodes: NodesLike,
    ) -> dict:
        """Generate Chebyshev nodes without evaluating any function.

        Use this to obtain the grid points, evaluate your function externally
        (e.g. on an HPC cluster), then pass the results to ``from_values()``.

        Parameters
        ----------
        domain : list of (float, float)
            Lower and upper bounds for each dimension.
        n_nodes : list of int
            Number of Chebyshev nodes per dimension.

        Returns
        -------
        dict
            ``'nodes_per_dim'`` : list of 1-D arrays — Chebyshev nodes for
            each dimension, sorted ascending.

            ``'full_grid'`` : 2-D array, shape ``(prod(n_nodes), num_dimensions)``
            — Cartesian product of all nodes.  Row order matches
            ``np.ndindex(*n_nodes)`` (C-order), so
            ``values.reshape(info['shape'])`` produces the correct tensor.

            ``'shape'`` : tuple of int — expected shape of the tensor
            (``== tuple(n_nodes)``).

        Examples
        --------
        >>> info = ChebyshevApproximation.nodes([[-1, 1]], [5])
        >>> info['shape']
        (5,)
        >>> info['full_grid'].shape
        (5, 1)
        """
        domain, n_nodes = _own_grid(domain, n_nodes)
        from pychebyshev._extrude_slice import _make_nodes_for_dim

        nodes_per_dim = [
            _make_nodes_for_dim(lo, hi, n) for (lo, hi), n in zip(domain, n_nodes, strict=True)
        ]

        full_grid = _grid_points(nodes_per_dim)

        return {
            "nodes_per_dim": nodes_per_dim,
            "full_grid": full_grid,
            "shape": tuple(n_nodes),
        }

    @classmethod
    def get_optimal_n1(
        cls,
        function: Callable,
        domain_1d: Sequence[float],
        error_threshold: float,
        max_n: int = 64,
    ) -> int:
        """Smallest N such that a 1-D Chebyshev build hits ``error_threshold``.

        Useful as a capacity estimate before committing to a full
        multi-dimensional build. Internally runs the same doubling
        loop as ``__init__(error_threshold=...)`` on a 1-D interpolant.

        Parameters
        ----------
        function : callable
            Signature ``f(point) -> float`` where ``point`` is a list of length 1.
        domain_1d : tuple or list
            ``(lo, hi)`` bounds.
        error_threshold : float
            Target supremum-norm error.
        max_n : int, optional
            Cap on the returned N. Default is 64. If the doubling loop
            cannot achieve ``error_threshold`` within this cap, a
            ``RuntimeWarning`` is emitted and ``max_n`` is returned.

        Returns
        -------
        int
            Resolved N on dimension 0.
        """
        lo, hi = domain_1d
        cheb = cls(
            function, [[lo, hi]], error_threshold=error_threshold, max_n=max_n
        )
        # Called directly so that the max_n warning points at the caller's line.
        cheb._build_with_threshold(verbose=False)
        return int(cheb.n_nodes[0])

    @classmethod
    def from_values(
        cls,
        values: ArrayLike,
        domain: DomainLike,
        *,
        max_derivative_order: int = 2,
    ) -> ChebyshevApproximation:
        """Create an interpolant from pre-computed function values.

        The resulting object is fully functional: evaluation, derivatives,
        integration, rootfinding, algebra, extrusion/slicing, and
        serialization all work exactly as if ``build()`` had been called.

        Parameters
        ----------
        values : array_like
            Function values on the Chebyshev grid, with one axis per
            dimension.  The shape gives the node counts.  Entry ``values[i0, i1, ...]``
            corresponds to the function evaluated at
            ``(nodes[0][i0], nodes[1][i1], ...)``, where ``nodes`` are the
            arrays returned by ``nodes()``. For a function with m outputs, add
            a last axis of length m.
        domain : list of (float, float)
            Lower and upper bounds for each dimension.
        max_derivative_order : int, optional
            Maximum derivative order (default 2).

        Returns
        -------
        ChebyshevApproximation
            A fully built interpolant with ``function=None``.

        Raises
        ------
        ValueError
            If *values* has fewer axes than *domain* has dimensions, or more than
            one extra, or contains NaN or Inf.

        Examples
        --------
        >>> import math
        >>> info = ChebyshevApproximation.nodes([[0, 3.15]], [20])
        >>> vals = np.sin(info['full_grid'][:, 0]).reshape(info['shape'])
        >>> cheb = ChebyshevApproximation.from_values(vals, [[0, 3.15]])
        >>> abs(cheb.eval([1.0]) - math.sin(1.0)) < 1e-10
        True
        """
        values, domain, n_nodes = _own_values(values, domain, max_output_axes=1)

        # --- build the object without calling __init__ ---
        from pychebyshev._extrude_slice import _make_nodes_for_dim

        obj = object.__new__(cls)
        obj.function = None
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj.max_derivative_order = max_derivative_order

        # Chebyshev nodes
        obj.node_arrays = [
            _make_nodes_for_dim(lo, hi, n) for (lo, hi), n in zip(domain, n_nodes, strict=True)
        ]
        obj.tensor_values = values
        obj.weights, obj.diff_matrices = _axis_operators(obj.node_arrays)

        obj.build_time = 0.0
        obj.n_evaluations = 0
        obj._cached_error_estimate = None
        obj.special_points = None
        obj.n_workers = None

        return obj

    @classmethod
    def from_samples(
        cls,
        points: ArrayLike,
        values: ArrayLike,
        domain: DomainLike,
        degree: int,
        *,
        max_derivative_order: int = 2,
    ) -> ChebyshevApproximation:
        """Fit a model to existing results at scattered points.

        This is a least-squares fit of a polynomial of total degree *degree*.
        It does not pass through the samples, so it smooths noise. Use
        ``from_values()`` if you can choose the points.

        The model is only reliable where there are samples. Correlated inputs
        leave parts of the domain empty. There the model can be very wrong,
        and so can ``integrate()``, ``sobol_indices()`` and the extrema, which
        use the whole domain. Fit without some of the samples and compare the
        model with them to measure the error near the data. That check cannot
        see the empty parts, and ``error_estimate()`` does not measure the
        error of the fit.

        Parameters
        ----------
        points : array_like
            One row per sample and one column per dimension.
        values : array_like
            One result per row of *points*.
        domain : list of (float, float)
            Lower and upper bounds for each dimension. All samples must be inside.
        degree : int
            Highest total degree. In d dimensions the fit has
            ``math.comb(degree + d, d)`` terms. Use at least three times as many
            samples. The model stores ``(degree + 1)**d`` values, so this is practical
            up to about 10 inputs.
        max_derivative_order : int, optional
            Maximum derivative order (default 2).

        Returns
        -------
        ChebyshevApproximation
            A fully built model with ``function=None``.

        Raises
        ------
        ValueError
            If a sample is outside the domain or not finite, or if the samples
            do not determine every term.

        Warns
        -----
        RuntimeWarning
            If the condition number of the fit is above 500. The samples are
            then too few or leave parts of the domain empty. Weaker correlation
            still makes the fit worse there without a warning.

        Examples
        --------
        >>> points = np.random.default_rng(0).uniform(-1, 1, (100, 2))
        >>> values = points[:, 0] ** 2 * points[:, 1]
        >>> cheb = ChebyshevApproximation.from_samples(
        ...     points, values, [[-1, 1], [-1, 1]], degree=3)
        >>> round(cheb.eval([0.5, 0.8]), 10)
        0.2
        """
        domain, _ = _own_grid(domain, None)
        points = _validate_points(points, domain)
        values = np.asarray(values, dtype=float)
        if values.shape != (len(points),):
            raise ValueError(f"values has shape {values.shape}, expected ({len(points)},)")
        if not np.isfinite(values).all():
            raise ValueError("values contains NaN or Inf")

        shape = (degree + 1,) * len(domain)
        powers = np.indices(shape).reshape(len(domain), -1)
        powers = powers[:, powers.sum(axis=0) <= degree]
        basis = np.ones((len(points), powers.shape[1]))
        for x, (lo, hi), power in zip(points.T, domain, powers, strict=True):
            basis *= chebvander((2 * x - lo - hi) / (hi - lo), degree)[:, power]

        fitted, _, rank, singular = np.linalg.lstsq(basis, values, rcond=None)
        if rank < len(fitted):
            raise ValueError(
                f"{len(points)} samples determine only {rank} of the {len(fitted)} terms of "
                f"degree {degree}. Use a lower degree or samples that are more spread out"
            )
        condition = singular[0] / singular[-1]
        # Uniform samples, three or more per term, mostly stay below this. It is a rule of thumb.
        if condition > 500:
            warnings.warn(
                f"The samples are too few or leave parts of the domain empty (condition number "
                f"{condition:.2g}). The model can be very wrong away from them. Use a lower "
                f"degree, a smaller domain or more samples",
                RuntimeWarning,
                stacklevel=2,
            )

        tensor = np.zeros(shape)
        tensor[tuple(powers)] = fitted
        for _ in domain:  # chebval takes the first axis and puts the nodes last
            tensor = chebval(chebpts1(degree + 1), tensor)
        return cls.from_values(tensor, domain, max_derivative_order=max_derivative_order)

    # ------------------------------------------------------------------
    # Internal factory for arithmetic operators
    # ------------------------------------------------------------------

    @classmethod
    def _from_grid(cls, source, tensor_values):
        """Create a new instance sharing grid data from *source* with new *tensor_values*.

        Internal factory for arithmetic operators. The result is already 'built'
        (tensor_values is set) but has function=None and build_time=0.0.
        """
        obj = object.__new__(cls)
        obj.function = None
        obj.domain = [list(bounds) for bounds in source.domain]
        obj.n_nodes = list(source.n_nodes)
        obj.max_derivative_order = source.max_derivative_order
        obj.node_arrays = source.node_arrays          # list of 1-D arrays -- shared, not copied
        obj.weights = source.weights      # list of 1-D arrays -- shared
        obj.diff_matrices = source.diff_matrices  # shared
        obj.tensor_values = tensor_values
        obj.build_time = 0.0
        obj.n_evaluations = 0
        obj._cached_error_estimate = None
        obj.special_points = None
        obj.n_workers = None
        return obj

    # ------------------------------------------------------------------
    # Extrusion and slicing
    # ------------------------------------------------------------------

    def extrude(self, params):
        """Add new dimensions where the function is constant.

        The extruded interpolant evaluates identically to the original
        regardless of the new coordinate(s), because Chebyshev basis
        functions form a partition of unity: the barycentric weights
        sum to 1, so replicating tensor values along a new axis
        produces the same result for any coordinate in the new domain.

        Parameters
        ----------
        params : tuple or list of tuples
            Single ``(dim_index, (lo, hi), n_nodes)`` or a list of such
            tuples.  ``dim_index`` is the position in the **output** space
            (0-indexed).  ``n_nodes`` must be >= 2 and ``lo < hi``.

        Returns
        -------
        ChebyshevApproximation
            A new, higher-dimensional interpolant (already built).
            The result has ``function=None`` and ``build_time=0.0``.

        Raises
        ------
        RuntimeError
            If the interpolant has not been built yet.
        TypeError
            If ``dim_index`` is not an integer.
        ValueError
            If ``dim_index`` is out of range, duplicated, ``lo >= hi``,
            or ``n_nodes < 2``.
        """
        self._check_built()

        from pychebyshev._extrude_slice import (
            _extrude_tensor,
            _make_nodes_for_dim,
            _normalize_extrusion_params,
        )

        sorted_params = _normalize_extrusion_params(params, self.num_dimensions)

        tensor = self.tensor_values.copy()
        nodes = list(self.node_arrays)
        weights = list(self.weights)
        diff_matrices = list(self.diff_matrices)
        domain = [list(b) for b in self.domain]
        n_nodes = list(self.n_nodes)

        for dim_idx, (lo, hi), n in sorted_params:
            tensor = _extrude_tensor(tensor, dim_idx, n)
            new_nodes = _make_nodes_for_dim(lo, hi, n)
            new_weights = _root_weights(new_nodes)
            new_diff_mat = compute_differentiation_matrix(new_nodes, new_weights)
            nodes.insert(dim_idx, new_nodes)
            weights.insert(dim_idx, new_weights)
            diff_matrices.insert(dim_idx, new_diff_mat)
            domain.insert(dim_idx, [lo, hi])
            n_nodes.insert(dim_idx, n)

        obj = object.__new__(ChebyshevApproximation)
        obj.function = None
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj.max_derivative_order = self.max_derivative_order
        obj.node_arrays = nodes
        obj.weights = weights
        obj.diff_matrices = diff_matrices
        obj.tensor_values = tensor
        obj.build_time = 0.0
        obj.n_evaluations = 0
        obj.special_points = None
        obj.n_workers = None
        obj._cached_error_estimate = None
        return obj

    def slice(self, *params):
        """Fix one or more dimensions at given values, reducing dimensionality.

        Contracts the tensor along each sliced dimension using the
        barycentric interpolation formula: for each sliced axis the
        normalized weight vector ``w_i / (x - x_i) / sum(w_j / (x - x_j))``
        is contracted with the tensor via ``np.tensordot``.  When the
        slice value coincides with a Chebyshev node, the
        contraction reduces to an exact ``np.take`` (fast path).

        Parameters
        ----------
        *params
            A dimension and a value, ``slice(0, 0.5)``, one such pair, or a list
            of pairs. Each value must lie within the domain of its dimension.

        Returns
        -------
        ChebyshevApproximation
            A new, lower-dimensional interpolant (already built).
            The result has ``function=None`` and ``build_time=0.0``.

        Raises
        ------
        RuntimeError
            If the interpolant has not been built yet.
        TypeError
            If ``dim_index`` is not an integer.
        ValueError
            If a slice value is outside the domain, if slicing all
            dimensions, or if ``dim_index`` is out of range or duplicated.
        """
        self._check_built()

        from pychebyshev._extrude_slice import (
            _normalize_slicing_params,
            _slice_tensor,
        )

        sorted_params = _normalize_slicing_params(params, self.num_dimensions)

        # Validate values within domain
        for dim_idx, value in sorted_params:
            lo, hi = self.domain[dim_idx]
            if not lo <= value <= hi:
                raise ValueError(
                    f"Slice value {value} for dim {dim_idx} is outside "
                    f"domain [{lo}, {hi}]"
                )

        tensor = self.tensor_values.copy()
        nodes = list(self.node_arrays)
        weights = list(self.weights)
        diff_matrices = list(self.diff_matrices)
        domain = [list(b) for b in self.domain]
        n_nodes = list(self.n_nodes)

        for dim_idx, value in sorted_params:  # descending order
            tensor = _slice_tensor(tensor, dim_idx, nodes[dim_idx], weights[dim_idx], value)
            del nodes[dim_idx]
            del weights[dim_idx]
            del diff_matrices[dim_idx]
            del domain[dim_idx]
            del n_nodes[dim_idx]

        obj = object.__new__(ChebyshevApproximation)
        obj.function = None
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj.max_derivative_order = self.max_derivative_order
        obj.node_arrays = nodes
        obj.weights = weights
        obj.diff_matrices = diff_matrices
        obj.tensor_values = tensor
        obj.build_time = 0.0
        obj.n_evaluations = 0
        obj.special_points = None
        obj.n_workers = None
        obj._cached_error_estimate = None
        return obj

    # ------------------------------------------------------------------
    # Calculus: integration, roots, optimization
    # ------------------------------------------------------------------

    def integrate(self, dims=None, bounds=None):
        """Integrate the interpolant over one or more dimensions.

        Uses Fejér-1 quadrature weights (Waldvogel 2006) at Chebyshev
        Type I nodes, computed in O(n log n) via DCT-III.  For multi-D
        tensors, each dimension is contracted via ``np.tensordot``.

        Parameters
        ----------
        dims : int, list of int, or None
            Dimensions to integrate out, each once and not all of them.
            Without them, the result is the integral over all dimensions, a number.
        bounds : tuple, list of tuple/None, or None
            Sub-interval bounds for integration.  ``None`` (default)
            integrates over the full domain of each dimension.  A single
            tuple ``(lo, hi)`` applies to a single *dims* entry.  A list
            of tuples/``None`` provides per-dimension bounds with
            positional correspondence to *dims*, or to every dimension
            without *dims*.

        Returns
        -------
        float, ndarray or ChebyshevApproximation
            A number without *dims*, or one per output; otherwise a lower-dimensional interpolant.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If any dimension index is out of range or repeated, if *dims* holds every
            dimension, or if bounds are outside the domain.

        References
        ----------
        Waldvogel (2006), "Fast Construction of the Fejér and
        Clenshaw–Curtis Quadrature Rules", BIT Numer. Math. 46(1):195–202.
        """
        self._check_built()

        from pychebyshev._calculus import (
            _integration_dims,
            _normalize_bounds,
            _quadrature_weights,
        )

        # Normalize dims
        dims = _integration_dims(dims, self.num_dimensions)

        for d in dims:
            if d < 0 or d >= self.num_dimensions:
                raise ValueError(
                    f"dim {d} out of range [0, {self.num_dimensions - 1}]"
                )

        per_dim_bounds = _normalize_bounds(dims, bounds, self.domain)
        dim_to_idx = {d: i for i, d in enumerate(dims)}

        tensor = self.tensor_values.copy()
        nodes = list(self.node_arrays)
        wts = list(self.weights)
        diff_matrices = list(self.diff_matrices)
        domain = [list(b) for b in self.domain]
        n_nodes = list(self.n_nodes)

        # Process dimensions in descending order to avoid index shift
        for d in sorted(dims, reverse=True):
            quad_w = _quadrature_weights(nodes[d], domain[d], per_dim_bounds[dim_to_idx[d]])
            tensor = np.tensordot(tensor, quad_w, axes=([d], [0]))
            del nodes[d]
            del wts[d]
            del diff_matrices[d]
            del domain[d]
            del n_nodes[d]

        if not domain:
            return tensor if self._output_shape else float(tensor)

        obj = object.__new__(ChebyshevApproximation)
        obj.function = None
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj.max_derivative_order = self.max_derivative_order
        obj.node_arrays = nodes
        obj.weights = wts
        obj.diff_matrices = diff_matrices
        obj.tensor_values = tensor
        obj.build_time = 0.0
        obj.n_evaluations = 0
        obj.special_points = None
        obj.n_workers = None
        obj._cached_error_estimate = None
        return obj

    def roots(self, dim=None, fixed=None):
        """Find the roots of the interpolant along a specified dimension.

        Roots where the function touches zero without crossing it can be missed.

        Uses the colleague matrix eigenvalue method (Good 1961) via
        ``numpy.polynomial.chebyshev.chebroots``.  For multi-D interpolants,
        all dimensions except the target must be fixed at specific values
        (the interpolant is sliced to 1-D first).

        Parameters
        ----------
        dim : int or None
            Dimension along which to find roots.  For 1-D interpolants,
            defaults to 0.
        fixed : dict or None
            For multi-D interpolants, a dict ``{dim_index: value}`` for
            **all** dimensions except *dim*.

        Returns
        -------
        ndarray
            Sorted array of root locations in the physical domain.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If *dim* / *fixed* validation fails or values are out of domain.

        References
        ----------
        Good (1961), "The colleague matrix", Quarterly J. Math. 12(1):61–68.
        Trefethen (2013), "Approximation Theory and Approximation Practice",
        SIAM, Chapter 18.
        """
        self._check_one_output()

        from pychebyshev._calculus import _roots_1d, _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        # Slice to 1D
        if slice_params:
            sliced = self.slice(slice_params)
        else:
            sliced = self

        return _roots_1d(sliced.tensor_values, sliced.domain[0])

    def minimize(self, dim=None, fixed=None):
        """Find the minimum value of the interpolant along a dimension.

        Computes derivative roots to locate critical points, then
        evaluates the interpolant at all critical points and domain
        endpoints.

        Parameters
        ----------
        dim : int or None
            Dimension along which to minimize.  Defaults to 0 for 1-D.
        fixed : dict or None
            For multi-D, dict ``{dim_index: value}`` for all other dims.

        Returns
        -------
        (value, location) : (float, float)
            The minimum value and its coordinate in the target dimension.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If *dim* / *fixed* validation fails.

        References
        ----------
        Trefethen (2013), "Approximation Theory and Approximation Practice",
        SIAM, Chapter 18.
        """
        self._check_one_output()

        from pychebyshev._calculus import _optimize_1d, _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        if slice_params:
            sliced = self.slice(slice_params)
        else:
            sliced = self

        return _optimize_1d(
            sliced.tensor_values, sliced.node_arrays[0], sliced.weights[0],
            sliced.diff_matrices[0], sliced.domain[0], mode="min",
        )

    def maximize(self, dim=None, fixed=None):
        """Find the maximum value of the interpolant along a dimension.

        Computes derivative roots to locate critical points, then
        evaluates the interpolant at all critical points and domain
        endpoints.

        Parameters
        ----------
        dim : int or None
            Dimension along which to maximize.  Defaults to 0 for 1-D.
        fixed : dict or None
            For multi-D, dict ``{dim_index: value}`` for all other dims.

        Returns
        -------
        (value, location) : (float, float)
            The maximum value and its coordinate in the target dimension.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If *dim* / *fixed* validation fails.

        References
        ----------
        Trefethen (2013), "Approximation Theory and Approximation Practice",
        SIAM, Chapter 18.
        """
        self._check_one_output()

        from pychebyshev._calculus import _optimize_1d, _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        if slice_params:
            sliced = self.slice(slice_params)
        else:
            sliced = self

        return _optimize_1d(
            sliced.tensor_values, sliced.node_arrays[0], sliced.weights[0],
            sliced.diff_matrices[0], sliced.domain[0], mode="max",
        )

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __add__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        from pychebyshev._algebra import _check_compatible
        _check_compatible(self, other)
        return ChebyshevApproximation._from_grid(
            self, self.tensor_values + other.tensor_values
        )

    def __sub__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        from pychebyshev._algebra import _check_compatible
        _check_compatible(self, other)
        return ChebyshevApproximation._from_grid(
            self, self.tensor_values - other.tensor_values
        )

    def __mul__(self, scalar):
        from pychebyshev._algebra import _is_scalar
        if not _is_scalar(scalar):
            return NotImplemented
        if self.tensor_values is None:
            raise RuntimeError("Call build() before scaling an approximation.")
        return ChebyshevApproximation._from_grid(
            self, self.tensor_values * float(scalar)
        )

    def __rmul__(self, scalar):
        return self.__mul__(scalar)

    def __truediv__(self, scalar):
        from pychebyshev._algebra import _is_scalar
        if not _is_scalar(scalar):
            return NotImplemented
        return self.__mul__(1.0 / float(scalar))

    def __neg__(self):
        return self.__mul__(-1.0)

    def __iadd__(self, other):
        from pychebyshev._algebra import _check_compatible
        _check_compatible(self, other)
        self.tensor_values = self.tensor_values + other.tensor_values
        self._cached_error_estimate = None
        return self

    def __isub__(self, other):
        from pychebyshev._algebra import _check_compatible
        _check_compatible(self, other)
        self.tensor_values = self.tensor_values - other.tensor_values
        self._cached_error_estimate = None
        return self

    def __imul__(self, scalar):
        from pychebyshev._algebra import _is_scalar
        if not _is_scalar(scalar):
            return NotImplemented
        if self.tensor_values is None:
            raise RuntimeError("Call build() before scaling an approximation.")
        self.tensor_values = self.tensor_values * float(scalar)
        self._cached_error_estimate = None
        return self

    def __itruediv__(self, scalar):
        from pychebyshev._algebra import _is_scalar
        if not _is_scalar(scalar):
            return NotImplemented
        return self.__imul__(1.0 / float(scalar))

    # ------------------------------------------------------------------
    # Printing
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        built = self.tensor_values is not None
        return (
            f"ChebyshevApproximation("
            f"dims={self.num_dimensions}, "
            f"nodes={self.n_nodes}, "
            f"built={built})"
        )

    def __str__(self) -> str:
        has_none = any(n is None for n in self.n_nodes)
        if has_none:
            # Auto-N mode, not yet resolved: avoid np.prod([None]) TypeError
            total_nodes_str = "auto"
        else:
            total_nodes_str = f"{math.prod(map(int, self.n_nodes)):,}"
        status = "built" if self.built else "not built"

        # Truncate display for high-dimensional objects (>6 dims)
        max_display = 6
        if self.num_dimensions > max_display:
            nodes_str = (
                "[" + ", ".join(str(n) for n in self.n_nodes[:max_display])
                + ", ...]"
            )
            domain_str = (
                " x ".join(
                    f"[{lo}, {hi}]"
                    for lo, hi in self.domain[:max_display]
                )
                + " x ..."
            )
        else:
            nodes_str = str(self.n_nodes)
            domain_str = " x ".join(
                f"[{lo}, {hi}]" for lo, hi in self.domain
            )

        lines = [
            self._heading(f"{self.num_dimensions}D, {status}"),
            f"  Nodes:       {nodes_str} ({total_nodes_str} total)",
            f"  Domain:      {domain_str}",
        ]

        if self.built:
            lines.append(
                f"  Build:       {self.build_time:.3f}s, "
                f"{self.n_evaluations:,} evaluations"
            )
            if self._output_shape:
                lines.append(f"  Outputs:     {self._output_shape[0]}")
            lines.append(f"  Error est:   {self.error_estimate():.2e}")

        lines.append(
            f"  Derivatives: up to order {self.max_derivative_order}"
        )

        return "\n".join(lines)
