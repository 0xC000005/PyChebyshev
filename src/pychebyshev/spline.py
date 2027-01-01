"""Piecewise Chebyshev interpolation (Chebyshev Splines).

Implements the Chebyshev Spline technique from Section 3.8 of Ruiz & Zeron
(2021), "Machine Learning for Risk Calculations". Partitions the domain at
user-specified knots and builds an independent Chebyshev interpolant on each
sub-interval.  This eliminates the Gibbs phenomenon near discontinuities or
kinks, restoring spectral (exponential) convergence on every piece.

References
----------
- Ruiz & Zeron (2021), "Machine Learning for Risk Calculations",
  Wiley Finance, Section 3.8: Chebyshev Splines
"""

from __future__ import annotations

import itertools
import math
import os
import pickle
import time
import warnings
from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from pychebyshev._extrude_slice import _make_nodes_for_dim
from pychebyshev._progress import _maybe_progress
from pychebyshev._types import (
    AutoNodesLike,
    DomainLike,
    KnotsLike,
    NodesLike,
    PointLike,
)
from pychebyshev.barycentric import (
    ChebyshevApproximation,
    _check_orders,
    _check_point,
    _check_points,
    _own_grid,
    _resample,
    _validate_counts,
    _validate_length,
    _validate_refinement,
)


def _is_nested_n_nodes(n_nodes: list) -> bool:
    """Return True if n_nodes is in nested (per-sub-interval) form."""
    return any(isinstance(x, (list, tuple)) for x in n_nodes)


def _own_knots(domain, knots):
    """Copy the knots after checking them, and return the intervals they make."""
    knots = [list(k) for k in knots]
    _validate_length("knots", knots, len(domain))
    intervals = []
    for d, ((lo, hi), inner) in enumerate(zip(domain, knots, strict=True)):
        for k in inner:
            if not (lo < k < hi):
                raise ValueError(
                    f"Knot {k} for dimension {d} is not strictly inside domain [{lo}, {hi}]"
                )
        if inner != sorted(inner):
            raise ValueError(f"Knots for dimension {d} must be sorted, got {inner}")
        if len(inner) != len(set(inner)):
            raise ValueError(f"Knots for dimension {d} contain duplicates: {inner}")
        intervals.append(list(itertools.pairwise([lo, *inner, hi])))
    return knots, intervals


def _has_auto(n_nodes) -> bool:
    """Return True if any node count, flat or nested, is left to the build."""
    return any(None in n if isinstance(n, list) else n is None for n in n_nodes)


_SPREAD = 1.32471795724474602596  # Plastic number, for an even spread of scan lines.


def _sample_line(function, data, at, dim, xs):
    """Evaluate ``function`` at ``at`` with coordinate ``dim`` replaced by each of ``xs``."""
    ys = np.array([float(function([*at[:dim], float(x), *at[dim + 1:]], data)) for x in xs])
    if not np.isfinite(ys).all():
        raise ValueError(
            f"function returned non-finite values during scan on dim {dim}; "
            "auto_knots requires a finite-valued function over the entire domain"
        )
    return ys


def _second_difference(xs, ys):
    """Absolute second differences, with anything explained by rounding set to zero."""
    bend = np.abs(np.diff(ys, n=2))
    if len(bend) == 0:
        return bend
    slope = np.abs(np.diff(ys)).max() / (xs[1] - xs[0])
    noise = np.abs(ys).max() + np.abs(xs).max() * slope
    bend[bend <= 16 * np.finfo(float).eps * noise] = 0.0
    return bend


def _locate_kink(along, lo, hi):
    """Narrow [lo, hi] around the largest second difference, at most until rounding hides it."""
    for _ in range(20):  # Each step leaves a quarter of the interval.
        xs = np.linspace(lo, hi, 9)
        if not (np.diff(xs) > 0).all():
            break
        bend = _second_difference(xs, along(xs))
        if bend.max() == 0:
            break
        i = int(bend.argmax())
        lo, hi = xs[i], xs[i + 2]
    return float(lo + (hi - lo) / 2)


def _sum_pieces(pieces):
    """Add pieces on one interval, first moving them to the largest grid among them."""
    counts = [max(n) for n in zip(*(p.n_nodes for p in pieces), strict=True)]
    total = 0.0
    for piece in pieces:
        values = piece.tensor_values
        for axis, n in enumerate(counts):
            if n != piece.n_nodes[axis]:
                xs = _make_nodes_for_dim(*piece.domain[axis], n)
                values = _resample(values, axis, xs, piece.nodes[axis], piece.weights[axis])
        total = total + values
    return ChebyshevApproximation.from_values(
        total, len(counts), pieces[0].domain, counts, pieces[0].max_derivative_order
    )


class ChebyshevSpline:
    """Piecewise Chebyshev interpolation with user-specified knots.

    Partitions the domain into sub-intervals at interior knots and builds
    an independent ``ChebyshevApproximation`` on each piece.  Query
    points are routed to the appropriate piece for evaluation.

    This is the correct approach when the target function has known
    singularities (kinks, discontinuities) at specific locations: place
    knots at those locations so that each piece is smooth, restoring
    spectral convergence.

    Parameters
    ----------
    function : callable
        Function to approximate.  Signature: ``f(point, data) -> float``
        where ``point`` is a list of floats and ``data`` is arbitrary
        additional data (can be None).
    num_dimensions : int
        Number of input dimensions.
    domain : list of (float, float)
        Bounds [lo, hi] for each dimension.
    n_nodes : list, optional
        Number of Chebyshev nodes per dimension.  Accepts two shapes:

        * **Flat form** ``List[int | None]`` — one N per dim, applied to
          every piece.  Example: ``[11, 13]`` on a 2D spline uses 11 nodes
          per piece along dim 0 and 13 per piece along dim 1.
        * **Nested form (v0.12+)** ``List[List[int | None]]`` — per-piece
          Ns along each dim.  Inner length must equal ``len(knots[d]) + 1``.
          Example on a 2D spline with ``knots=[[0.0], []]``:
          ``[[11, 13], [15]]`` gives piece-0-along-dim-0 eleven nodes,
          piece-1-along-dim-0 thirteen nodes, and the single dim-1 piece
          fifteen nodes.

        When any dim is nested, all dims must be (no mixing).  Entries may
        be ``None`` when ``error_threshold`` is set, signalling auto-N mode
        for that (dim, piece).  If ``n_nodes`` is omitted entirely,
        ``error_threshold`` must be provided.  Default is ``None``.
    knots : list of list of float, optional
        Interior knots for each dimension.  Each sub-list must be sorted
        and every knot must lie strictly inside the corresponding domain
        interval.  Use an empty list ``[]`` for dimensions with no knots.
        If omitted or ``None``, defaults to
        ``[[] for _ in range(num_dimensions)]`` (single piece per dim,
        no knots).  Useful in combination with ``error_threshold`` for
        a flat spline with auto-N.
    max_derivative_order : int, optional
        Maximum derivative order to pre-compute (default 2).
    error_threshold : float, optional
        When set, enables error-driven auto-N construction on every
        piece: each piece is built with this threshold, so pieces near
        kinks may refine to higher N than smooth pieces.  Default is
        ``None``.
    max_n : int, optional
        Upper cap on per-dimension node count passed through to each
        piece's doubling loop.  Default is 64.

    Examples
    --------
    >>> import math
    >>> def f(x, _):
    ...     return abs(x[0])
    >>> sp = ChebyshevSpline(f, 1, [[-1, 1]], [15], [[0.0]])
    >>> sp.build(verbose=False)
    >>> round(sp.eval([0.5], [0]), 10)
    0.5
    >>> round(sp.eval([-0.3], [0]), 10)
    0.3
    """

    # Defaults for derived models, which are created without __init__.
    error_threshold: float | None = None
    max_n: int = 64

    def __init__(
        self,
        function: Callable,
        num_dimensions: int,
        domain: DomainLike,
        n_nodes: AutoNodesLike | None = None,
        knots: KnotsLike | None = None,
        max_derivative_order: int = 2,
        error_threshold: float | None = None,
        max_n: int = 64,
        additional_data: object = None,
        *,
        defer_build: bool = False,
        n_workers: int | None = None,
    ):
        self.function = function
        self.num_dimensions = num_dimensions
        self.domain, n_nodes = _own_grid(num_dimensions, domain, n_nodes)
        _validate_refinement(error_threshold, max_n)
        self.error_threshold = error_threshold
        self.max_n = max_n
        from pychebyshev._parallel import _normalize_n_workers
        self.n_workers = _normalize_n_workers(n_workers)

        # Normalize n_nodes — None means "auto this dim" (mirrors
        # ChebyshevApproximation.__init__).
        if n_nodes is None:
            if error_threshold is None:
                raise ValueError(
                    "Must provide either n_nodes (explicit) or error_threshold "
                    "(auto-N). Got neither."
                )
            n_nodes = [None] * num_dimensions
        elif any(n is None for n in n_nodes) and error_threshold is None:
            raise ValueError(
                "None entries in n_nodes require error_threshold to be set "
                "(auto-N mode)."
            )

        # Detect and validate nested form (v0.12): List[List[int | None]]
        self._n_nodes_nested = _is_nested_n_nodes(n_nodes)
        if self._n_nodes_nested:
            if not all(isinstance(x, (list, tuple)) for x in n_nodes):
                raise ValueError(
                    "n_nodes must be fully nested (all dims as lists) when any "
                    "dim is nested; got mixed form"
                )

            for counts in n_nodes:
                _validate_counts(counts)
        else:
            _validate_counts(n_nodes)

        self.n_nodes = n_nodes
        if knots is None:
            knots = [[] for _ in range(num_dimensions)]
        self.knots, intervals = _own_knots(self.domain, knots)
        self.max_derivative_order = max_derivative_order
        self.additional_data = additional_data
        self._derivative_id_registry: dict[tuple[int, ...], int] = {}
        self._derivative_id_to_orders: list[tuple[int, ...]] = []
        self.descriptor: str = ""

        # _intervals[d] = [(lo, k1), (k1, k2), ..., (kn, hi)]
        self._intervals = intervals

        # Shape: per-dimension piece counts
        self._shape = tuple(len(intervals) for intervals in self._intervals)

        # Nested-form length validation (v0.12)
        if self._n_nodes_nested:
            for d in range(num_dimensions):
                expected = self._shape[d]
                got = len(n_nodes[d])
                if got != expected:
                    raise ValueError(
                        f"n_nodes[{d}] must have {expected} entries "
                        f"(one per sub-interval); got {got}"
                    )
                if any(x is None for x in n_nodes[d]) and error_threshold is None:
                    raise ValueError(
                        "None entries in nested n_nodes require error_threshold "
                        "to be set (auto-N mode)."
                    )

        # Flat storage for pieces
        self._pieces: list[ChebyshevApproximation | None] = (
            [None] * math.prod(map(int, self._shape))
        )
        self._built = False
        self._build_time = 0.0
        self._cached_error_estimate: float | None = None

        # Deferred-build path: create empty per-piece Approximations with grid
        # metadata only, no function evaluation.
        if defer_build:
            if function is not None:
                raise ValueError(
                    "defer_build=True requires function=None (the deferred-construction "
                    "workflow expects values to be supplied via "
                    "set_original_function_values() later)"
                )
            # Build each piece as a deferred ChebyshevApproximation
            import itertools as _itertools
            for flat_idx, multi_idx in enumerate(
                _itertools.product(*[range(s) for s in self._shape])
            ):
                sub_domain = [
                    list(self._intervals[d][multi_idx[d]])
                    for d in range(self.num_dimensions)
                ]
                if self._n_nodes_nested:
                    piece_n_nodes = [
                        self.n_nodes[d][multi_idx[d]]
                        for d in range(self.num_dimensions)
                    ]
                else:
                    piece_n_nodes = list(self.n_nodes)
                piece = ChebyshevApproximation(
                    None,
                    self.num_dimensions,
                    sub_domain,
                    piece_n_nodes,
                    max_derivative_order=self.max_derivative_order,
                    additional_data=self.additional_data,
                    defer_build=True,
                    n_workers=self.n_workers,
                )
                self._pieces[flat_idx] = piece

    def set_original_function_values(self, per_piece_values) -> None:
        """Populate each piece's tensor in place.

        Pairs with ``defer_build=True`` ctor: once you have per-piece function
        values (e.g., computed externally), call this to complete construction.
        After this call the spline is fully evaluable.

        Parameters
        ----------
        per_piece_values : list of array_like
            One array per piece in C-order (matching the ``_pieces`` list).
            Each array must have the correct shape for its piece.

        Raises
        ------
        RuntimeError
            If any piece is already constructed, or if the spline is in an
            invalid state.
        ValueError
            On length mismatch or per-piece shape mismatch.
        """
        if len(per_piece_values) != len(self._pieces):
            raise ValueError(
                f"expected {len(self._pieces)} piece tensors, "
                f"got {len(per_piece_values)}"
            )
        # PRE-VALIDATE all per-piece arrays before mutating any piece.
        # This ensures atomicity: either all pieces get filled, or none do.
        validated = []
        for i, (piece, vals) in enumerate(zip(self._pieces, per_piece_values)):
            if piece is None:
                raise RuntimeError(f"piece {i} is None — invalid state")
            if piece.tensor_values is not None:
                raise RuntimeError(
                    f"piece {i} is already constructed; "
                    "set_original_function_values() is for defer_build=True splines"
                )
            arr = np.array(vals, dtype=np.float64)
            expected_shape = tuple(piece.n_nodes)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"piece {i}: values shape {arr.shape} does not match "
                    f"expected {expected_shape}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"piece {i}: values contains NaN or Inf (must be finite)"
                )
            validated.append(arr)
        # Now safe to mutate — all validation passed.
        for piece, arr in zip(self._pieces, validated):
            piece.tensor_values = arr
            piece.function = None
        self._built = True
        self.function = None

    def build(self, verbose: bool | int = True) -> None:
        """Build all pieces by evaluating the function on each sub-domain.

        Each piece is an independent ``ChebyshevApproximation`` built
        on the Cartesian product of per-dimension sub-intervals.

        Parameters
        ----------
        verbose : bool or int, optional
            If True or 1, print build progress. If 2, also show a tqdm
            progress bar (requires ``pychebyshev[viz]``). Default is True.
        """
        if self.function is None:
            raise RuntimeError(
                "Cannot build: no function assigned. "
                "This object was created via from_values() or load()."
            )
        start = time.time()
        total_pieces = math.prod(map(int, self._shape))

        if verbose:
            # Per-piece eval count is unknown up-front in auto-N mode;
            # fall back to "auto" rather than crashing on None entries.
            if _has_auto(self.n_nodes):
                print(
                    f"Building {self.num_dimensions}D Chebyshev Spline "
                    f"({total_pieces} pieces, auto-N per piece "
                    f"with error_threshold={self.error_threshold:.2e})..."
                )
            else:
                total_evals = self.total_build_evals
                print(
                    f"Building {self.num_dimensions}D Chebyshev Spline "
                    f"({total_pieces} pieces, "
                    f"{total_evals:,} total evaluations)..."
                )

        pieces = []
        piece_indices = list(itertools.product(*[range(s) for s in self._shape]))
        for flat_idx, multi_idx in enumerate(
            _maybe_progress(piece_indices, desc="Building spline pieces", verbose=verbose)
        ):
            # Compute sub-domain for this piece
            sub_domain = [
                list(self._intervals[d][multi_idx[d]])
                for d in range(self.num_dimensions)
            ]

            if self._n_nodes_nested:
                piece_n_nodes = [
                    self.n_nodes[d][multi_idx[d]]
                    for d in range(self.num_dimensions)
                ]
            else:
                piece_n_nodes = self.n_nodes

            piece = ChebyshevApproximation(
                self.function,
                self.num_dimensions,
                sub_domain,
                piece_n_nodes,
                max_derivative_order=self.max_derivative_order,
                error_threshold=self.error_threshold,
                max_n=self.max_n,
                additional_data=self.additional_data,
                n_workers=self.n_workers,
            )
            piece.build(verbose=False)
            pieces.append(piece)

            if verbose:
                print(
                    f"  Piece {flat_idx + 1}/{total_pieces}: "
                    f"domain {sub_domain}, n_nodes={piece.n_nodes}"
                )

        self._pieces = pieces
        self._build_time = time.time() - start
        self._cached_error_estimate = None
        self._built = True

        if verbose:
            print(f"Build complete in {self._build_time:.3f}s")

    def _find_piece(
        self, point: PointLike
    ) -> tuple[int, ChebyshevApproximation]:
        """Find the piece containing the given point.

        Parameters
        ----------
        point : list of float
            Query point in the full domain.

        Returns
        -------
        flat_idx : int
            Flat index into ``self._pieces``.
        piece : ChebyshevApproximation
            The piece whose sub-domain contains ``point``.
        """
        multi_idx = []
        for d in range(self.num_dimensions):
            if len(self.knots[d]) == 0:
                multi_idx.append(0)
            else:
                # side='right' means a point exactly at a knot goes to the
                # right piece (the piece whose left edge is the knot).
                idx = int(
                    np.searchsorted(self.knots[d], point[d], side="right")
                )
                # Clamp to valid range (handles points at domain boundary)
                idx = min(idx, self._shape[d] - 1)
                multi_idx.append(idx)
        flat = int(np.ravel_multi_index(multi_idx, self._shape))
        return flat, self._pieces[flat]

    def get_derivative_id(self, derivative_order: Sequence[int]) -> int:
        """Register a derivative-orders tuple and return a stable session-local int.

        Calling with the same ``derivative_order`` returns the same int. IDs
        are sequential, starting at 0, and are persisted across pickle save/load
        but reset on binary `.pcb` save/load.

        Parameters
        ----------
        derivative_order : list of int
            Derivative order per dimension.

        Returns
        -------
        int
            Stable session-local identifier for this derivative order.
        """
        key = tuple(_check_orders(derivative_order, self))
        if key in self._derivative_id_registry:
            return self._derivative_id_registry[key]
        new_id = len(self._derivative_id_to_orders)
        self._derivative_id_registry[key] = new_id
        self._derivative_id_to_orders.append(key)
        return new_id

    def _resolve_derivative_args(
        self,
        derivative_order: Sequence[int] | None,
        derivative_id: int | None,
    ) -> list[int]:
        """Resolve the derivative spec from kwargs (orders xor id).

        Parameters
        ----------
        derivative_order : list of int or None
        derivative_id : int or None

        Returns
        -------
        list of int
            Resolved derivative orders.
        """
        if derivative_order is not None and derivative_id is not None:
            raise ValueError(
                "provide exactly one of derivative_order or derivative_id, not both"
            )
        if derivative_order is None and derivative_id is None:
            raise ValueError("must provide derivative_order or derivative_id")
        if derivative_id is not None:
            if derivative_id < 0 or derivative_id >= len(self._derivative_id_to_orders):
                raise KeyError(
                    f"unknown derivative_id {derivative_id}; "
                    f"register via get_derivative_id() first"
                )
            return list(self._derivative_id_to_orders[derivative_id])
        return _check_orders(derivative_order, self)

    def _check_knot_boundary(self, coordinates, derivative_order) -> None:
        """Raise ``ValueError`` for a derivative along an axis that sits on a knot.

        ``coordinates`` is a list with one number per dimension, or an array with
        one row per dimension and one column per point.
        """
        batch = isinstance(coordinates, np.ndarray)
        for d, order in enumerate(derivative_order):
            if order > 0:
                for k in self.knots[d]:
                    on_knot = coordinates[d] == k
                    if on_knot.any() if batch else on_knot:
                        raise ValueError(
                            f"Derivative w.r.t. dimension {d} is not defined "
                            f"at knot x[{d}]={k}. The left and right "
                            f"derivatives may differ at this point."
                        )

    def eval(
        self,
        point: PointLike,
        derivative_order: Sequence[int] | None = None,
        *,
        derivative_id: int | None = None,
    ) -> float:
        """Evaluate the spline approximation at a point.

        Routes the query to the piece whose sub-domain contains ``point``.

        Parameters
        ----------
        point : list of float
            Evaluation point in the full domain.
        derivative_order : list of int or None
            Derivative order for each dimension (0 = function value).
            Provide either this or ``derivative_id``, not both.
        derivative_id : int or None
            Session-local identifier registered via ``get_derivative_id()``.
            Provide either this or ``derivative_order``, not both.

        Returns
        -------
        float
            Approximated function value or derivative.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If a derivative is requested along a dimension that sits on a knot,
            if an order is not an integer from 0 to ``max_derivative_order``,
            or if the point is outside the domain.
        KeyError
            If ``derivative_id`` is not registered.
        """
        if not self._built:
            raise RuntimeError("Call build() before eval().")
        derivative_order = self._resolve_derivative_args(derivative_order, derivative_id)
        point = _check_point(point, self.domain)
        self._check_knot_boundary(point, derivative_order)
        _, piece = self._find_piece(point)
        return piece._evaluate(point, [derivative_order])[0]

    def eval_multi(
        self, point: PointLike, derivative_orders: Sequence[Sequence[int]]
    ) -> list[float]:
        """Evaluate multiple derivative orders at one point, sharing weights.

        Routes to a single piece, so barycentric weight computation is
        shared across all requested derivative orders.

        Parameters
        ----------
        point : list of float
            Evaluation point in the full domain.
        derivative_orders : list of list of int
            Each inner list specifies derivative order per dimension.

        Returns
        -------
        list of float
            One result per derivative order.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If a derivative is requested along a dimension that sits on a knot,
            if an order is not an integer from 0 to ``max_derivative_order``,
            or if the point is outside the domain.
        """
        if not self._built:
            raise RuntimeError("Call build() before eval_multi().")
        derivative_orders = [_check_orders(order, self) for order in derivative_orders]
        point = _check_point(point, self.domain)
        for do in derivative_orders:
            self._check_knot_boundary(point, do)
        _, piece = self._find_piece(point)
        return piece._evaluate(point, derivative_orders)

    def eval_batch(
        self,
        points: ArrayLike,
        derivative_order: Sequence[int] | None = None,
        *,
        derivative_id: int | None = None,
    ) -> np.ndarray:
        """Evaluate at multiple points, grouping by piece for efficiency.

        Vectorises the piece-routing step using ``np.searchsorted`` and
        evaluates the points of each piece together.

        Parameters
        ----------
        points : ndarray of shape (N, num_dimensions)
            Evaluation points.
        derivative_order : list of int or None
            Derivative order for each dimension.
            Provide either this or ``derivative_id``, not both.
        derivative_id : int or None
            Session-local identifier registered via ``get_derivative_id()``.
            Provide either this or ``derivative_order``, not both.

        Returns
        -------
        ndarray of shape (N,)
            Approximated values or derivatives at each point.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If a derivative is requested along a dimension in which a point sits on
            a knot, if an order is not an integer from 0 to ``max_derivative_order``,
            or if any point is outside the domain.
        KeyError
            If ``derivative_id`` is not registered.
        """
        if not self._built:
            raise RuntimeError("Call build() before eval_batch().")
        derivative_order = self._resolve_derivative_args(derivative_order, derivative_id)
        points = _check_points(points, self.domain)
        self._check_knot_boundary(points.T, derivative_order)
        N = points.shape[0]
        results = np.empty(N)

        # Compute piece index for each point (vectorised per dimension)
        multi_indices = np.zeros((N, self.num_dimensions), dtype=int)
        for d in range(self.num_dimensions):
            if len(self.knots[d]) > 0:
                multi_indices[:, d] = np.searchsorted(
                    self.knots[d], points[:, d], side="right"
                )
                np.clip(
                    multi_indices[:, d],
                    0,
                    self._shape[d] - 1,
                    out=multi_indices[:, d],
                )

        flat_indices = np.ravel_multi_index(multi_indices.T, self._shape)

        # Group by piece and batch-eval
        for piece_idx in np.unique(flat_indices):
            mask = flat_indices == piece_idx
            piece = self._pieces[piece_idx]
            results[mask] = piece._evaluate_batch(
                points[mask], derivative_order
            )

        return results

    # ------------------------------------------------------------------
    # Error estimation
    # ------------------------------------------------------------------

    def error_estimate(self) -> float:
        """Estimate the supremum-norm interpolation error.

        Returns the **maximum** error estimate across all pieces.  Since
        pieces cover disjoint sub-domains, the interpolation error at any
        point is bounded by the error of the piece containing that point.
        The worst-case error is therefore the maximum over all pieces
        (not the sum, unlike ``ChebyshevSlider`` where all slides
        contribute to every point).

        Returns
        -------
        float
            Estimated maximum interpolation error (sup-norm).

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        if not self._built:
            raise RuntimeError("Call build() before error_estimate().")
        if self._cached_error_estimate is not None:
            return self._cached_error_estimate
        self._cached_error_estimate = max(
            piece.error_estimate() for piece in self._pieces
        )
        return self._cached_error_estimate

    def sobol_indices(self) -> dict:
        """Compute Sobol indices aggregated across spline pieces.

        Each axis selects an interval in proportion to its length, then
        uses the local Chebyshev measure within the interval. Conditional
        means include differences between pieces. The returned variance
        uses the normalized probability measure.

        Returns
        -------
        dict
            ``{"first_order": {dim: index}, "total_order": {dim: index},
            "variance": float}``

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        from pychebyshev._sensitivity import _piecewise_sobol

        if not self._built:
            raise RuntimeError("Call build() first")

        return _piecewise_sobol(self._pieces, self._shape)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_pieces(self) -> int:
        """Total number of pieces (Cartesian product of per-dimension intervals)."""
        return math.prod(map(int, self._shape))

    @property
    def total_build_evals(self) -> int:
        """Total number of function evaluations across all pieces.

        After ``build()`` the total is computed by summing each piece's
        own ``n_evaluations`` counter, which handles auto-N mode where
        different pieces may end up at different grid sizes.  For an
        unbuilt spline we predict from ``n_nodes`` when possible (both
        flat and nested forms); auto-N pieces with ``None`` entries
        return 0 because the total cannot be known up-front.
        """
        if self._built:
            return sum(int(p.n_evaluations) for p in self._pieces)
        if self._n_nodes_nested:
            total = 0
            for multi_idx in itertools.product(
                *[range(s) for s in self._shape]
            ):
                piece_n = [
                    self.n_nodes[d][multi_idx[d]]
                    for d in range(self.num_dimensions)
                ]
                if any(n is None for n in piece_n):
                    return 0
                total += math.prod(map(int, piece_n))
            return total
        if any(n is None for n in self.n_nodes):
            return 0
        return math.prod(map(int, self.n_nodes)) * math.prod(map(int, self._shape))

    @property
    def build_time(self) -> float:
        """Wall-clock time (seconds) for the most recent ``build()`` call."""
        return self._build_time

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict:
        """Return picklable state, excluding the original function."""
        from pychebyshev._version import __version__

        state = self.__dict__.copy()
        state["function"] = None
        state["_pychebyshev_version"] = __version__
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state from a pickled dict."""
        from pychebyshev._version import __version__

        saved_version = state.pop("_pychebyshev_version", None)
        if saved_version is not None and saved_version != __version__:
            warnings.warn(
                f"This object was saved with pychebyshev {saved_version}, "
                f"but you are loading it with {__version__}. "
                f"Evaluation results may differ if internal data layout "
                f"changed.",
                UserWarning,
                stacklevel=2,
            )

        self.__dict__.update(state)
        self.function = None

    def is_construction_finished(self) -> bool:
        """Return True iff this spline is built and usable."""
        return self._built

    def get_constructor_type(self) -> str:
        """Return the class name."""
        return type(self).__name__

    def get_used_ns(self) -> list:
        """Return the node counts.

        Fixed counts come back per dimension, flat or nested as they were given.
        If any count was automatic, a built spline returns one list per piece
        instead, in the order of ``get_evaluation_points()``, with the counts of
        that piece in every dimension.
        """
        if self._built and _has_auto(self.n_nodes):
            return [list(piece.n_nodes) for piece in self._pieces]
        return [
            list(piece) if isinstance(piece, list) else piece
            for piece in self.n_nodes
        ]

    def set_descriptor(self, descriptor: str) -> None:
        """Set a free-form text label on this spline.

        Parameters
        ----------
        descriptor : str
            Label to attach to this spline.

        Raises
        ------
        TypeError
            If ``descriptor`` is not a string.
        """
        if not isinstance(descriptor, str):
            raise TypeError(
                f"descriptor must be str, got {type(descriptor).__name__}"
            )
        self.descriptor = descriptor

    def get_descriptor(self) -> str:
        """Return the descriptor label (default ``""``)."""
        return self.descriptor

    def get_max_derivative_order(self) -> int:
        """Return the maximum derivative order this interpolant was constructed
        with. Derivative orders up to and including this value are queryable
        via ``eval(point, derivative_order=...)``."""
        return self.max_derivative_order

    @staticmethod
    def is_dimensionality_allowed(num_dimensions: int) -> bool:
        """Return whether this interpolant class supports the given number of
        dimensions. Returns True for any ``num_dimensions >= 1``. Provided as
        a hook for future per-class capability caps."""
        return isinstance(num_dimensions, int) and num_dimensions >= 1

    def get_error_threshold(self) -> float | None:
        """Return the error threshold this interpolant was constructed with,
        or ``None`` if no threshold was specified (fixed-N construction)."""
        return self.error_threshold

    def get_num_evaluation_points(self) -> int:
        """Return the number of points in the evaluation grid, summed across
        pieces.

        Equals ``sum(prod(piece.n_nodes))``. Under auto-N construction this
        differs from ``total_build_evals``, which counts cumulative
        function-evaluation work across the doubling iterations rather than
        the final grid size.

        Returns
        -------
        int
            Total number of grid points across all pieces.
        """
        return int(
            sum(math.prod(map(int, piece.n_nodes)) for piece in self._pieces)
        )

    def get_evaluation_points(self) -> np.ndarray:
        """Return the concatenated grid of evaluation points across all pieces.

        Pieces are visited in C-order. Within each piece, points are listed
        in C-order as for ``ChebyshevApproximation.get_evaluation_points()``.

        Returns
        -------
        np.ndarray
            Shape ``(N, num_dimensions)`` where ``N`` equals
            ``get_num_evaluation_points()``.
        """
        parts = [piece.get_evaluation_points() for piece in self._pieces]
        return np.concatenate(parts, axis=0)

    def clone(self) -> ChebyshevSpline:
        """Return an independent deep copy of this interpolant.

        All mutable state (piece tensors, descriptor, additional_data,
        derivative-id registry) is duplicated. Mutating the clone does not
        affect the original.

        Note
        ----
        Like ``save()`` / ``load()``, the source ``function`` callable is
        not duplicated -- the clone has ``function = None``. All evaluation,
        algebra, serialization, and v0.16 surface methods continue to work;
        only ``build()`` (which requires a function) does not.

        Returns
        -------
        ChebyshevSpline
            A new instance with deep-copied state.
        """
        import copy
        return copy.deepcopy(self)

    def get_special_points(self) -> list[list[float]] | None:
        """Return the per-dimension knot/kink locations this spline was built
        around.

        Returns the ``knots`` parameter that was passed to the constructor,
        as a list of per-dimension knot lists.
        """
        return self.knots

    def save(
        self,
        path: str | os.PathLike,
        format: str = "pickle",
    ) -> None:
        """Save the built spline to a file.

        Parameters
        ----------
        path : str or path-like
            Destination file path.
        format : {'pickle', 'binary'}, optional
            ``'pickle'`` (default) writes the standard pickle stream.
            ``'binary'`` writes the portable ``.pcb`` format. The binary
            format requires flat (shared-across-pieces) ``n_nodes``;
            nested-``n_nodes`` splines must use pickle.

        Raises
        ------
        RuntimeError
            If the spline has not been built yet.
        ValueError
            If ``format`` is not ``'pickle'`` or ``'binary'``.
        NotImplementedError
            If ``format='binary'`` is requested for a nested-``n_nodes`` spline.
        """
        if not self._built:
            raise RuntimeError(
                "Cannot save an unbuilt ChebyshevSpline. Call build() first."
            )

        from pychebyshev import _binary

        if format == "pickle":
            _binary.write_file(path, _binary.write_pickle, self)
        elif format == "binary":
            _binary.write_file(path, _binary.write_spline, self)
        else:
            raise ValueError(
                f"format must be 'pickle' or 'binary', got {format!r}"
            )

    @classmethod
    def load(cls, path: str | os.PathLike) -> ChebyshevSpline:
        """Load a previously-saved spline.

        File format is auto-detected via magic bytes (``b"PCB\\x00"`` →
        binary; otherwise pickle).

        Parameters
        ----------
        path : str or path-like
            Source file path.

        Returns
        -------
        ChebyshevSpline
            The loaded spline. ``function`` is always ``None``.

        Notes
        -----
        Pickle deserialization runs arbitrary code from the file. Only
        load files you trust. The binary format is safe to load from
        untrusted sources but does not preserve the function object.
        """
        from pychebyshev import _binary
        fmt = _binary.detect_format(path)
        if fmt == "binary":
            with open(path, "rb") as f:
                return _binary.read_spline(f)
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(
                f"Expected a {cls.__name__} instance, "
                f"got {type(obj).__name__}"
            )
        return obj

    # ------------------------------------------------------------------
    # Pre-computed values: nodes first, values later
    # ------------------------------------------------------------------

    @staticmethod
    def nodes(
        num_dimensions: int,
        domain: DomainLike,
        n_nodes: NodesLike,
        knots: KnotsLike,
    ) -> dict:
        """Generate Chebyshev nodes for every piece without evaluating any function.

        Use this to obtain the per-piece grid points, evaluate your function
        externally, then pass the results to ``from_values()``.

        Parameters
        ----------
        num_dimensions : int
            Number of dimensions.
        domain : list of (float, float)
            Lower and upper bounds for each dimension.
        n_nodes : list of int
            Number of Chebyshev nodes per dimension *per piece*.
        knots : list of list of float
            Knot positions for each dimension (may be empty).

        Returns
        -------
        dict
            ``'pieces'`` : list of dicts, one per piece in C-order
            (``np.ndindex(*piece_shape)``).  Each dict contains:

            - ``'piece_index'`` : tuple — multi-index of this piece
            - ``'sub_domain'`` : list of (float, float) — bounds for this piece
            - ``'nodes_per_dim'`` : list of 1-D arrays
            - ``'full_grid'`` : 2-D array, shape ``(prod(n_nodes), num_dimensions)``
            - ``'shape'`` : tuple of int

            ``'num_pieces'`` : int — total number of pieces.

            ``'piece_shape'`` : tuple of int — per-dimension piece counts.

        Examples
        --------
        >>> info = ChebyshevSpline.nodes(1, [[-1, 1]], [10], [[0.0]])
        >>> info['num_pieces']
        2
        >>> info['pieces'][0]['sub_domain']
        [(-1, 0.0)]
        """
        domain, n_nodes = _own_grid(num_dimensions, domain, n_nodes)
        if _is_nested_n_nodes(n_nodes):
            raise NotImplementedError(
                "ChebyshevSpline.nodes() accepts only flat n_nodes "
                "(one int per dim, shared across pieces). Nested "
                "per-sub-interval n_nodes is supported via __init__ "
                "but not yet via the nodes()/from_values() workflow. "
                "See docs/user-guide/special-points.md."
            )
        knots, intervals = _own_knots(domain, knots)

        piece_shape = tuple(len(ivs) for ivs in intervals)
        pieces_info = []

        for multi_idx in np.ndindex(*piece_shape):
            sub_domain = [
                intervals[d][multi_idx[d]]
                for d in range(num_dimensions)
            ]
            piece_nodes = ChebyshevApproximation.nodes(
                num_dimensions,
                [list(sd) for sd in sub_domain],
                n_nodes,
            )
            pieces_info.append({
                "piece_index": multi_idx,
                "sub_domain": sub_domain,
                "nodes_per_dim": piece_nodes["nodes_per_dim"],
                "full_grid": piece_nodes["full_grid"],
                "shape": piece_nodes["shape"],
            })

        return {
            "pieces": pieces_info,
            "num_pieces": math.prod(map(int, piece_shape)),
            "piece_shape": piece_shape,
        }

    @classmethod
    def from_values(
        cls,
        piece_values: Sequence[ArrayLike],
        num_dimensions: int,
        domain: DomainLike,
        n_nodes: NodesLike,
        knots: KnotsLike,
        max_derivative_order: int = 2,
    ) -> ChebyshevSpline:
        """Create a spline from pre-computed function values on each piece.

        The resulting object is fully functional: evaluation, derivatives,
        integration, rootfinding, algebra, extrusion/slicing, and
        serialization all work exactly as if ``build()`` had been called.

        Parameters
        ----------
        piece_values : list of numpy.ndarray
            Function values for each piece.  Length must equal the total
            number of pieces (``prod`` of per-dimension piece counts).
            Order follows ``np.ndindex(*piece_shape)`` (C-order), matching
            the ``'pieces'`` list returned by ``nodes()``.  Each array
            must have shape ``tuple(n_nodes)``.
        num_dimensions : int
            Number of dimensions.
        domain : list of (float, float)
            Lower and upper bounds for each dimension.
        n_nodes : list of int
            Number of Chebyshev nodes per dimension *per piece*.
        knots : list of list of float
            Knot positions for each dimension (may be empty).
        max_derivative_order : int, optional
            Maximum derivative order (default 2).

        Returns
        -------
        ChebyshevSpline
            A fully built spline with ``function=None``.

        Raises
        ------
        ValueError
            If the number of pieces does not match, or any piece has
            the wrong shape or contains NaN/Inf.
        """
        domain, n_nodes = _own_grid(num_dimensions, domain, n_nodes)
        if _is_nested_n_nodes(n_nodes):
            raise NotImplementedError(
                "ChebyshevSpline.from_values() accepts only flat n_nodes "
                "(one int per dim, shared across pieces). Nested "
                "per-sub-interval n_nodes is supported via __init__ "
                "but not yet via the nodes()/from_values() workflow. "
                "See docs/user-guide/special-points.md."
            )
        knots, intervals = _own_knots(domain, knots)

        piece_shape = tuple(len(ivs) for ivs in intervals)
        total_pieces = math.prod(map(int, piece_shape))

        if len(piece_values) != total_pieces:
            raise ValueError(
                f"Expected {total_pieces} piece_values, got {len(piece_values)}"
            )

        # Validate per-piece shapes before building
        expected_shape = tuple(n_nodes)
        for flat_idx, pv in enumerate(piece_values):
            pv_arr = np.asarray(pv)
            if pv_arr.shape != expected_shape:
                raise ValueError(
                    f"piece_values[{flat_idx}] has shape {pv_arr.shape}, "
                    f"expected {expected_shape}"
                )

        # Build each piece via ChebyshevApproximation.from_values()
        pieces = []
        for flat_idx, multi_idx in enumerate(np.ndindex(*piece_shape)):
            sub_domain = [
                list(intervals[d][multi_idx[d]])
                for d in range(num_dimensions)
            ]
            piece = ChebyshevApproximation.from_values(
                piece_values[flat_idx],
                num_dimensions,
                sub_domain,
                n_nodes,
                max_derivative_order=max_derivative_order,
            )
            pieces.append(piece)

        # Assemble via object.__new__()
        obj = object.__new__(cls)
        obj.function = None
        obj.num_dimensions = num_dimensions
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj._n_nodes_nested = False
        obj.max_derivative_order = max_derivative_order
        obj.knots = knots
        obj._intervals = intervals
        obj._shape = piece_shape
        obj._pieces = pieces
        obj._built = True
        obj._build_time = 0.0
        obj._cached_error_estimate = None
        obj.descriptor = ""
        obj.additional_data = None
        obj.n_workers = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []

        return obj

    # ------------------------------------------------------------------
    # Internal factory for arithmetic operators
    # ------------------------------------------------------------------

    @classmethod
    def _from_pieces(cls, source, pieces):
        """Create a new spline sharing grid metadata from *source* with new *pieces*."""
        obj = object.__new__(cls)
        obj.function = None
        obj.num_dimensions = source.num_dimensions
        obj.domain = [list(bounds) for bounds in source.domain]
        obj.n_nodes = list(source.n_nodes)
        obj._n_nodes_nested = source._n_nodes_nested
        obj.max_derivative_order = source.max_derivative_order
        obj.knots = [list(k) for k in source.knots]
        obj._intervals = source._intervals
        obj._shape = source._shape
        obj._pieces = pieces
        obj._built = True
        obj._build_time = 0.0
        obj._cached_error_estimate = None
        obj.descriptor = ""
        obj.additional_data = None
        obj.n_workers = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []
        return obj

    # ------------------------------------------------------------------
    # Extrusion and slicing
    # ------------------------------------------------------------------

    def extrude(self, params):
        """Add new dimensions where the function is constant.

        Each piece is extruded independently via
        ``ChebyshevApproximation.extrude()``.  The extruded spline
        evaluates identically to the original regardless of the new
        coordinate(s), because Chebyshev basis functions form a partition
        of unity.  The new dimension gets ``knots=[]`` and a single
        interval ``(lo, hi)``.

        Parameters
        ----------
        params : tuple or list of tuples
            Single ``(dim_index, (lo, hi), n_nodes)`` or a list of such
            tuples.  ``dim_index`` is the position in the **output** space
            (0-indexed).  ``n_nodes`` must be >= 2 and ``lo < hi``.

        Returns
        -------
        ChebyshevSpline
            A new, higher-dimensional spline (already built).
            The result has ``function=None`` and ``build_time=0.0``.

        Raises
        ------
        RuntimeError
            If the spline has not been built yet.
        TypeError
            If ``dim_index`` is not an integer.
        ValueError
            If ``dim_index`` is out of range, duplicated, ``lo >= hi``,
            or ``n_nodes < 2``.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._extrude_slice import _normalize_extrusion_params

        sorted_params = _normalize_extrusion_params(params, self.num_dimensions)

        knots = [list(k) for k in self.knots]
        intervals = [list(iv) for iv in self._intervals]
        shape = list(self._shape)
        domain = [list(b) for b in self.domain]
        n_nodes = list(self.n_nodes)

        for dim_idx, (lo, hi), n in sorted_params:
            knots.insert(dim_idx, [])
            intervals.insert(dim_idx, [(lo, hi)])
            shape.insert(dim_idx, 1)
            domain.insert(dim_idx, [lo, hi])
            # Keep nested form consistent: new dim has a single sub-interval.
            n_nodes.insert(dim_idx, [n] if self._n_nodes_nested else n)

        # Extrude each piece
        pieces = []
        for piece in self._pieces:
            p = piece
            for dim_idx, bounds, n in sorted_params:
                p = p.extrude((dim_idx, bounds, n))
            pieces.append(p)

        new_ndim = self.num_dimensions + len(sorted_params)
        obj = object.__new__(ChebyshevSpline)
        obj.function = None
        obj.num_dimensions = new_ndim
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj._n_nodes_nested = self._n_nodes_nested
        obj.max_derivative_order = self.max_derivative_order
        obj.knots = knots
        obj._intervals = intervals
        obj._shape = tuple(shape)
        obj._pieces = pieces
        obj._built = True
        obj._build_time = 0.0
        obj.descriptor = ""
        obj.additional_data = None
        obj.n_workers = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []
        obj._cached_error_estimate = None
        return obj

    def slice(self, params):
        """Fix one or more dimensions at given values, reducing dimensionality.

        For each sliced dimension, only the pieces whose interval contains
        the slice value survive.  Each surviving piece is then sliced via
        ``ChebyshevApproximation.slice()``, which contracts the tensor
        along that axis using the barycentric interpolation formula.  When
        the slice value coincides with a Chebyshev node,
        the contraction reduces to an exact ``np.take`` (fast path).

        Parameters
        ----------
        params : tuple or list of tuples
            Single ``(dim_index, value)`` or a list of such tuples.
            ``value`` must lie within the domain for that dimension.

        Returns
        -------
        ChebyshevSpline
            A new, lower-dimensional spline (already built).
            The result has ``function=None`` and ``build_time=0.0``.

        Raises
        ------
        RuntimeError
            If the spline has not been built yet.
        TypeError
            If ``dim_index`` is not an integer.
        ValueError
            If a slice value is outside the domain, if slicing all
            dimensions, or if ``dim_index`` is out of range or duplicated.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._extrude_slice import _normalize_slicing_params

        sorted_params = _normalize_slicing_params(params, self.num_dimensions)

        if not sorted_params:
            return self._from_pieces(self, [piece.slice([]) for piece in self._pieces])

        # Validate values within domain
        for dim_idx, value in sorted_params:
            lo, hi = self.domain[dim_idx]
            if not lo <= value <= hi:
                raise ValueError(
                    f"Slice value {value} for dim {dim_idx} is outside "
                    f"domain [{lo}, {hi}]"
                )

        knots = [list(k) for k in self.knots]
        intervals = [list(iv) for iv in self._intervals]
        shape = list(self._shape)
        domain = [list(b) for b in self.domain]
        n_nodes = list(self.n_nodes)
        # Work with pieces as a multi-dimensional array for easy indexing
        pieces_arr = np.array(self._pieces, dtype=object).reshape(self._shape)

        for dim_idx, value in sorted_params:  # descending order
            # Find which interval contains the value along this dim
            knots_d = knots[dim_idx]
            if len(knots_d) == 0:
                interval_idx = 0
            else:
                interval_idx = int(np.searchsorted(knots_d, value, side="right"))
                interval_idx = min(interval_idx, shape[dim_idx] - 1)

            # Select only pieces at this interval index along dim_idx
            pieces_arr = np.take(pieces_arr, interval_idx, axis=dim_idx)

            # Slice each surviving piece
            flat_pieces = pieces_arr.ravel()
            for i in range(len(flat_pieces)):
                flat_pieces[i] = flat_pieces[i].slice((dim_idx, value))
            pieces_arr = flat_pieces.reshape(pieces_arr.shape)

            del knots[dim_idx]
            del intervals[dim_idx]
            del shape[dim_idx]
            del domain[dim_idx]
            del n_nodes[dim_idx]

        new_ndim = self.num_dimensions - len(sorted_params)
        obj = object.__new__(ChebyshevSpline)
        obj.function = None
        obj.num_dimensions = new_ndim
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj._n_nodes_nested = self._n_nodes_nested
        obj.max_derivative_order = self.max_derivative_order
        obj.knots = knots
        obj._intervals = intervals
        obj._shape = tuple(shape)
        obj._pieces = list(pieces_arr.ravel())
        obj._built = True
        obj._build_time = 0.0
        obj.descriptor = ""
        obj.additional_data = None
        obj.n_workers = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []
        obj._cached_error_estimate = None
        return obj

    # ------------------------------------------------------------------
    # Calculus: integration, roots, optimization
    # ------------------------------------------------------------------

    def integrate(self, dims=None, bounds=None):
        """Integrate the spline over one or more dimensions.

        For full integration, sums the integrals of each piece (pieces
        cover disjoint sub-domains).  For partial integration, pieces
        along the integrated dimension are summed and the result is a
        lower-dimensional spline.

        Parameters
        ----------
        dims : int, list of int, or None
            Dimensions to integrate out.  If ``None``, integrates over
            **all** dimensions and returns a scalar.  A repeated
            dimension counts once.
        bounds : tuple, list of tuple/None, or None
            Sub-interval bounds for integration.  ``None`` (default)
            integrates over the full domain of each dimension.  A single
            tuple ``(lo, hi)`` applies to a single *dims* entry.  A list
            of tuples/``None`` provides per-dimension bounds with
            positional correspondence to *dims*.

        Returns
        -------
        float or ChebyshevSpline
            Scalar for full integration; lower-dimensional spline for
            partial integration.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If any dimension index is out of range, or if bounds are
            outside the domain.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _integration_dims, _normalize_bounds

        # Normalize dims
        dims = _integration_dims(dims, self.num_dimensions)

        for d in dims:
            if d < 0 or d >= self.num_dimensions:
                raise ValueError(
                    f"dim {d} out of range [0, {self.num_dimensions - 1}]"
                )

        per_dim_bounds = _normalize_bounds(dims, bounds, self.domain)
        dim_to_idx = {d: i for i, d in enumerate(dims)}

        # Full integration: sum piece integrals (with bounds)
        if len(dims) == self.num_dimensions:
            total = 0.0
            pieces_arr = np.array(self._pieces, dtype=object).reshape(self._shape)
            for idx in np.ndindex(*self._shape):
                piece = pieces_arr[idx]
                piece_bounds = []
                skip = False
                for d in range(self.num_dimensions):
                    bd = per_dim_bounds[dim_to_idx[d]]
                    if bd is None:
                        piece_bounds.append(None)
                    else:
                        piece_lo, piece_hi = self._intervals[d][idx[d]]
                        overlap_lo = max(bd[0], piece_lo)
                        overlap_hi = min(bd[1], piece_hi)
                        if overlap_lo >= overlap_hi:
                            skip = True
                            break
                        if overlap_lo == piece_lo and overlap_hi == piece_hi:
                            piece_bounds.append(None)
                        else:
                            piece_bounds.append((overlap_lo, overlap_hi))
                if skip:
                    continue
                if all(b is None for b in piece_bounds):
                    total += piece.integrate()
                else:
                    total += piece.integrate(bounds=piece_bounds)
            return total

        # Partial integration
        pieces_arr = np.array(self._pieces, dtype=object).reshape(self._shape)
        knots = [list(k) for k in self.knots]
        intervals = [list(iv) for iv in self._intervals]
        shape = list(self._shape)
        domain = [list(b) for b in self.domain]
        n_nodes = list(self.n_nodes)

        for d in sorted(dims, reverse=True):
            lo, hi = per_dim_bounds[dim_to_idx[d]] or domain[d]
            new_pieces = np.empty(pieces_arr.shape[:d] + pieces_arr.shape[d + 1:], dtype=object)
            for idx in np.ndindex(new_pieces.shape):
                line = pieces_arr[idx[:d] + (slice(None),) + idx[d:]]
                integrated = []
                for piece, (left, right) in zip(line, intervals[d], strict=True):
                    clipped = max(lo, left), min(hi, right)
                    if clipped == (left, right):
                        integrated.append(piece.integrate(dims=[d]))
                    elif clipped[0] < clipped[1]:
                        integrated.append(piece.integrate(dims=[d], bounds=[clipped]))
                new_pieces[idx] = _sum_pieces(integrated or [line[0].integrate(dims=[d]) * 0.0])

            pieces_arr = new_pieces
            del knots[d]
            del intervals[d]
            del shape[d]
            del domain[d]
            del n_nodes[d]

        new_ndim = self.num_dimensions - len(dims)
        obj = object.__new__(ChebyshevSpline)
        obj.function = None
        obj.num_dimensions = new_ndim
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj._n_nodes_nested = self._n_nodes_nested
        obj.max_derivative_order = self.max_derivative_order
        obj.knots = knots
        obj._intervals = intervals
        obj._shape = tuple(shape)
        obj._pieces = list(pieces_arr.ravel())
        obj._built = True
        obj._build_time = 0.0
        obj.descriptor = ""
        obj.additional_data = None
        obj.n_workers = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []
        obj._cached_error_estimate = None
        return obj

    def roots(self, dim=None, fixed=None):
        """Find all roots of the spline along a specified dimension.

        Slices the spline to 1-D, then finds roots in each piece and
        merges the results. A knot where the function jumps to the opposite
        sign also counts as a root.

        Parameters
        ----------
        dim : int or None
            Dimension along which to find roots.
        fixed : dict or None
            For multi-D, dict ``{dim_index: value}`` for all other dims.

        Returns
        -------
        ndarray
            Sorted array of root locations in the physical domain.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If *dim* / *fixed* validation fails.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _roots_1d, _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        # Slice to 1D spline
        if slice_params:
            sliced = self.slice(slice_params)
        else:
            sliced = self

        # Find roots in each piece
        all_roots = []
        for piece in sliced._pieces:
            piece_roots = _roots_1d(piece.tensor_values, piece.domain[0])
            all_roots.append(piece_roots)
        for knot, *sides in zip(sliced.knots[0], sliced._pieces, sliced._pieces[1:], strict=False):
            left, right = (piece._evaluate([knot], [[0]])[0] for piece in sides)
            if left < 0 < right or right < 0 < left:
                all_roots.append([knot])

        combined = np.concatenate(all_roots)
        combined = np.sort(combined)

        # Deduplicate near knot boundaries
        if len(combined) > 1:
            domain_scale = self.domain[dim][1] - self.domain[dim][0]
            mask = np.concatenate([[True], np.diff(combined) > 1e-10 * domain_scale])
            combined = combined[mask]

        return combined

    def minimize(self, dim=None, fixed=None):
        """Find the minimum value of the spline along a dimension.

        Parameters
        ----------
        dim : int or None
            Dimension along which to minimize.
        fixed : dict or None
            For multi-D, dict ``{dim_index: value}`` for all other dims.

        Returns
        -------
        (value, location) : (float, float)

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If *dim* / *fixed* validation fails.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _optimize_1d, _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        if slice_params:
            sliced = self.slice(slice_params)
        else:
            sliced = self

        best_val, best_loc = float("inf"), 0.0
        for piece in sliced._pieces:
            val, loc = _optimize_1d(
                piece.tensor_values, piece.nodes[0], piece.weights[0],
                piece.diff_matrices[0], piece.domain[0], mode="min",
            )
            if val < best_val:
                best_val, best_loc = val, loc
        return best_val, best_loc

    def maximize(self, dim=None, fixed=None):
        """Find the maximum value of the spline along a dimension.

        Parameters
        ----------
        dim : int or None
            Dimension along which to maximize.
        fixed : dict or None
            For multi-D, dict ``{dim_index: value}`` for all other dims.

        Returns
        -------
        (value, location) : (float, float)

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If *dim* / *fixed* validation fails.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _optimize_1d, _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        if slice_params:
            sliced = self.slice(slice_params)
        else:
            sliced = self

        best_val, best_loc = float("-inf"), 0.0
        for piece in sliced._pieces:
            val, loc = _optimize_1d(
                piece.tensor_values, piece.nodes[0], piece.weights[0],
                piece.diff_matrices[0], piece.domain[0], mode="max",
            )
            if val > best_val:
                best_val, best_loc = val, loc
        return best_val, best_loc

    def _check_spline_compatible(self, other):
        """Validate that two splines can be combined arithmetically."""
        from pychebyshev._algebra import _check_compatible
        _check_compatible(self, other)
        if self.knots != other.knots:
            raise ValueError(f"Knot mismatch: {self.knots} vs {other.knots}")
        counts = [[list(p.n_nodes) for p in s._pieces] for s in (self, other)]
        if counts[0] != counts[1]:
            raise ValueError(f"Node count mismatch: {counts[0]} vs {counts[1]}")

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __add__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        self._check_spline_compatible(other)
        pieces = [
            ChebyshevApproximation._from_grid(p_self, p_self.tensor_values + p_other.tensor_values)
            for p_self, p_other in zip(self._pieces, other._pieces)
        ]
        return ChebyshevSpline._from_pieces(self, pieces)

    def __sub__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        self._check_spline_compatible(other)
        pieces = [
            ChebyshevApproximation._from_grid(p_self, p_self.tensor_values - p_other.tensor_values)
            for p_self, p_other in zip(self._pieces, other._pieces)
        ]
        return ChebyshevSpline._from_pieces(self, pieces)

    def __mul__(self, scalar):
        from pychebyshev._algebra import _is_scalar
        if not _is_scalar(scalar):
            return NotImplemented
        if not self._built:
            raise RuntimeError("Call build() before scaling a spline.")
        s = float(scalar)
        pieces = [
            ChebyshevApproximation._from_grid(p, p.tensor_values * s)
            for p in self._pieces
        ]
        return ChebyshevSpline._from_pieces(self, pieces)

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
        self._check_spline_compatible(other)
        for p_self, p_other in zip(self._pieces, other._pieces):
            p_self.tensor_values = p_self.tensor_values + p_other.tensor_values
            p_self._cached_error_estimate = None
        self._cached_error_estimate = None
        return self

    def __isub__(self, other):
        self._check_spline_compatible(other)
        for p_self, p_other in zip(self._pieces, other._pieces):
            p_self.tensor_values = p_self.tensor_values - p_other.tensor_values
            p_self._cached_error_estimate = None
        self._cached_error_estimate = None
        return self

    def __imul__(self, scalar):
        from pychebyshev._algebra import _is_scalar
        if not _is_scalar(scalar):
            return NotImplemented
        if not self._built:
            raise RuntimeError("Call build() before scaling a spline.")
        s = float(scalar)
        for p in self._pieces:
            p.tensor_values = p.tensor_values * s
            p._cached_error_estimate = None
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
        built = self._built
        return (
            f"ChebyshevSpline("
            f"dims={self.num_dimensions}, "
            f"pieces={self.num_pieces}, "
            f"shape={self._shape}, "
            f"built={built})"
        )

    def __str__(self) -> str:
        built = self._built
        status = "built" if built else "not built"
        total_evals = self.total_build_evals

        max_display = 6

        # Nodes line
        counts = self.n_nodes
        if built and _has_auto(counts):
            ranges = [(min(n), max(n)) for n in zip(*self.get_used_ns(), strict=True)]
            counts = [str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in ranges]
        if self.num_dimensions > max_display:
            nodes_str = "[" + ", ".join(map(str, counts[:max_display])) + ", ...]"
        else:
            nodes_str = "[" + ", ".join(map(str, counts)) + "]"

        # Knots line
        if self.num_dimensions > max_display:
            knots_str = (
                "["
                + ", ".join(str(k) for k in self.knots[:max_display])
                + ", ...]"
            )
        else:
            knots_str = str(self.knots)

        # Pieces line
        shape_str = " x ".join(str(s) for s in self._shape)

        # Domain line
        if self.num_dimensions > max_display:
            domain_str = (
                " x ".join(
                    f"[{lo}, {hi}]"
                    for lo, hi in self.domain[:max_display]
                )
                + " x ..."
            )
        else:
            domain_str = " x ".join(
                f"[{lo}, {hi}]" for lo, hi in self.domain
            )

        lines = [
            f"ChebyshevSpline ({self.num_dimensions}D, {status})",
            f"  Nodes:       {nodes_str} per piece",
            f"  Knots:       {knots_str}",
            f"  Pieces:      {self.num_pieces} ({shape_str})",
        ]

        if built:
            lines.append(
                f"  Build:       {self._build_time:.3f}s "
                f"({total_evals:,} function evals)"
            )

        lines.append(f"  Domain:      {domain_str}")

        if built:
            lines.append(f"  Error est:   {self.error_estimate():.2e}")

        return "\n".join(lines)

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
        from pychebyshev._viz import _plot_2d_surface_impl
        return _plot_2d_surface_impl(self, ax=ax, n_points=n_points, fixed=fixed)

    def plot_2d_contour(self, ax=None, n_points=50, n_levels=20, fixed=None):
        """Plot a filled-contour 2-D slice. Requires matplotlib."""
        from pychebyshev._viz import _plot_2d_contour_impl
        return _plot_2d_contour_impl(
            self, ax=ax, n_points=n_points, n_levels=n_levels, fixed=fixed
        )

    @classmethod
    def auto_knots(
        cls,
        function: Callable,
        num_dimensions: int,
        domain: DomainLike,
        *,
        max_knots_per_dim: int = 5,
        n_scan_points: int = 200,
        threshold_factor: float = 5.0,
        n_nodes_per_piece: int = 10,
        additional_data=None,
    ) -> ChebyshevSpline:
        """Build a ChebyshevSpline with knots placed at the function's kinks.

        Scans each dimension along several lines, because a kink may not show on
        all of them. A kink appears as a spike in the second difference. Each spike
        is narrowed down by scanning again around it, so the knot lands on the kink
        rather than on the nearest scan point.

        Knots split a dimension at a fixed value. A kink whose position depends on
        the other inputs, such as ``max(x + y, 0)``, shows up in a different place on
        each line and gets no knot. Use a change of variables for those.

        Parameters
        ----------
        function : callable
            Function signature: ``f(point, additional_data) → float``.
        num_dimensions : int
            Number of input dimensions.
        domain : list of [float, float]
            Bounds ``[lo, hi]`` for each dimension.
        max_knots_per_dim : int, optional
            Maximum number of knots placed in any single dimension (default 5).
        n_scan_points : int, optional
            Number of evenly-spaced scan points per line (default 200). There is one
            line for a 1-D function and five per dimension otherwise.
        threshold_factor : float, optional
            Spike threshold as a multiple of the mean ``|d²f|``.  Increase
            this to suppress knot placement for smooth functions (default 5.0).
        n_nodes_per_piece : int, optional
            Chebyshev node count per piece per dimension (default 10).
        additional_data : object, optional
            Passed through to ``function`` unchanged.

        Returns
        -------
        ChebyshevSpline
            A built spline with auto-detected knots.
        """
        domain, _ = _own_grid(num_dimensions, domain, None)
        knots = []
        for dim, (lo, hi) in enumerate(domain):
            found = []  # (height, position, line) for every spike
            for line in range(1 if num_dimensions == 1 else 5):
                # The midpoint, then a fixed spread of points (R-sequence).
                at = [
                    a + (b - a) * ((0.5 + line * _SPREAD ** -(d + 1)) % 1)
                    for d, (a, b) in enumerate(domain)
                ]
                along = partial(_sample_line, function, additional_data, at, dim)
                xs = np.linspace(lo, hi, n_scan_points)
                bend = _second_difference(xs, along(xs))
                limit = threshold_factor * bend.mean() if len(bend) else 0.0
                padded = np.concatenate([[0.0], bend, [0.0]])
                peaks = (bend > limit) & (bend > padded[:-2]) & (bend >= padded[2:])
                for i in np.flatnonzero(peaks):
                    x = _locate_kink(along, xs[i], xs[i + 2])
                    # A smooth function that is steepest at the edge ends up there.
                    if min(x - lo, hi - x) > 1e-6 * (hi - lo):
                        found.append((bend[i], x, line))

            kept = []
            cell = (hi - lo) / max(n_scan_points - 1, 1)
            for _, x, line in sorted(found, reverse=True):
                fixed = num_dimensions == 1 or any(
                    other != line and abs(x - y) < cell for _, y, other in found
                )
                if fixed and all(abs(x - y) > cell for y in kept):
                    kept.append(x)
            knots.append(sorted(kept[:max_knots_per_dim]))

        n_nodes = [n_nodes_per_piece] * num_dimensions

        spl = cls(
            function,
            num_dimensions,
            domain,
            n_nodes=n_nodes,
            knots=knots,
            additional_data=additional_data,
        )
        spl.build(verbose=False)
        return spl
