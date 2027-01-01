"""Chebyshev Sliding approximation for high-dimensional functions.

Implements the Sliding Technique from Chapter 7 of Ruiz & Zeron (2021),
"Machine Learning for Risk Calculations". Decomposes a high-dimensional
function into a sum of low-dimensional Chebyshev interpolants (slides)
around a pivot point.

References
----------
- Ruiz & Zeron (2021), "Machine Learning for Risk Calculations",
  Wiley Finance, Chapter 7: Sliding Technique
"""

from __future__ import annotations

import math
import os
import pickle
import time
import warnings
from collections.abc import Callable

import numpy as np

from pychebyshev._progress import _maybe_progress
from pychebyshev.barycentric import ChebyshevApproximation, _validate_domain


class ChebyshevSlider:
    """Chebyshev Sliding approximation for high-dimensional functions.

    Decomposes f(x_1, ..., x_n) into a sum of low-dimensional Chebyshev
    interpolants (slides) around a pivot point z:

        f(x) ≈ f(z) + Σ_i [s_i(x_group_i) - f(z)]

    where each slide s_i is a ChebyshevApproximation built on a subset
    of dimensions with the remaining dimensions fixed at z.

    This trades accuracy for dramatically reduced build cost: instead of
    evaluating f at n_1 × n_2 × ... × n_d grid points (exponential),
    the slider evaluates at n_1 × n_2 + n_3 × n_4 + ... (sum of products
    within each group).

    Parameters
    ----------
    function : callable
        Function to approximate. Signature: ``f(point, data) -> float``
        where ``point`` is a list of floats and ``data`` is arbitrary
        additional data (can be None).
    num_dimensions : int
        Total number of input dimensions.
    domain : list of (float, float)
        Bounds [lo, hi] for each dimension.
    n_nodes : list of int
        Number of Chebyshev nodes per dimension.
    partition : list of list of int
        Grouping of dimension indices into slides. Each dimension must
        appear in exactly one group. E.g. ``[[0,1,2], [3,4]]`` creates
        a 3D slide for dims 0,1,2 and a 2D slide for dims 3,4.
    pivot_point : list of float
        Reference point z around which slides are built.
    max_derivative_order : int, optional
        Maximum derivative order to pre-compute (default 2).

    Examples
    --------
    >>> import math
    >>> def f(x, _):
    ...     return math.sin(x[0]) + math.sin(x[1]) + math.sin(x[2])
    >>> slider = ChebyshevSlider(
    ...     f, 3, [[-1,1], [-1,1], [-1,1]], [11,11,11],
    ...     partition=[[0], [1], [2]],
    ...     pivot_point=[0.0, 0.0, 0.0],
    ... )
    >>> slider.build(verbose=False)
    >>> round(slider.eval([0.5, 0.3, 0.1], [0,0,0]), 4)
    0.8764
    """

    def __init__(
        self,
        function: Callable,
        num_dimensions: int,
        domain: list[tuple[float, float]],
        n_nodes: list[int],
        partition: list[list[int]],
        pivot_point: list[float],
        max_derivative_order: int = 2,
        additional_data: object = None,
    ):
        # Unwrap typed helpers (v0.16). Lazy import avoids circular dependency.
        from pychebyshev import Domain, Ns
        if isinstance(domain, Domain):
            domain = list(domain.bounds)
        if isinstance(n_nodes, Ns):
            n_nodes = list(n_nodes.counts)
        self.function = function
        self.num_dimensions = num_dimensions
        _validate_domain(domain)
        self.domain = domain
        self.n_nodes = n_nodes
        self.partition = partition
        self.pivot_point = list(pivot_point)
        self.max_derivative_order = max_derivative_order
        self.descriptor: str = ""
        self.additional_data = additional_data

        # Validate partition
        all_dims = sorted(d for group in partition for d in group)
        if all_dims != list(range(num_dimensions)):
            raise ValueError(
                f"Partition must cover all dimensions 0..{num_dimensions-1} "
                f"exactly once. Got dimensions: {all_dims}"
            )

        # Map each dimension to its slide index
        self._dim_to_slide = {}
        for slide_idx, group in enumerate(partition):
            for d in group:
                self._dim_to_slide[d] = slide_idx

        self.slides: list[ChebyshevApproximation] = []
        self.pivot_value: float = 0.0
        self._built = False
        self._cached_error_estimate: float | None = None
        self._derivative_id_registry: dict[tuple[int, ...], int] = {}
        self._derivative_id_to_orders: list[tuple[int, ...]] = []

    def build(self, verbose: bool | int = True) -> None:
        """Build all slides by evaluating the function at slide-specific grids.

        For each slide, dimensions outside the slide group are fixed at
        their pivot values.

        Parameters
        ----------
        verbose : bool or int, optional
            If True or 1, print build progress. If 2, also show a tqdm
            progress bar (requires ``pychebyshev[viz]``). Default is True.
        """
        start = time.time()

        # Evaluate pivot value
        pivot_value = float(self.function(self.pivot_point, self.additional_data))
        if not math.isfinite(pivot_value):
            raise ValueError("Slider pivot value must be finite")

        if verbose:
            total_evals = self.total_build_evals
            print(
                f"Building {self.num_dimensions}D Chebyshev Slider "
                f"({len(self.partition)} slides, {total_evals:,} evaluations "
                f"vs {math.prod(map(int, self.n_nodes)):,} for full tensor)..."
            )

        slides = []
        for slide_idx, group in enumerate(
            _maybe_progress(self.partition, desc="Building slides", verbose=verbose)
        ):
            slide_dim = len(group)
            slide_domain = [self.domain[d] for d in group]
            slide_n_nodes = [self.n_nodes[d] for d in group]

            # Create wrapper function that fixes non-group dims at pivot
            pivot = self.pivot_point

            def make_slide_func(grp, pvt):
                def slide_func(sub_point, data):
                    full_point = list(pvt)
                    for local_i, global_d in enumerate(grp):
                        full_point[global_d] = sub_point[local_i]
                    return self.function(full_point, data)
                return slide_func

            slide_func = make_slide_func(group, pivot)

            slide = ChebyshevApproximation(
                slide_func,
                slide_dim,
                slide_domain,
                slide_n_nodes,
                max_derivative_order=self.max_derivative_order,
                additional_data=self.additional_data,
            )
            slide.build(verbose=False)
            slides.append(slide)

            if verbose:
                slide_evals = math.prod(map(int, slide_n_nodes))
                print(f"  Slide {slide_idx + 1}/{len(self.partition)}: "
                      f"dims {group}, {slide_evals:,} evals")

        elapsed = time.time() - start
        if verbose:
            print(f"Build complete in {elapsed:.3f}s")

        self.pivot_value = pivot_value
        self.slides = slides
        self._cached_error_estimate = None
        self._built = True

    def get_derivative_id(self, derivative_order: list[int]) -> int:
        """Register a derivative-orders tuple and return a stable session-local int."""
        if len(derivative_order) != self.num_dimensions:
            raise ValueError(
                f"derivative_order length {len(derivative_order)} does not "
                f"match num_dimensions {self.num_dimensions}"
            )
        for d, o in enumerate(derivative_order):
            if not isinstance(o, (int, np.integer)):
                raise ValueError(
                    f"derivative_order[{d}] must be int, got {type(o).__name__}"
                )
            if o < 0 or o > self.max_derivative_order:
                raise ValueError(
                    f"derivative_order[{d}]={o} out of range "
                    f"[0, {self.max_derivative_order}]"
                )
        key = tuple(int(o) for o in derivative_order)
        if key in self._derivative_id_registry:
            return self._derivative_id_registry[key]
        new_id = len(self._derivative_id_to_orders)
        self._derivative_id_registry[key] = new_id
        self._derivative_id_to_orders.append(key)
        return new_id

    def _resolve_derivative_args(
        self,
        derivative_order: list[int] | None,
        derivative_id: int | None,
    ) -> list[int]:
        """Resolve the derivative spec from kwargs (orders xor id)."""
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
        return derivative_order

    def eval(
        self,
        point: list[float],
        derivative_order: list[int] | None = None,
        *,
        derivative_id: int | None = None,
    ) -> float:
        """Evaluate the slider approximation at a point.

        Uses Equation 7.5 from Ruiz & Zeron (2021):
            f(x) ≈ f(z) + Σ_i [s_i(x_i) - f(z)]

        For derivatives, only the slide containing that dimension contributes.

        Parameters
        ----------
        point : list of float
            Evaluation point in the full n-dimensional space.
        derivative_order : list of int, optional
            Derivative order for each dimension (0 = function value).
            Mutually exclusive with ``derivative_id``.
        derivative_id : int, optional
            Session-local integer returned by ``get_derivative_id()``.
            Mutually exclusive with ``derivative_order``.

        Returns
        -------
        float
            Approximated function value or derivative.
        """
        if not self._built:
            raise RuntimeError("Call build() before eval().")

        derivative_order = self._resolve_derivative_args(
            derivative_order, derivative_id
        )

        is_derivative = any(d > 0 for d in derivative_order)

        if is_derivative:
            # For derivatives, only the slide containing the differentiated
            # dimensions contributes. The pivot_value is constant → its
            # derivative is 0. Cross-group mixed partials (e.g. d²f/dx₀dx₃
            # when x₀ and x₃ are in different slides) are exactly 0 because
            # slides are independent functions of disjoint variable groups.
            active_slides = {
                self._dim_to_slide[d]
                for d, order in enumerate(derivative_order)
                if order > 0
            }
            if len(active_slides) > 1:
                return 0.0

            # Single slide contributes
            slide_idx = active_slides.pop()
            group = self.partition[slide_idx]
            sub_point = [point[d] for d in group]
            sub_deriv = [derivative_order[d] for d in group]
            return self.slides[slide_idx].vectorized_eval(
                sub_point, sub_deriv
            )
        else:
            # Eq 7.5: f(x) ≈ v + Σ [s_i(x_i) - v]
            result = self.pivot_value
            for slide_idx, group in enumerate(self.partition):
                sub_point = [point[d] for d in group]
                sub_deriv = [derivative_order[d] for d in group]
                slide_val = self.slides[slide_idx].vectorized_eval(
                    sub_point, sub_deriv
                )
                result += slide_val - self.pivot_value
            return result

    def eval_multi(
        self, point: list[float], derivative_orders: list[list[int]]
    ) -> list[float]:
        """Evaluate slider at multiple derivative orders for the same point.

        Parameters
        ----------
        point : list of float
            Evaluation point in the full n-dimensional space.
        derivative_orders : list of list of int
            Each inner list specifies derivative order per dimension.

        Returns
        -------
        list of float
            Results for each derivative order.
        """
        return [self.eval(point, do) for do in derivative_orders]

    # ------------------------------------------------------------------
    # Error estimation
    # ------------------------------------------------------------------

    def error_estimate(self) -> float:
        """Estimate the sliding approximation error.

        Returns the sum of per-slide Chebyshev error estimates.
        Each slide's error is estimated independently using the
        Chebyshev coefficient method from Ruiz & Zeron (2021),
        Section 3.4.

        Note: This captures per-slide interpolation error only.
        Cross-group interaction error (inherent to the sliding
        decomposition) is **not** included.

        Returns
        -------
        float
            Estimated interpolation error (per-slide sum).

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        if not self._built:
            raise RuntimeError("Call build() before error_estimate().")
        if self._cached_error_estimate is not None:
            return self._cached_error_estimate
        self._cached_error_estimate = sum(
            slide.error_estimate() for slide in self.slides
        )
        return self._cached_error_estimate

    @property
    def total_build_evals(self) -> int:
        """Total number of function evaluations used during build."""
        return sum(
            math.prod(int(self.n_nodes[d]) for d in group)
            for group in self.partition
        )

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
                f"Evaluation results may differ if internal data layout changed.",
                UserWarning,
                stacklevel=2,
            )

        self.__dict__.update(state)
        self.function = None

        # Ensure fields added in later versions exist (backward compat)
        if not hasattr(self, "_cached_error_estimate"):
            self._cached_error_estimate = None
        if not hasattr(self, "descriptor"):
            self.descriptor = ""
        if not hasattr(self, "additional_data"):
            self.additional_data = None
        if not hasattr(self, "_derivative_id_registry"):
            self._derivative_id_registry = {}
        if not hasattr(self, "_derivative_id_to_orders"):
            self._derivative_id_to_orders = []

    def is_construction_finished(self) -> bool:
        """Return True iff this slider is built and usable."""
        return self._built

    def get_constructor_type(self) -> str:
        """Return the class name."""
        return type(self).__name__

    def get_used_ns(self) -> list:
        """Return the per-dim node count list."""
        return list(self.n_nodes)

    def set_descriptor(self, descriptor: str) -> None:
        """Set a free-form text label on this slider.

        Parameters
        ----------
        descriptor : str
            Label to attach to this slider.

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

    def get_num_evaluation_points(self) -> int:
        """Return the number of points in the evaluation grid (slides only).

        The pivot point's ``f``-evaluation during build is not counted — the
        pivot is a build-time singleton, not a grid point. Equals
        ``sum(prod(n_nodes[d] for d in group) for group in partition)``.

        Returns
        -------
        int
            Total number of slide grid points (excluding the pivot evaluation).
        """
        return int(self.total_build_evals)

    def get_evaluation_points(self) -> np.ndarray:
        """Return the slide evaluation grid lifted into d-D coordinate space.

        Each slide's local grid is returned with off-group dims set to the
        pivot value. The pivot row itself is not included (the pivot is a
        build-time singleton, not a grid point). Returns shape
        ``(get_num_evaluation_points(), num_dimensions)``.

        Returns
        -------
        np.ndarray
            Shape ``(N, num_dimensions)`` where ``N`` equals
            :meth:`get_num_evaluation_points`.
        """
        pivot = np.array(self.pivot_point, dtype=np.float64)
        rows = []
        for slide, group in zip(self.slides, self.partition):
            grid = slide.get_evaluation_points()  # (n_local, len(group))
            full = np.tile(pivot, (len(grid), 1))
            full[:, group] = grid
            rows.append(full)
        return np.concatenate(rows, axis=0)

    def clone(self) -> ChebyshevSlider:
        """Return an independent deep copy of this interpolant.

        All mutable state (slides, descriptor, additional_data) is duplicated.
        Mutating the clone does not affect the original.

        Note
        ----
        Like :meth:`save` / :meth:`load`, the source ``function`` callable is
        not duplicated -- the clone has ``function = None``. All evaluation,
        algebra, serialization, and v0.16 surface methods continue to work;
        only :meth:`build` (which requires a function) does not.

        Returns
        -------
        ChebyshevSlider
            A new instance with deep-copied state.
        """
        import copy
        return copy.deepcopy(self)

    @staticmethod
    def is_dimensionality_allowed(num_dimensions: int) -> bool:
        """Return whether this interpolant class supports the given number of
        dimensions. Returns True for any ``num_dimensions >= 1``. Provided as
        a hook for future per-class capability caps."""
        return isinstance(num_dimensions, int) and num_dimensions >= 1

    def save(self, path: str | os.PathLike) -> None:
        """Save the built slider to a file.

        The original function is **not** saved — only the numerical data
        needed for evaluation. The saved file can be loaded with
        :meth:`load` without access to the original function.

        Parameters
        ----------
        path : str or path-like
            Destination file path.

        Raises
        ------
        RuntimeError
            If the slider has not been built yet.
        """
        if not self._built:
            raise RuntimeError(
                "Cannot save an unbuilt slider. Call build() first."
            )
        from pychebyshev import _binary

        _binary.write_file(path, _binary.write_pickle, self)

    @classmethod
    def load(cls, path: str | os.PathLike) -> ChebyshevSlider:
        """Load a previously saved slider from a file.

        The loaded object can evaluate immediately; no rebuild is needed.
        The ``function`` attribute will be ``None``. Assign a new function
        before calling ``build()`` again if a rebuild is desired.

        Parameters
        ----------
        path : str or path-like
            Path to the saved file.

        Returns
        -------
        ChebyshevSlider
            The restored slider.

        Warns
        -----
        UserWarning
            If the file was saved with a different PyChebyshev version.

        .. warning::

            This method uses :mod:`pickle` internally. Pickle can execute
            arbitrary code during deserialization. **Only load files you
            trust.**
        """
        with open(os.fspath(path), "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(
                f"Expected a {cls.__name__} instance, got {type(obj).__name__}"
            )
        return obj

    # ------------------------------------------------------------------
    # Internal factory for arithmetic operators
    # ------------------------------------------------------------------

    @classmethod
    def _from_slides(cls, source, slides, pivot_value):
        """Create a new slider sharing grid metadata from *source* with new *slides* and *pivot_value*."""
        obj = object.__new__(cls)
        obj.function = None
        obj.num_dimensions = source.num_dimensions
        obj.domain = [list(bounds) for bounds in source.domain]
        obj.n_nodes = list(source.n_nodes)
        obj.max_derivative_order = source.max_derivative_order
        obj.partition = [list(group) for group in source.partition]
        obj.pivot_point = list(source.pivot_point)
        obj.slides = slides
        obj.pivot_value = pivot_value
        obj._dim_to_slide = source._dim_to_slide
        obj._built = True
        obj.descriptor = ""
        obj.additional_data = None
        obj._cached_error_estimate = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []
        return obj

    # ------------------------------------------------------------------
    # Extrusion and slicing
    # ------------------------------------------------------------------

    def extrude(self, params):
        """Add new dimensions where the function is constant.

        Each new dimension becomes its own single-dim slide group with
        ``tensor_values = np.full(n, pivot_value)``, so that
        ``s_new(x) - pivot_value = 0`` for all x (no contribution to
        the sliding sum).  This is the partition-of-unity property:
        the barycentric weights sum to 1, so a constant tensor
        produces the same value for any coordinate.

        Existing slide groups have their dimension indices remapped to
        account for the inserted dimensions.

        Parameters
        ----------
        params : tuple or list of tuples
            Single ``(dim_index, (lo, hi), n_nodes)`` or a list of such
            tuples.  ``dim_index`` is the position in the **output** space
            (0-indexed).  ``n_nodes`` must be >= 2 and ``lo < hi``.

        Returns
        -------
        ChebyshevSlider
            A new, higher-dimensional slider (already built).
            The result has ``function=None``.

        Raises
        ------
        RuntimeError
            If the slider has not been built yet.
        TypeError
            If ``dim_index`` is not an integer.
        ValueError
            If ``dim_index`` is out of range, duplicated, ``lo >= hi``,
            or ``n_nodes < 2``.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._extrude_slice import (
            _make_nodes_for_dim,
            _normalize_extrusion_params,
        )
        from pychebyshev.barycentric import (
            _root_weights,
            compute_differentiation_matrix,
        )

        sorted_params = _normalize_extrusion_params(params, self.num_dimensions)

        domain = [list(b) for b in self.domain]
        n_nodes = list(self.n_nodes)
        pivot_point = list(self.pivot_point)
        partition = [list(g) for g in self.partition]
        slides = [slide.slice([]) for slide in self.slides]

        for dim_idx, (lo, hi), n in sorted_params:
            # Remap partition indices: increment all indices >= dim_idx
            for group in partition:
                for i in range(len(group)):
                    if group[i] >= dim_idx:
                        group[i] += 1

            # Create new 1-dim slide: constant at pivot_value
            new_nodes = _make_nodes_for_dim(lo, hi, n)
            new_weights = _root_weights(new_nodes)
            new_diff_mat = compute_differentiation_matrix(new_nodes, new_weights)
            new_tensor = np.full(n, self.pivot_value)

            new_slide = object.__new__(ChebyshevApproximation)
            new_slide.function = None
            new_slide.num_dimensions = 1
            new_slide.domain = [[lo, hi]]
            new_slide.n_nodes = [n]
            new_slide.max_derivative_order = self.max_derivative_order
            new_slide.nodes = [new_nodes]
            new_slide.weights = [new_weights]
            new_slide.diff_matrices = [new_diff_mat]
            new_slide.tensor_values = new_tensor
            new_slide.build_time = 0.0
            new_slide.n_evaluations = 0
            new_slide._cached_error_estimate = None

            # Add new group and slide
            partition.append([dim_idx])
            slides.append(new_slide)

            # Insert into domain/n_nodes/pivot_point
            domain.insert(dim_idx, [lo, hi])
            n_nodes.insert(dim_idx, n)
            pivot_point.insert(dim_idx, 0.5 * (lo + hi))

        new_ndim = self.num_dimensions + len(sorted_params)

        # Rebuild _dim_to_slide
        dim_to_slide = {}
        for slide_idx, group in enumerate(partition):
            for d in group:
                dim_to_slide[d] = slide_idx

        obj = object.__new__(ChebyshevSlider)
        obj.function = None
        obj.num_dimensions = new_ndim
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj.max_derivative_order = self.max_derivative_order
        obj.partition = partition
        obj.pivot_point = pivot_point
        obj.slides = slides
        obj.pivot_value = self.pivot_value
        obj._dim_to_slide = dim_to_slide
        obj._built = True
        obj.descriptor = ""
        obj.additional_data = None
        obj._cached_error_estimate = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []
        return obj

    def slice(self, params):
        """Fix one or more dimensions at given values, reducing dimensionality.

        Two cases per sliced dimension:

        - **Multi-dim group**: The slide's ``ChebyshevApproximation`` is
          sliced at the local dimension index via barycentric contraction.
          When the slice value coincides with a Chebyshev node, the contraction reduces to an exact ``np.take``
          (fast path).  The dimension is removed from the group.
        - **Single-dim group**: The slide is evaluated at the value,
          giving a constant ``s_val``.  The shift
          ``delta = s_val - pivot_value`` is absorbed into
          ``pivot_value`` and each remaining slide's
          ``tensor_values``, and the group is removed entirely.

        Remaining dimension indices in all groups are remapped downward
        to stay contiguous.

        Parameters
        ----------
        params : tuple or list of tuples
            Single ``(dim_index, value)`` or a list of such tuples.
            ``value`` must lie within the domain for that dimension.

        Returns
        -------
        ChebyshevSlider
            A new, lower-dimensional slider (already built).
            The result has ``function=None``.

        Raises
        ------
        RuntimeError
            If the slider has not been built yet.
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

        # Validate values within domain
        for dim_idx, value in sorted_params:
            lo, hi = self.domain[dim_idx]
            if value < lo or value > hi:
                raise ValueError(
                    f"Slice value {value} for dim {dim_idx} is outside "
                    f"domain [{lo}, {hi}]"
                )

        domain = [list(b) for b in self.domain]
        n_nodes = list(self.n_nodes)
        pivot_point = list(self.pivot_point)
        partition = [list(g) for g in self.partition]
        slides = list(self.slides)
        pivot_value = self.pivot_value

        for dim_idx, value in sorted_params:  # descending order
            # Find which slide group contains dim_idx
            slide_idx = None
            local_dim_idx = None
            for si, group in enumerate(partition):
                if dim_idx in group:
                    slide_idx = si
                    local_dim_idx = group.index(dim_idx)
                    break

            if len(partition[slide_idx]) > 1:
                # Case 1: Multi-dim group — slice the slide's ChebyshevApproximation
                slides[slide_idx] = slides[slide_idx].slice(
                    (local_dim_idx, value)
                )
                partition[slide_idx].remove(dim_idx)
            else:
                # Case 2: Single-dim group — evaluate and absorb
                s_val = slides[slide_idx].vectorized_eval([value], [0])
                delta = s_val - pivot_value

                # Add delta to each remaining slide's tensor_values
                for i in range(len(slides)):
                    if i != slide_idx:
                        slides[i] = ChebyshevApproximation._from_grid(
                            slides[i],
                            slides[i].tensor_values + delta,
                        )

                pivot_value = s_val

                # Remove group and slide
                del partition[slide_idx]
                del slides[slide_idx]

            # Remap all partition indices > dim_idx down by 1
            for group in partition:
                for i in range(len(group)):
                    if group[i] > dim_idx:
                        group[i] -= 1

            del domain[dim_idx]
            del n_nodes[dim_idx]
            del pivot_point[dim_idx]

        new_ndim = self.num_dimensions - len(sorted_params)

        # Rebuild _dim_to_slide
        dim_to_slide = {}
        for si, group in enumerate(partition):
            for d in group:
                dim_to_slide[d] = si

        obj = object.__new__(ChebyshevSlider)
        obj.function = None
        obj.num_dimensions = new_ndim
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj.max_derivative_order = self.max_derivative_order
        obj.partition = partition
        obj.pivot_point = pivot_point
        # Slicing one group can leave other groups untouched. Give the result
        # its own sample values before either slider is modified in place.
        original = set(self.slides)
        obj.slides = [slide.slice([]) if slide in original else slide for slide in slides]
        obj.pivot_value = pivot_value
        obj._dim_to_slide = dim_to_slide
        obj._built = True
        obj.descriptor = ""
        obj.additional_data = None
        obj._cached_error_estimate = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []
        return obj

    # ------------------------------------------------------------------
    # Integration
    # ------------------------------------------------------------------

    def integrate(self, dims=None, bounds=None):
        """Integrate the slider approximation over one or more dimensions.

        Uses the closed-form decomposition of the sliding sum
        ``f(x) ≈ pv + Σ_i [s_i(x_{G_i}) - pv]``.  Each slide's integral
        is computed via :meth:`ChebyshevApproximation.integrate`.

        Full integration (``dims=None``) collapses every dimension and
        returns a scalar.  Partial integration returns a new
        :class:`ChebyshevSlider` over the surviving dimensions, with an
        adjusted pivot value that absorbs the contributions of every
        slide whose group is fully integrated.

        Parameters
        ----------
        dims : int, list of int, or None
            Dimensions to integrate out.  ``None`` integrates every
            dimension and returns a scalar.
        bounds : tuple, list of tuple/None, or None
            Sub-interval bounds for integration.  ``None`` (default)
            integrates over the full domain of each integrated dimension.
            A list of tuples/``None`` provides per-dim bounds with
            positional correspondence to *dims* in caller order.

        Returns
        -------
        float or ChebyshevSlider
            Scalar if every dimension is integrated; otherwise a
            lower-dimensional slider (already built, ``function=None``).

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If any dimension index is out of range/duplicated, or if
            bounds are outside the domain.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import (
            _integration_dims,
            _normalize_bounds,
            _slider_partition_intersect,
        )

        # ------------------------------------------------------------------
        # Normalize dims + bounds
        # ------------------------------------------------------------------
        dims = _integration_dims(dims, self.num_dimensions)

        for d in dims:
            if d < 0 or d >= self.num_dimensions:
                raise ValueError(
                    f"dim {d} out-of-range [0, {self.num_dimensions - 1}]"
                )

        per_dim_bounds = _normalize_bounds(dims, bounds, self.domain)

        # Per-dim integration widths (b - a) for full-domain or sub-interval
        # bounds. ``None`` in per_dim_bounds means full domain.
        dim_to_idx = {d: i for i, d in enumerate(dims)}
        widths = {}
        bounds_for_dim = {}
        for d in dims:
            bd = per_dim_bounds[dim_to_idx[d]]
            a, b = self.domain[d]
            if bd is None:
                widths[d] = b - a
                bounds_for_dim[d] = None
            else:
                widths[d] = bd[1] - bd[0]
                bounds_for_dim[d] = bd

        vol_T = 1.0
        for d in dims:
            vol_T *= widths[d]

        # ------------------------------------------------------------------
        # Classify each slide and compute the new pivot constant
        # (contributions from "full" slides).
        # ------------------------------------------------------------------
        # Per-slide classification: list of dicts.
        slide_info = []
        for slide_idx, group in enumerate(self.partition):
            kind, kept = _slider_partition_intersect(
                group_dims=list(group), integrate_dims=dims
            )
            slide_info.append({"kind": kind, "kept": kept, "group": list(group)})

        # ``pv'`` accumulator. Start with pv * vol_T (the first term).
        pv_new = self.pivot_value * vol_T

        # For each "full" slide: integrate s_i over its full group with the
        # appropriate sub-interval bounds, then compute the contribution.
        # Contribution = vol(T \ G_i) * (I_i - pv * vol(G_i ∩ T))
        # Because integrate_dims ⊇ G_i for "full" slides, vol(G_i ∩ T) is the
        # product of widths over G_i.
        slide_full_integrals = {}  # slide_idx -> I_i
        for slide_idx, info in enumerate(slide_info):
            if info["kind"] != "full":
                continue
            slide = self.slides[slide_idx]
            group = info["group"]

            # Build local-dim list (always all of slide's dims) with bounds.
            local_dims = list(range(len(group)))
            local_bounds = [bounds_for_dim[g] for g in group]

            # If every entry is None, omit bounds for clarity (full domain).
            if all(b is None for b in local_bounds):
                I_i = slide.integrate(dims=local_dims)
            else:
                I_i = slide.integrate(dims=local_dims, bounds=local_bounds)
            slide_full_integrals[slide_idx] = float(I_i)

            # vol(T \ G_i) — widths over dims being integrated but NOT in G_i
            vol_outside = 1.0
            for d in dims:
                if d not in group:
                    vol_outside *= widths[d]

            # vol(G_i ∩ T) for "full" slides equals product of widths over G_i
            vol_group = 1.0
            for d in group:
                vol_group *= widths[d]

            pv_new += vol_outside * (I_i - self.pivot_value * vol_group)

        # ------------------------------------------------------------------
        # Full integration: every group is "full", return scalar.
        # ------------------------------------------------------------------
        if len(dims) == self.num_dimensions:
            return float(pv_new)

        # ------------------------------------------------------------------
        # Partial integration: build new slider over surviving dims.
        # ------------------------------------------------------------------
        # Surviving global dim indices, sorted.
        survive = sorted(d for d in range(self.num_dimensions)
                         if d not in dim_to_idx)
        # global -> new index
        old_to_new = {old: new for new, old in enumerate(survive)}

        new_partition: list[list[int]] = []
        new_slides: list[ChebyshevApproximation] = []

        for slide_idx, info in enumerate(slide_info):
            kind = info["kind"]
            if kind == "full":
                continue  # absorbed into pv_new

            group = info["group"]
            slide = self.slides[slide_idx]

            if kind == "none":
                # Slide passes through. Apply the partition-of-unity shift:
                #   new_tensor = vol_T * tensor + (pv_new - pv * vol_T)
                shift = pv_new - self.pivot_value * vol_T
                new_tensor = vol_T * slide.tensor_values + shift
                new_slide = ChebyshevApproximation._from_grid(slide, new_tensor)
                new_group = [old_to_new[d] for d in group]
            else:
                # Partial: integrate the group's intersection with T.
                # Build local indices (within slide) for dims to integrate.
                local_dims = []
                local_bounds = []
                for local_i, gd in enumerate(group):
                    if gd in dim_to_idx:
                        local_dims.append(local_i)
                        local_bounds.append(bounds_for_dim[gd])

                if all(b is None for b in local_bounds):
                    reduced = slide.integrate(dims=local_dims)
                else:
                    reduced = slide.integrate(
                        dims=local_dims, bounds=local_bounds
                    )

                # Volume of integrated dims OUTSIDE this group (T \ G_i)
                vol_outside = 1.0
                for d in dims:
                    if d not in group:
                        vol_outside *= widths[d]

                # Apply unified rule:
                #   new_tensor = vol_outside * reduced.tensor + (pv_new - pv * vol_T)
                shift = pv_new - self.pivot_value * vol_T
                new_tensor = vol_outside * reduced.tensor_values + shift
                new_slide = ChebyshevApproximation._from_grid(reduced, new_tensor)
                new_group = [old_to_new[d] for d in info["kept"]]

            new_partition.append(new_group)
            new_slides.append(new_slide)

        # ------------------------------------------------------------------
        # Reconstruct slider metadata for surviving dims.
        # ------------------------------------------------------------------
        new_ndim = len(survive)
        new_domain = [list(self.domain[d]) for d in survive]
        new_n_nodes = [self.n_nodes[d] for d in survive]
        new_pivot_point = [self.pivot_point[d] for d in survive]

        # The decomposition is now:
        #   g(y) = pv_new + Σ_j [tilde_s_j(y_{G'_j}) - pv_new]
        # We constructed each tilde_s_j so that its barycentric tensor satisfies
        # tilde_s_j(y) - pv_new = vol_T * (s_j(y) - pv) for "none" slides, or
        # vol_outside * (reduced(y) - pv * vol(G_j ∩ T)) for "partial" slides
        # — exactly what an integrated sliding sum needs (advisor-approved math).
        # That means the slider's *new* pivot constant is pv_new and each new
        # slide tensor evaluates to ``pv_new + (contribution)``.  The unified
        # rule "new_tensor = scale * source_tensor + (pv_new - pv * vol_T)"
        # produces a tensor whose value at any node y is
        #   scale * source(y) + pv_new - pv * vol_T
        # so subtracting pv_new gives scale * source(y) - pv * vol_T, the
        # required contribution of the slide.

        # k_new = number of surviving slides; if zero, this is a scalar
        # (handled above) or a degenerate slider (no slides). The "no slides"
        # case is impossible here because every surviving dim must belong to
        # exactly one (none/partial) slide.
        if not new_slides:
            # Defensive: shouldn't happen given the partition invariant.
            raise RuntimeError(
                "internal error: partial integration produced 0 slides "
                "with surviving dims"
            )

        dim_to_slide = {}
        for si, group in enumerate(new_partition):
            for d in group:
                dim_to_slide[d] = si

        obj = object.__new__(ChebyshevSlider)
        obj.function = None
        obj.num_dimensions = new_ndim
        obj.domain = new_domain
        obj.n_nodes = new_n_nodes
        obj.max_derivative_order = self.max_derivative_order
        obj.partition = new_partition
        obj.pivot_point = new_pivot_point
        obj.slides = new_slides
        obj.pivot_value = pv_new
        obj._dim_to_slide = dim_to_slide
        obj._built = True
        obj.descriptor = self.descriptor
        obj.additional_data = self.additional_data
        obj._cached_error_estimate = None
        obj._derivative_id_registry = {}
        obj._derivative_id_to_orders = []
        return obj

    def _to_1d_chebyshev(self, sliced_1d):
        """Build a 1-D ChebyshevApproximation from a 1-D Slider.

        Evaluates *sliced_1d* at the Type-I Chebyshev nodes of its
        surviving dimension and constructs a ``ChebyshevApproximation``
        via ``from_values``. The result is bit-identical equivalent to
        a direct ``ChebyshevApproximation`` build of the same function
        over the same nodes.

        Parameters
        ----------
        sliced_1d : ChebyshevSlider
            A 1-D Slider (``num_dimensions == 1``).

        Returns
        -------
        ChebyshevApproximation
            1-D Chebyshev approximation matching *sliced_1d*'s values.
        """
        from pychebyshev._extrude_slice import _make_nodes_for_dim

        assert sliced_1d.num_dimensions == 1, (
            f"_to_1d_chebyshev expects a 1-D Slider, got {sliced_1d.num_dimensions}-D"
        )

        n = sliced_1d.n_nodes[0]
        a, b = sliced_1d.domain[0]
        # Type-I Chebyshev nodes in [a, b], ascending order
        cheb_nodes = _make_nodes_for_dim(a, b, n)

        values = np.array([
            float(sliced_1d.eval([float(x)], derivative_order=[0])) for x in cheb_nodes
        ])
        return ChebyshevApproximation.from_values(
            values,
            num_dimensions=1,
            domain=[(float(a), float(b))],
            n_nodes=[int(n)],
        )

    def roots(self, dim=None, fixed=None):
        """Find all roots of the slider along a specified dimension.

        Reduces to a 1-D problem by slicing all other dimensions to
        their fixed values, then delegates to
        ``ChebyshevApproximation.roots()`` (which uses the colleague
        matrix eigenvalue method, Good 1961).

        Parameters
        ----------
        dim : int or None
            Dimension along which to find roots. For 1-D sliders,
            defaults to 0.
        fixed : dict or None
            For multi-D sliders, ``{dim_index: value}`` for **all**
            dimensions except *dim*.

        Returns
        -------
        ndarray
            Sorted real root locations in the physical domain.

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
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        sliced = self.slice(slice_params) if slice_params else self
        cheb_1d = self._to_1d_chebyshev(sliced)
        return cheb_1d.roots()

    def minimize(self, dim=None, fixed=None):
        """Find the minimum value of the slider along a dimension.

        Computes derivative roots to locate critical points, then
        evaluates at all critical points and domain endpoints. For
        multi-D sliders, all dimensions except the target must be
        fixed.

        Parameters
        ----------
        dim : int or None
            Dimension along which to minimize. Defaults to 0 for 1-D.
        fixed : dict or None
            For multi-D, ``{dim_index: value}`` for all other dims.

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
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        sliced = self.slice(slice_params) if slice_params else self
        cheb_1d = self._to_1d_chebyshev(sliced)
        return cheb_1d.minimize()

    def maximize(self, dim=None, fixed=None):
        """Find the maximum value of the slider along a dimension.

        See ``minimize()`` for parameter details. Returns
        ``(max_value, max_location)`` instead.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        sliced = self.slice(slice_params) if slice_params else self
        cheb_1d = self._to_1d_chebyshev(sliced)
        return cheb_1d.maximize()

    def _check_slider_compatible(self, other):
        """Validate that two sliders can be combined arithmetically."""
        from pychebyshev._algebra import _check_compatible
        _check_compatible(self, other)
        if self.partition != other.partition:
            raise ValueError(f"Partition mismatch: {self.partition} vs {other.partition}")
        if self.pivot_point != other.pivot_point:
            raise ValueError(f"Pivot point mismatch: {self.pivot_point} vs {other.pivot_point}")

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __add__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        self._check_slider_compatible(other)
        slides = [
            ChebyshevApproximation._from_grid(s_self, s_self.tensor_values + s_other.tensor_values)
            for s_self, s_other in zip(self.slides, other.slides)
        ]
        return ChebyshevSlider._from_slides(self, slides, self.pivot_value + other.pivot_value)

    def __sub__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        self._check_slider_compatible(other)
        slides = [
            ChebyshevApproximation._from_grid(s_self, s_self.tensor_values - s_other.tensor_values)
            for s_self, s_other in zip(self.slides, other.slides)
        ]
        return ChebyshevSlider._from_slides(self, slides, self.pivot_value - other.pivot_value)

    def __mul__(self, scalar):
        from pychebyshev._algebra import _is_scalar
        if not _is_scalar(scalar):
            return NotImplemented
        s = float(scalar)
        slides = [
            ChebyshevApproximation._from_grid(sl, sl.tensor_values * s)
            for sl in self.slides
        ]
        return ChebyshevSlider._from_slides(self, slides, self.pivot_value * s)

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
        self._check_slider_compatible(other)
        for s_self, s_other in zip(self.slides, other.slides):
            s_self.tensor_values = s_self.tensor_values + s_other.tensor_values
            s_self._cached_error_estimate = None
        self.pivot_value += other.pivot_value
        self._cached_error_estimate = None
        return self

    def __isub__(self, other):
        self._check_slider_compatible(other)
        for s_self, s_other in zip(self.slides, other.slides):
            s_self.tensor_values = s_self.tensor_values - s_other.tensor_values
            s_self._cached_error_estimate = None
        self.pivot_value -= other.pivot_value
        self._cached_error_estimate = None
        return self

    def __imul__(self, scalar):
        from pychebyshev._algebra import _is_scalar
        if not _is_scalar(scalar):
            return NotImplemented
        s = float(scalar)
        for sl in self.slides:
            sl.tensor_values = sl.tensor_values * s
            sl._cached_error_estimate = None
        self.pivot_value *= s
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
            f"ChebyshevSlider("
            f"dims={self.num_dimensions}, "
            f"slides={len(self.partition)}, "
            f"partition={self.partition}, "
            f"built={built})"
        )

    def __str__(self) -> str:
        built = self._built
        status = "built" if built else "not built"
        total_slide_evals = self.total_build_evals
        full_tensor_evals = math.prod(map(int, self.n_nodes))

        max_display = 6

        # Nodes line
        if self.num_dimensions > max_display:
            nodes_str = (
                "[" + ", ".join(str(n) for n in self.n_nodes[:max_display])
                + ", ...]"
            )
        else:
            nodes_str = str(self.n_nodes)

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

        # Pivot line
        if self.num_dimensions > max_display:
            pivot_str = (
                "[" + ", ".join(str(v) for v in self.pivot_point[:max_display])
                + ", ...]"
            )
        else:
            pivot_str = str(self.pivot_point)

        # Partition line
        if len(self.partition) > max_display:
            partition_str = (
                "["
                + ", ".join(str(g) for g in self.partition[:max_display])
                + ", ...]"
            )
        else:
            partition_str = str(self.partition)

        lines = [
            f"ChebyshevSlider ({self.num_dimensions}D, "
            f"{len(self.partition)} slides, {status})",
            f"  Partition: {partition_str}",
            f"  Pivot:     {pivot_str}",
            f"  Nodes:     {nodes_str} "
            f"({total_slide_evals:,} vs {full_tensor_evals:,} full tensor)",
            f"  Domain:    {domain_str}",
        ]

        if built and self.slides:
            lines.append(f"  Error est: {self.error_estimate():.2e}")
            lines.append("  Slides:")
            for i, (group, slide) in enumerate(
                zip(self.partition, self.slides)
            ):
                slide_evals = math.prod(int(self.n_nodes[d]) for d in group)
                lines.append(
                    f"    [{i}] dims {group}: "
                    f"{slide_evals:,} evals, "
                    f"built in {slide.build_time:.3f}s"
                )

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
