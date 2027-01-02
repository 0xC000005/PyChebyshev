# Release notes

What changed in each release of PyChebyshev.

## 0.23.0 - 2027-01-02

Seven new features, and fixes for models that could be wrong without saying so. Three things to do when you upgrade:

- Build tensor trains and models with automatic node counts again.
- Compute Sobol indices again.
- Check functions that use NumPy methods on a single input. See "Other changes".

### Wrong answers fixed

Build these models again. A saved model keeps its old values.

- **Tensor trains.** A cross build could report success while it disagreed with a value it had already sampled. It now
  checks the fit against every sampled value, goes on if one disagrees, and warns if it runs out of sweeps.
  A wrong fit can still pass if no sample shows the error.
- **Automatic node counts.** The two points that check the finished fit had related coordinates, so a function such as
  T3(x) T3(y) (x - y - z + w) passed with an error of 1 in 8 of its 24 input orders. The coordinates are now independent. On a
  very narrow domain such a point could also land on an endpoint.
- **NumPy bounds and knots.** Bounds, knots and pivots of type `float32` or a small integer type moved the nodes, and the
  same model gave other values after a `.pcb` save. They are now converted to `float` on entry. Messages and
  `domain` show `80.0` where you passed `80`.

These results change without a new build:

- **Roots of a spline.** Two roots close to a knot, one on each side, were merged into one. Only a root at the knot
  itself, which both pieces find, is merged now.
- **Integrals over a small part of a wide domain** lost digits. The integral of 1 over [0, 1] on a domain of [0, 1e12]
  was 0.99998.
- **Sliders with one group** lost small values when the value at the pivot was large.
- **Adding splines.** Splines are refused if an end differs by a large part of the first or last piece. The result used
  to depend on the order of the two.
- **`spline.extrude([])`** shared its values with the original, so `*=` on the result changed both.

### Sobol indices changed

**Compute them again.** `sobol_indices()` now treats every input as uniform on its domain, so the indices and the variance
both change. Before, inputs fell near the ends of each interval more often, so adding a knot changed the result and could
change which input ranked first. To get the old numbers from a model without knots, pass
`scipy.stats.arcsine(lo, hi - lo)` for each input.

### New

- **Many points per call.** With `vectorized=True`, your function gets an array with one point per row and returns one
  value per row. A NumPy function is then called a few times instead of thousands of times. All four classes take it, and
  so do `ChebyshevSpline.auto_knots()` and `ChebyshevTT.with_auto_order()`. See
  [Many points per call](https://0xc000005.github.io/PyChebyshev/user-guide/slow-builds/#vectorized).
- **Several outputs.** A function for `ChebyshevApproximation` can return a flat array of numbers, such as one price per
  strike. It is still called once per node. `eval()` returns all of them, and `output(j)` returns a model of one.
  `from_values()` takes the outputs on an extra last axis. See
  [Several outputs](https://0xc000005.github.io/PyChebyshev/getting-started/#several-outputs).
- **Named check points.** `build(check_points=[[...], ...])` names points that a few random checks can miss, such as a
  narrow peak. It works on `ChebyshevTT`, on `ChebyshevTT.with_auto_order()`, and on `ChebyshevApproximation` with
  automatic node counts. See
  [Name the points that matter](https://0xc000005.github.io/PyChebyshev/user-guide/tensor-train/#check-points).
- **Your own input distributions.** `sobol_indices(distributions)` takes one `scipy.stats` distribution per input. See
  [Which inputs matter](https://0xc000005.github.io/PyChebyshev/user-guide/adaptive-refinement/#distributions).
- **Fit existing results.** `ChebyshevApproximation.from_samples(points, values, domain, degree)` fits results at scattered
  points by least squares. See
  [Fit existing results](https://0xc000005.github.io/PyChebyshev/user-guide/from-values/#scattered).
- **Solve for an unknown function.** `ChebyshevApproximation.basis(points, derivative_order)` returns the matrix that turns
  values on the grid into values or derivatives at any points. An equation for a function then becomes a linear system.
  `function` may be `None` with `defer_build=True`. See
  [Solve for an unknown function](https://0xc000005.github.io/PyChebyshev/user-guide/solve-equations/).
- **Ladders.** `eval_grid(axes)` evaluates every combination of the given coordinates. It works on all four classes and is
  fast on `ChebyshevApproximation`. See [Ladders](https://0xc000005.github.io/PyChebyshev/getting-started/#ladders).
- **Several derivatives in one pass.** `eval_batch()` takes a list of orders and returns one column per order. Tensor
  trains share the work between them: with 20 inputs, the price and all 20 deltas take 2.3 times as long as the price
  alone. `eval_multi()` on a tensor train shares it too. See
  [Every first derivative of a whole book](https://0xc000005.github.io/PyChebyshev/user-guide/tensor-train/#several-derivatives).

### Other changes

- **Your function now always gets a list of Python floats**, unless you set `vectorized=True`. Dense models, splines and
  sliders used to pass NumPy floats. NumPy methods such as `x[0].clip(0, 1)` no longer work, and `1 / x[0]` at zero
  raises `ZeroDivisionError`.
- A derivative of a dense model at one point takes about as long as the value. It used to take longer for the later inputs.
- `ChebyshevTT.reorder()` gives a `RuntimeWarning` if `max_rank` is too small for the new order.
- After `with_auto_order()`, `total_build_evals` counts the calls of all its builds, not only of the one it returns.
- With automatic node counts, the value on an input with one fixed node no longer counts as an error. A constant
  used to run to `max_n` and warn.
- `plot_convergence(max_n=2)` builds with two nodes. It used to start at four.

### Documentation

The [site](https://0xc000005.github.io/PyChebyshev/) has a new layout, with fewer and shorter pages. Release notes are now on the site.
These pages are gone, or lost a part:

| Old page | Now in |
|---|---|
| Roadmap | [Plans for the library](https://0xc000005.github.io/PyChebyshev/#what-is-next) for plans, this page for history |
| Usage Patterns | [Get started](https://0xc000005.github.io/PyChebyshev/getting-started/) |
| Ergonomics | [Passing data to your function](https://0xc000005.github.io/PyChebyshev/getting-started/#passing-data-to-your-function), [Compute Greeks](https://0xc000005.github.io/PyChebyshev/user-guide/greeks/) for derivative IDs, [Save and load](https://0xc000005.github.io/PyChebyshev/user-guide/serialization/) for labels and copies |
| Error-Driven Construction | [Automatic node counts](https://0xc000005.github.io/PyChebyshev/user-guide/error-estimation/#automatic-node-counts) |
| Special Points | [Split at a kink](https://0xc000005.github.io/PyChebyshev/user-guide/spline/) |
| Extrusion & Slicing | [Combine trades](https://0xc000005.github.io/PyChebyshev/user-guide/algebra/#different-inputs) |
| Tensor Train Algebra | [Combine trades](https://0xc000005.github.io/PyChebyshev/user-guide/algebra/) and the [API](https://0xc000005.github.io/PyChebyshev/api/reference/) |
| Build & Diagnostics | [Parallel builds](https://0xc000005.github.io/PyChebyshev/user-guide/slow-builds/#parallel-builds) and [Plots](https://0xc000005.github.io/PyChebyshev/user-guide/error-estimation/#plots) |
| Adaptive Refinement: `auto_knots()` and `with_auto_order()` | [Find the kinks](https://0xc000005.github.io/PyChebyshev/user-guide/spline/#find-kinks) and [Input order](https://0xc000005.github.io/PyChebyshev/user-guide/tensor-train/#input-order). The old page now covers Sobol indices only |

Some statements on the old pages were wrong or easy to miss:

- **Spline error.** The printed formula is not an upper limit on the error. Compare the model with your
  function at test points.
- **Automatic node counts.** A build stops when the last coefficients are small and the fit also matches your
  function at points between the nodes. The old page said that real pricing functions cannot fool this. They
  can: a narrow feature can fall between those points.
- **Tensor trains.** `error_estimate()` shows whether there are enough nodes. It does not see the error
  from a `max_rank` that is too small, and it is not an upper limit.
- **Adding models.** Different grids raise `ValueError`, different model types raise `TypeError`, and a model
  that is not built raises `RuntimeError`. The old page named only `ValueError`.

## 0.22.0 - 2027-01-01

### Upgrading

Most methods changed their arguments or names, so that all four classes work the same way.
Old calls raise an error. The changes in the first list do not, so check those first.

#### Different results without an error

- **Rebuild models with automatic node counts.** Version 0.21.1 could accept an inaccurate fit and
  report zero error, especially for even or odd functions. A `.pcb` file keeps the old samples,
  so loading one does not help. Builds can now choose more nodes and call the function more often.
  `n_evaluations` includes the calls that check the fit.
- `roots()` no longer reports an endpoint when the root lies just outside the domain.
- **Recompute integrals with unsorted `dims` and `bounds`.** `integrate()` paired the bounds with
  the wrong dimensions. They now pair in the order you give them.
- **Recompute Sobol results.** The variance is now that of inputs that follow the arcsine
  distribution on each interval. To convert old dense or TT variances, divide by π^d for d
  dimensions. For a spline with one piece, also divide by the domain volume. For splines with
  several pieces the indices change too, because they ignored differences between pieces.
- `n_nodes` and `domain` of a `ChebyshevTT` from `reorder()` or `with_auto_order()` are in your order
  of the dimensions. They used to be in the order of `dim_order`. `get_evaluation_points()`
  lists its rows in your order too, as `to_dense()` does.
- `+=`, `-=`, `*=` and `/=` change a `ChebyshevTT` itself, as on the other classes. They used to
  make a new model, so other variables that refer to the same model now see the change.
- Slices, extrusions, partial integrals, sums and multiples of a `ChebyshevTT`, and partial integrals
  of a `ChebyshevSlider`, start without a `descriptor`, as on the other classes.
- `build()` prints nothing by default. Pass `verbose=True` to see its progress.
- The function gets the point only. If its second parameter has a default, it now keeps that
  default. Setting `model.additional_data` has no effect.
- `error_estimate()` uses the larger of the last two coefficients. It was close to
  zero for even and odd functions on some grids, whatever the true error. It is
  now higher for many smooth functions. An automatic model keeps the estimate that was checked
  against its threshold until it is saved as binary or combined with another.
- TT-Cross gives different fits, ranks and call counts for the same seed. `ChebyshevTT.build()` uses
  seed 0 by default, so results repeat. Pass `seed=None` for a random start.
- `ChebyshevTT.eval_multi()` differentiates the interpolant exactly instead of
  using finite differences. Rounding error could previously swamp high-order
  mixed derivatives, and points near the domain edge were shifted inward.
- `ChebyshevTT.from_values()` allows at least 10 ranks by default. The limit used to be the
  largest node count, which was too low on small grids.
- `ChebyshevTT.with_auto_order()` searches on a finished model, so it needs two or three builds
  instead of one per trial. It can choose another order than before.
- `ChebyshevSpline.auto_knots()` scans five lines per dimension when there are two or more
  inputs, and ignores kinks whose position depends on other inputs.
- `ChebyshevSpline.roots()` also reports a knot where the function jumps to the opposite sign.
- `ChebyshevSpline.get_used_ns()` returns the node counts of every piece after an automatic
  build, and printing the spline shows their range. Both used to show `None`.

#### Removed and renamed

| Old call | New call |
|---|---|
| `def f(x, data)` | `def f(x)` |
| `additional_data=data` | `functools.partial(f, data=data)` or a closure as the function |
| `ChebyshevApproximation(f, 2, domain, n_nodes)`, and the same on the other classes | `ChebyshevApproximation(f, domain, n_nodes)` |
| `num_dimensions=2` | Leave it out. It is the length of `domain`, and stays as a property |
| Options by position, such as `ChebyshevTT(f, 5, domain, n_nodes, 15)` | By name: `ChebyshevTT(f, domain, n_nodes, max_rank=15)` |
| `build(False)`, `build(True)` | `build()`, `build(verbose=True)` |
| `vectorized_eval(x, order)` | `eval(x, order)`, or `eval(x)` for the value |
| `vectorized_eval_batch(points, order)` | `eval_batch(points, order)`, or `eval_batch(points)` |
| `vectorized_eval_multi(x, orders)` | `eval_multi(x, orders)` |
| `fast_eval(x, order)` | `eval(x, order)` |
| `barycentric.barycentric_derivative_analytical(...)` | `eval(x, order)` |
| `nodes(2, domain, n_nodes)` | `nodes(domain, n_nodes)` |
| `ChebyshevSpline.nodes(2, domain, n_nodes, knots)` | `ChebyshevSpline.nodes(domain, n_nodes, knots)` |
| `from_values(tensor_values, 2, domain, n_nodes)` | `from_values(values, domain)` |
| `ChebyshevSpline.from_values(piece_values, 2, domain, n_nodes, knots)` | `ChebyshevSpline.from_values(values, domain, knots)` |
| `ChebyshevSpline.auto_knots(f, 2, domain)` | `ChebyshevSpline.auto_knots(f, domain)` |
| `ChebyshevTT.with_auto_order(f, 5, domain, n_nodes)` | `ChebyshevTT.with_auto_order(f, domain, n_nodes)` |
| `with_auto_order(..., method=...)` | Leave it out. There is one search |
| `integrate(dims=[0, 1])` with every dimension | `integrate()` |
| `integrate(dims=[0, 1], bounds=bounds)` with every dimension | `integrate(bounds=bounds)`, with one entry per dimension in order |
| `model.nodes`, the node arrays of a dense model | `model.node_arrays` |
| `get_descriptor()` | `descriptor` |
| `set_descriptor("text")` | `descriptor = "text"` |
| `get_max_derivative_order()` | `max_derivative_order` |
| `get_error_threshold()` | `error_threshold` |
| `is_construction_finished()` | `built` |
| `get_used_ns()` on dense models, sliders and tensor trains | `n_nodes` |
| `ChebyshevTT.build(method='als')` | `build(method='svd')`, which is much faster and about as accurate |
| `ChebyshevTT.run_completion()` | Build again with a larger `max_rank` |
| `pip install pychebyshev[jit]` | `pip install pychebyshev` |
| The sample Rust and Julia readers in `readers/` | Write one from the [format description](https://0xc000005.github.io/PyChebyshev/user-guide/binary-format/) or the C example |

#### Saved files

- **Pickles from 0.21.1 or older raise `ValueError`.** Build the model again. A dense
  model, or a spline with one node count per dimension, can also be loaded with the old version and
  saved with `format='binary'`. Splines with separate node counts for each piece cannot. Old `.pcb`
  files still load. First read the note on automatic node counts above.
- Releases up to 0.21.1 cannot use new pickles.

### Added

- All four classes have `eval()`, `eval_batch()`, `eval_multi()` and `get_derivative_id()` with the
  same arguments. New are batches on `ChebyshevSlider`, and derivatives in `eval()` and
  `eval_batch()` and derivative IDs on `ChebyshevTT`. Without a derivative order, the result is the value.
- `eval_batch()` accepts a flat array when the model has one input.
- `build()` returns the model, so `model = ChebyshevApproximation(f, domain, n_nodes).build()` works.
- `slice(0, 0.5)` works as well as `slice((0, 0.5))`.
- `ChebyshevSpline.nodes()` and `from_values()` accept different node counts on each side of a knot.
- `ChebyshevTT.with_auto_order()` takes a `seed`.
- Printing a model shows its `descriptor`.
- When your function returns NaN or infinity, the error names the point.
- `ChebyshevTT.cross_diagnostics` records the residuals of a TT-Cross build and why it stopped.
- `ChebyshevTT` gives a `RuntimeWarning` when a build misses its tolerance. So do
  `build(method='svd')` and `from_values()` when `max_rank` is too small for the tolerance.
  They used to return a poor fit silently.

### Changed

Requirements and files:

- Python 3.11 or newer is required. CI also tests 3.14 and 3.15.
- SciPy 1.13 or newer is required. Older versions do not support NumPy 2.
- Pickled dense, spline and slider models no longer
  store weights or differentiation matrices, which were already recalculated on load.
  A 200-node model shrinks from 325 KB to 4 KB.

Inputs that now raise an error:

- **Breaking change.** `integrate()` raises `ValueError` for a dimension given twice in `dims`. It used
  to count once.
- **Breaking change.** All constructors, `from_values()` and `nodes()` raise `ValueError` for
  reversed, empty, infinite or NaN domain bounds.
- **Breaking change.** All constructors raise `ValueError` when the domain, node counts,
  knots or pivot do not have one entry per dimension, and when a knot is repeated.
- **Breaking change.** Every evaluation method raises `ValueError` for a point that is outside
  the domain, not finite or of the wrong length. Such points used to be extrapolated.
- **Breaking change.** `ChebyshevSpline.eval_batch()` raises `ValueError` for a derivative along a
  dimension that sits on a knot, as `eval()` does. It used to return the slope on the right.
- **Breaking change.** Every evaluation method raises `ValueError` for a derivative order that is
  not an integer from 0 to `max_derivative_order`. Negative orders used to return the function
  value. To use orders above 2, pass a larger `max_derivative_order` to the constructor. After
  `auto_knots()`, `with_auto_order()` or loading a `.pcb` file, set `model.max_derivative_order`.
- **Breaking change.** `error_threshold` must be positive and finite, and `max_n` must be an
  integer of at least 3. Values such as `0`, `inf` and `16.0` used to run and now raise `ValueError`.
- **Breaking change.** An automatic build raises `ValueError` when the function returns NaN or
  infinity at a point that checks the fit.
- **Breaking change.** TT-Cross raises `ValueError` unless `tolerance` is positive and finite.
- **Breaking change.** Arithmetic and TT inner products accept two domains only when they are
  equal up to rounding. Use identical bounds for models you want to combine.

Faster:

- `eval_batch()` evaluates points together on dense models and splines. It is
  about 20 times faster with up to three inputs, and 3 times faster on an 11⁵ grid. A batch of
  one point is slower than before, so use `eval()` for single points.
- `eval()` on a dense model is as fast as `vectorized_eval()` was, and supports orders above 2.
  So does `ChebyshevTT.eval_multi()`.
- Dense `sobol_indices()` is 20 to 50 times faster on grids of more than 100,000 points.
- Dense `error_estimate()` is about 100 times faster for five inputs with 11 nodes each.
- Automatic sizing checks a fit faster.
- `ChebyshevTT.inner_product()` costs O(d n r³) instead of O(d n r⁴).
- Builds with `n_workers` send points to the workers in chunks. Cheap functions no longer spend
  most of the build on messages between processes.
- `plot_convergence()` now doubles the node count, as documented, instead of adding two each
  time. A default sweep of a 3-D function makes about 300,000 calls instead of 2.2 million.

### Removed

The table under [Upgrading](#upgrading) lists the removed methods and arguments. Also gone are:

- The optional Numba support, deprecated since 0.3.0.
- The MoCaX comparison and baseline scripts at the repository root. They remain in the
  Git history at commit `606015b`. Matching MoCaX is no longer a goal.

### Fixed

Dense models and splines:

- Evaluation next to a node no longer gives NaN or infinity. Nor do grids with many nodes on a very
  narrow or very wide interval, such as 128 nodes on [0, 0.001].
- On narrow intervals, points close to a node or a knot are no longer treated as if they were on it.
- `ChebyshevSpline.integrate()` over some of the axes works when automatic pieces
  have different node counts. It used to raise `ValueError`.
- Splines with automatic or per-piece node counts can be added and subtracted.
  Automatic splines whose pieces share one size can be saved as binary.
- `ChebyshevSpline.auto_knots()` puts knots on the kinks. They were on the nearest scan
  point, which limited accuracy. Neighbouring kinks no longer merge into one
  knot, and straight lines no longer get knots from rounding. It also accepts a `Domain`.
- `ChebyshevSpline.eval_multi()` returned an empty list when derivative orders
  came from a generator. It now returns every requested result.
- `ChebyshevApproximation.set_original_function_values()` works on a model made without
  `defer_build=True`. It used to leave a model that could not be evaluated or built.

Sliders:

- `ChebyshevSlider` no longer gives wrong values when the function changes the point it is
  given. The pivot itself could move.
- Scaling a sliced or extruded slider, or an empty slice of a spline, no longer changes its parent.
- A slider build raises `ValueError` for a non-finite pivot value before it samples the slides.
- A slider built with a tuple partition can be combined with one built with lists.
- Printing a slider shows the exact size of the full grid, however large.

Tensor trains:

- TT-Cross works on grids with more than 2⁶³ points. On such grids `to_dense()`,
  `get_evaluation_points()` and `build(method='svd')` raise `OverflowError` (issue #24).
- TT-Cross finds more functions with weak interactions between inputs, and uses its remaining
  sweeps when the final check rejects a fit. On one test function, misses fell from 7 to 0 in
  100 seeds.
- `ChebyshevTT.with_auto_order()` could return a smaller model that had missed the
  tolerance instead of an accurate one.
- `ChebyshevTT.reorder()` keeps the accuracy of the fit when the rank cap is active.
  The error could grow several hundred times.
- A model from `reorder(max_rank=...)` keeps that cap. Adding zero to it could change
  its values.
- Rebuilding a reordered or auto-ordered `ChebyshevTT` after assigning `function` uses the
  caller's axis order. It used to return wrong values. After `with_auto_order()`, `function` is
  the original callable.
- Adding or subtracting `ChebyshevTT` models keeps small terms. The left model's tolerance
  set what was dropped, so `a + b` could lose a derivative that `b + a` kept.
- `ChebyshevTT.error_estimate()` scales with the function. It could be far too large
  when function values were small.
- `ChebyshevTT.sobol_indices()` stays accurate when a function has a large constant
  offset. Indices could be wrong, or all zero, once the offset was about 10⁸
  times larger than the variation.
- `ChebyshevTT.tt_ranks` is right after `orth_left()` and `orth_right()`, which can lower ranks.
- `ChebyshevTT.extrude()` raises `ValueError` for an interval that is not finite.
- Plots of a reordered `ChebyshevTT` use the bounds of the caller's axes.

All models:

- Automatic sizing no longer grows to `max_n` with a false warning when the function changes the
  point it is given.
- `sobol_indices()` returns zeros for a constant, on dense models and splines. Rounding noise
  could previously be reported as up to 100% sensitivity.
- Models copy the domain, node counts, knots, partition and values you pass in. Changing those
  lists after construction used to change the results.
- When the function fails during a rebuild with fixed node counts, the model keeps its previous
  fit. A failed automatic build leaves the model unbuilt.
- Models made by arithmetic, slicing, extrusion or integration can be rebuilt after you assign
  `function`. They used to raise `AttributeError`.
- `build()` on a `ChebyshevSlider` or `ChebyshevTT` without a function, such as a loaded one, raises
  the same `RuntimeError` as on the other classes. It used to raise an unrelated `TypeError`.
- `get_evaluation_points()` and `get_num_evaluation_points()` say "Call build() first" when the grid
  is not known yet. They used to raise unrelated errors.
- Scaling or negating a model that is not built raises `RuntimeError`. A scaled `ChebyshevSlider`
  claimed to be built but could not be evaluated; dense models and splines failed with an
  unrelated error.
- `slice()`, `integrate()`, `roots()`, `minimize()` and `maximize()` raise `ValueError` for a NaN
  value or bound. They used to return NaN or fail with an unrelated error.
- `roots()`, `minimize()` and `maximize()` never return a location just outside the domain.
- `roots()` keeps close roots apart on narrow domains.
- `from_values()` accepts a `Domain`, and `nodes()` a `Domain` and an `Ns`, on every class that
  has them.
- Type hints accept what the guides use: lists or tuples for domains, node counts, points and
  derivative orders, and `Domain`, `Ns` and `SpecialPoints` where they work.
- `plot_2d_contour(ax=...)` no longer opens an extra empty figure.

Files:

- An error while a model is being converted for saving leaves the existing file intact. A crash or
  a full disk during the write can leave a partial file.
- Binary saves raise `ValueError` when a value is not finite.
- Loading a malformed `.pcb` file raises `ValueError` when a domain bound is not finite or a count
  is larger than the file. It used to load a broken model, or fail with `OverflowError` or
  `MemoryError`.
- The `.pcb` specification states the node order, the piece rules and what a valid file holds.
  A reader that used the usual node formula mirrored every axis.
- The C example reader for `.pcb` files works on very wide and very narrow domains, where it
  printed NaN. It rejects files with wrong node counts instead of crashing.

Guides:

- Corrected claims about dense evaluation cost, convergence at kinks, tuning `max_rank`, choosing
  inputs by total-order Sobol index, slider errors far from the pivot, and which operations
  `ChebyshevTT` supports. The `.pcb` example now saves the binary format.
- The rootfinding guide says that roots where the function only touches zero can be missed.

## 0.21.1 - 2026-04-27

### Added

- `ChebyshevTT.sobol_indices()` — first-order and total-order Sobol
  sensitivity indices computed natively by contracting through the TT
  coefficient cores. O(d · n · r²) per dim, no dense materialization.
  Mirrors v0.20 `ChebyshevApproximation.sobol_indices` API; keys are
  user-frame dim indices regardless of internal `_dim_order`.

### Fixed

- `ChebyshevTT.roots()`/`minimize()`/`maximize()` previously validated
  `fixed` values against the storage-frame domain instead of the
  user-frame physical domain. Under `with_auto_order()` or `reorder()`
  with non-uniform per-dim domains, this could raise misleading errors
  or accept invalid inputs. Now validates against user-frame domain.
- `ChebyshevTT.inner_product()` previously returned a meaningless
  Frobenius product when `self._dim_order != other._dim_order`, with
  no error. Now raises `ValueError` with a `reorder()` alignment hint,
  matching v0.20.1 binary algebra behavior.
- `ChebyshevTT.get_evaluation_points()` previously returned columns in
  storage order, breaking `eval(get_evaluation_points()[i])` for any
  TT with non-identity `_dim_order`. Now returns columns in user-frame
  order.
- `ChebyshevTT.eval_multi()` previously mutated `self._dim_order` via
  try/finally, racing under concurrent calls (issue #19). Now uses a
  private `_eval_storage_frame` helper with no mutation.
- `ChebyshevTT.integrate()` error messages on out-of-domain bounds
  previously referenced the storage-frame dim index instead of the
  user-frame index passed by the caller (issue #20). Now references
  the user-frame index.
- `_algebra._check_compatible` previously raised "Domain mismatch"
  when comparing two interpolants with mixed `tuple` vs `list` domain
  syntax even when bounds were numerically identical (issue #22). Now
  uses `np.allclose` for comparison.

### Performance

- `vectorized_eval_batch` now hoists the differentiation matrix matmul
  outside the per-point loop. Significant speedup for derivative
  batch evaluations on large point sets.
- `_calculus._optimize_1d` (used by all four classes' `minimize/maximize`)
  now uses a single vectorized barycentric evaluation over critical
  points + endpoints instead of a Python list comprehension.

### Notes

- Closes the v0.20+v0.20.1 `_dim_order` cluster on `ChebyshevTT`.
  All TT methods that read `self.domain[d]` or `self.n_nodes[d]` now
  consistently translate user-frame indices to storage-frame
  internally.
- No breaking API changes: all "Fixed" items change wrong behavior to
  correct behavior. The `inner_product` strict-mode raises on mismatched
  `_dim_order` (previously silently returned wrong numbers), which is
  a behavior change in the failure path only.

## 0.21.0 - 2026-04-27

### Added
- `ChebyshevSlider.roots(dim, fixed)` — find all roots along `dim` with other dims fixed
- `ChebyshevSlider.minimize(dim, fixed)` — find global minimum along `dim`
- `ChebyshevSlider.maximize(dim, fixed)` — find global maximum along `dim`
- `ChebyshevTT.roots(dim, fixed)` — same, for ChebyshevTT (user-frame `dim`, transparent under `_dim_order`)
- `ChebyshevTT.minimize(dim, fixed)` — same, for ChebyshevTT
- `ChebyshevTT.maximize(dim, fixed)` — same, for ChebyshevTT

### Notes
- Closes the calculus parity gap promised since v0.17. All four public
  classes (`ChebyshevApproximation`, `ChebyshevSpline`, `ChebyshevSlider`,
  `ChebyshevTT`) now support the full calculus surface: `integrate`,
  `roots`, `minimize`, `maximize`.
- Implementation reuses the existing 1-D primitives in `_calculus.py`
  (`_roots_1d`, `_optimize_1d`) — no new math.
- Mirrors v0.9 `ChebyshevApproximation`/`ChebyshevSpline` semantics:
  multi-D requires `fixed={d: v, ...}` for all dims except target.
- Under `ChebyshevTT.with_auto_order()` / `reorder()` (v0.20+), the
  user-frame `dim` and `fixed` keys translate to storage frame
  transparently via `slice()` and `to_dense()`.

## 0.20.1 - 2026-04-27

### Fixed — TT `_dim_order` Full Threading

- `ChebyshevTT.eval_multi()`, `slice()`, `extrude()`, `to_dense()`, partial
  `integrate(dims=...)`, and unary algebra (`__neg__`, scalar `__mul__`,
  `__rmul__`, `__truediv__`, `__imul__`, `__itruediv__`) now correctly
  thread `_dim_order` through their implementations. The v0.20
  `NotImplementedError` guards on these methods are removed; users with
  TTs built via `with_auto_order` can now use the full surface
  transparently.
- Binary algebra (`__add__`, `__sub__`, `__iadd__`, `__isub__`) now
  succeeds when both operands share the same `_dim_order`, with the
  result inheriting that order. Mismatched `_dim_order` raises
  `ValueError` (instead of v0.20's `NotImplementedError`) with a hint
  pointing at `reorder()`.

### Added

- `ChebyshevTT.reorder(new_order, *, max_rank=None, tolerance=None)` —
  realign storage to a target permutation via TT-swap (adjacent-axis
  SVDs in coefficient space). Functional API; returns a new TT.
  Accepts `max_rank=` and `tolerance=` overrides for swap-time SVD
  truncation. Used as the explicit alignment escape hatch for binary
  algebra between TTs of different `dim_order`.
- New private helper `_tt_swap_adjacent()` in `_algebra.py`.
- `compare_v0201_dim_threading.py` — repo-root script demonstrating
  the full TT surface working under non-identity `dim_order`.

### Tests

- New `tests/test_v0201_dim_threading.py` (~40 tests).
- `tests/test_v020_adaptive_refinement.py::TestDimOrderGuards` updated:
  guard tests flipped from "raises NotImplementedError" to "now works".

## 0.20.0 - 2026-04-26

### Added — Adaptive Refinement + Cross-Language Interop

- `ChebyshevSpline.auto_knots(f, num_dim, domain, ...)` classmethod — auto-place knots at function kinks via curvature-spike scan. Heuristic; tunable via `threshold_factor`, `max_knots_per_dim`, `n_scan_points`.
- `sobol_indices()` instance method on `ChebyshevApproximation` and `ChebyshevSpline` — returns first-order and total-order Sobol sensitivity indices computed directly from spectral coefficients (no Monte Carlo, no extra function evals).
- `ChebyshevTT.with_auto_order(f, ...)` classmethod — heuristic dimension reordering (greedy-swap or random) to minimize TT rank. New `dim_order` property; eval/save/load handle permutation transparently. `__setstate__` backfill for pre-v0.20 pickles.
- **Reference `.pcb` readers in Rust and Julia** — `readers/rust/` (Cargo crate `pcb_reader`) and `readers/julia/` (Pkg package `PCBReader`). Both ship as standalone projects within this repo. They parse the v0.14 `.pcb` format spec and return interpolant data; evaluation is left to the consumer.
- New private helper `_sensitivity.py` with `_compute_sobol_from_coeffs()`.
- New `tests/fixtures/*.pcb` files (generated by `scripts/generate_test_fixtures.py`) shared across Python/Rust/Julia test suites.

**Beyond MoCaX:** auto-knot detection, Sobol indices, and TT dim reordering are PyChebyshev-unique adaptive features. The cross-language readers deliver on the v0.14 portability promise.

### Known limitations (planned for v0.20.1)

- `ChebyshevTT.with_auto_order()` produces a TT whose permuted `_dim_order` is
  only threaded through `eval()` and full `integrate()`. Other methods —
  `eval_multi()`, `slice()`, `extrude()`, `to_dense()`, partial `integrate()`,
  `__add__`/`__sub__` (when the two TTs have mismatched `_dim_order`) — raise
  `NotImplementedError` (or `ValueError` for algebra mismatch) when called on a
  `with_auto_order` result with non-identity dim permutation. This avoids silent
  wrong-results bugs. Full threading planned for v0.20.1.
- `ChebyshevApproximation._build_fixed_grid()` now raises `ValueError` if the
  user-supplied function returns NaN or Inf at any grid point, preventing
  subsequent calls from silently using corrupt `tensor_values`.
- `_compute_sobol_from_coeffs()` now raises `ValueError` if the input
  coefficient tensor contains NaN or Inf.

## 0.19.0 - 2026-04-26

### Added — Build & Diagnostics

- `n_workers=` keyword-only constructor kwarg on `ChebyshevApproximation` and `ChebyshevSpline` for parallel function evaluation at build time via `concurrent.futures.ProcessPoolExecutor`. `None` (default) = sequential, `-1` = `os.cpu_count()`, positive int = pool size. Function and `additional_data` must be picklable.
- `verbose=2` opt-in tqdm progress bars on `ChebyshevSpline.build()`, `ChebyshevSlider.build()`, and `ChebyshevTT.build()` (TT-Cross sweeps). Existing `verbose=True/False` behavior unchanged.
- `ChebyshevApproximation.plot_convergence(target_error=None, max_n=64, ax=None)` — builds at increasing N, plots error decay on log-y axis with optional target line.
- `plot_1d(ax=None, n_points=200, fixed=None)`, `plot_2d_surface(...)`, `plot_2d_contour(...)` instance methods on all four classes. Use `fixed=` to constrain dimensions when the source has more dims than the plot needs.
- New optional dependency group `pychebyshev[viz]` (matplotlib + tqdm). Plot methods raise `ImportError` with install hint when used without the group; tqdm fallback emits a warning.
- New private helpers: `_progress.py`, `_parallel.py`, `_viz.py`.

**Beyond MoCaX:** MoCaX has neither parallel build nor visualization helpers.

## 0.18.0 - 2026-04-26

### Added — TT Feature Parity

- `ChebyshevTT.nodes(num_dim, domain, n_nodes)` static — Chebyshev grid generation matching `ChebyshevApproximation.nodes()`.
- `ChebyshevTT.from_values(tensor_values, num_dim, domain, n_nodes, max_rank=None, tolerance=1e-6, ...)` classmethod — build TT directly from a precomputed full tensor via TT-SVD compression, skipping TT-Cross.
- `ChebyshevTT.extrude(params)` — add a dimension where the function is constant. Inserts a rank-preserving constant core at the specified position.
- `ChebyshevTT.slice(params)` — fix a dimension at a value via barycentric contraction (with fast path when value coincides with a node). Same absorption pattern as v0.17 TT integrate.
- TT algebra: `__add__`, `__sub__`, `__neg__`, `__mul__` (scalar), `__rmul__`, `__truediv__` (scalar), plus `__iadd__`, `__isub__`, `__imul__`, `__itruediv__`. TT addition uses block-diagonal core stacking + TT-SVD rounding to `max(self.max_rank, other.max_rank)` to prevent rank explosion.
- `ChebyshevTT.to_dense()` — materialize the TT chain into a full N-D tensor via einsum chain (after coefficient → value conversion).
- New private helpers: `_extrude_tt_core`, `_slice_tt_core` in `_extrude_slice.py`; `_tt_add_cores`, `_tt_round_cores` in `_algebra.py`; `_tt_svd_from_tensor` in `tensor_train.py`.

After v0.18, `ChebyshevTT` has full surface parity with `ChebyshevApproximation` for non-calculus features. All additions are strictly additive — no breaking changes.

## 0.17.0 - 2026-04-25

### Added — Integrate Everywhere

- `ChebyshevSlider.integrate(dims=None, bounds=None)` — full and partial integration via the sliding-decomposition closed form. Returns a scalar on full integration; a `ChebyshevSlider` over surviving dims on partial.
- `ChebyshevTT.integrate(dims=None, bounds=None)` — full and partial integration via Fejér-1 quadrature contraction into each integrated core's node axis. Returns a scalar on full integration; a `ChebyshevTT` over surviving dims on partial. Works on TT objects built via Cross, SVD, and ALS methods.
- New private helpers in `_calculus.py`: `_slider_partition_intersect()`, `_integrate_tt_along_dim()`.
- Extended user-guide page `docs/user-guide/calculus.md` with v0.17 Slider/TT integration sections.

After v0.17, all four PyChebyshev classes support integration. Roots/min/max on Slider/TT remain deferred to v0.21.

**Beyond MoCaX:** MoCaX 4.3.1 has no `integrate()` API on any class.

## 0.16.0 - 2026-04-25

### Added — Polish Bundle (final MoCaX 4.3.1 cosmetic mirror)

- `clone()` deep copy method on all four classes (`ChebyshevApproximation`, `ChebyshevSpline`, `ChebyshevSlider`, `ChebyshevTT`). Like save/load, the source `function` callable is not duplicated; clone has `function = None`.
- Instance getters: `get_max_derivative_order()` (all four), `get_error_threshold()` (Approximation/Spline), `get_special_points()` (Approximation/Spline; Approximation now stores `special_points` with `__setstate__` backfill), `get_evaluation_points()` and `get_num_evaluation_points()` (all four; eval grid size semantics, matching `len(get_evaluation_points()) == get_num_evaluation_points()`).
- `peek_format_version(filename)` static on `ChebyshevApproximation` — read `.pcb` major version without deserializing.
- `is_dimensionality_allowed(num_dim)` static on all four classes (returns True for any positive int; hook for future per-class capability caps).
- `defer_build=True` keyword-only ctor flag + `set_original_function_values(values)` instance mutator on `ChebyshevApproximation` and `ChebyshevSpline` — in-place deferred construction. Bit-identical to the `from_values()` factory. Spline path threads `additional_data` to pieces; atomic per-piece validation.
- Optional typed helpers `Domain`, `Ns`, `SpecialPoints` (frozen dataclasses) exported from the package; constructors of all four classes accept raw lists or these dataclasses.
- `ChebyshevTT` ctor now accepts `max_derivative_order: int = 2` keyword-only kwarg; `__setstate__` backfill for backward-compat pickles.

All additions are strictly additive — no breaking changes.

## 0.15.0 - 2026-04-25

### Added
- `additional_data=` constructor kwarg on `ChebyshevApproximation`,
  `ChebyshevSpline`, `ChebyshevSlider`, and `ChebyshevTT`. Threads
  user-supplied context through every `f(point, data)` call during build.
- `set_descriptor(str)` / `get_descriptor()` on all four classes for
  free-form text labels.
- `get_derivative_id(orders)` registry + `eval(point, derivative_id=...)`
  on `ChebyshevApproximation`, `ChebyshevSpline`, and `ChebyshevSlider`
  for stable session-local integer IDs over derivative-orders tuples.
- `is_construction_finished()`, `get_constructor_type()`, `get_used_ns()`
  on all four classes for introspection.

### Changed
- `ChebyshevApproximation.get_derivative_id` was previously a no-op stub
  returning the input list. It now returns a stable session-local `int`
  per registered orders tuple. **Breaking** for code relying on the prior
  identity behavior.

### Notes
- Binary `.pcb` save raises `NotImplementedError` if `additional_data is
  not None`. Use `format='pickle'` for full persistence.
- Binary `.pcb` does not store `descriptor` or the `derivative_id`
  registry; pickle does.

## 0.14.0 - 2026-04-24

### Added
- Portable `.pcb` binary serialization format for `ChebyshevApproximation`
  and `ChebyshevSpline`. Closes the MoCaX cross-language serialization gap
  in PyChebyshev's specific way.
  - New `format=` kwarg on `save()` (default `'pickle'`, opt in to `'binary'`).
  - `load()` auto-detects via 4-byte magic header `b"PCB\x00"`. No
    behaviour change for existing pickle files.
  - C reference reader at `examples/binary_reader/` (not in CI).
  - Format spec at `docs/user-guide/binary-format.md`.
  - Stdlib `struct` + NumPy only — no new runtime dependencies.

### Restrictions
- `format='binary'` requires flat `n_nodes` for `ChebyshevSpline`. Splines
  built with nested per-piece `n_nodes` raise `NotImplementedError` and
  fall back to pickle.
- `ChebyshevSlider` and `ChebyshevTT` remain pickle-only in v0.14.

## 0.13.1 - 2026-04-24

### Changed

- Bump transitive dev dependency `requests` 2.32.5 → 2.33.0 (docs
  tooling only; no runtime impact on installed wheels).

## 0.13.0 - 2026-04-24

### Added

- `ChebyshevTT` now supports `method='als'` — rank-adaptive Alternating
  Least Squares build, alongside the existing `'cross'` and `'svd'`
  methods. Starts at rank 1 and increments by 1 per outer iteration
  until the relative grid-Frobenius residual
  `‖T_als − T_grid‖_F / ‖T_grid‖_F < tolerance` or `max_rank` is reached.
- `ChebyshevTT.run_completion(tolerance, max_iter)` — refines an already-
  built TT (from any method) at fixed rank via ALS sweeps. Sharpens a
  fast Cross build without rebuilding.
- `ChebyshevTT.inner_product(other)` — exact TT inner product via
  core-by-core contraction. Strict grid-compat validation.
- `ChebyshevTT.orth_left(position)` / `orth_right(position)` — in-place
  QR/LQ canonicalization sweeps. The represented tensor is unchanged.

### MoCaX parity

Closes: `MOCAX_CONSTRUCTOR_TT_ALS`, `MocaxTT.runCompletion`,
`MocaxTT.innerProduct`, `MocaxTT.orthLeft`/`orthRight`.

## 0.12.0 - 2026-04-24

### Added
- `special_points` kwarg on `ChebyshevApproximation.__init__` — declare
  domain kinks directly at construction. Constructor dispatches
  transparently to `ChebyshevSpline` when any dim is non-empty (precedent:
  `pathlib.Path`).
- Per-sub-interval `n_nodes` in `ChebyshevSpline` — accept nested
  `List[List[int | None]]` form where `n_nodes[d][i]` is the node count
  for piece `i` along dimension `d`.
- `compare_special_points.py` — MoCaX `MocaxSpecialPoints` value-match
  benchmark at the repo root (local-only, not in CI). Values agree with
  MoCaX to ~6.7e-16 (machine epsilon) across 1D and 2D cases.
- User guide: `docs/user-guide/special-points.md` — motivation, API,
  worked examples (abs(x), barrier option payoff).

### Changed
- `ChebyshevApproximation(f, d, dom, n_nodes, ..., special_points=[[...]])`
  returns a `ChebyshevSpline` instance when `special_points` declares any
  kink. This matches MoCaX parity and what was actually built.
- Nested-form `n_nodes` validation in `ChebyshevSpline` is strict: all
  dims must be nested when any is; inner length must equal
  `len(knots[d]) + 1`.

### MoCaX parity (4.3.1)
Closes: core `special_points` kwarg; per-sub-interval Ns.

## 0.11.0 - 2026-04-24

### Added

- Error-driven construction for `ChebyshevApproximation` and
  `ChebyshevSpline`. Constructors now accept `error_threshold` and
  `max_n` kwargs, and `n_nodes` entries may be `None` (signalling
  auto-N mode). The build-time doubling loop doubles the
  worst-contributing auto dim each iteration until the sup-norm error
  estimate falls below the target or `max_n` is hit.
- `ChebyshevApproximation.get_optimal_n1()` classmethod — 1-D
  capacity estimator returning the smallest N that satisfies
  `error_threshold` over a 1-D domain.
- `ChebyshevApproximation.get_error_threshold()` — accessor returning
  the target threshold passed to `__init__` (or `None` if unset).
- `ChebyshevSpline.error_threshold` / `max_n` kwargs, applied per
  piece — pieces near kinks refine more than smooth pieces.
- `ChebyshevSpline.knots` parameter is now optional; defaults to
  `[[] for _ in range(num_dimensions)]` (single piece per dim).
- Internal `_error_estimate_per_dim()` helper on
  `ChebyshevApproximation` — per-dim last-coefficient magnitudes used
  by the doubling loop.
- Internal `_original_n_nodes` attribute — preserves the user's
  original `n_nodes` (including `None` sentinels) so `build()` can be
  called a second time with a tightened threshold to re-run the
  doubling loop.
- Backward-compat `__setstate__` shim populates `_original_n_nodes`
  from `n_nodes` when loading pre-v0.11 pickles.
- 30 new tests across `tests/test_error_threshold.py` (27) and
  `tests/test_barycentric.py` (3, `TestErrorEstimatePerDim`). All
  run in CI.
- New user-guide page: *Error-Driven Construction* with motivation,
  algorithm, Black-Scholes 5D example, and references.
- `compare_error_threshold.py` — local MoCaX value-match benchmark
  (not in CI; imports gitignored `mocax_lib/`).

### Changed

- `ChebyshevApproximation.__init__` signature: `n_nodes` is now
  `list of (int or None), optional` (was mandatory `list of int`).
  Either `n_nodes` or `error_threshold` must be supplied. `None`
  entries in `n_nodes` require `error_threshold` to be set.
- `ChebyshevSpline.__init__` signature: same as above; `knots` is
  now optional.
- `ChebyshevApproximation.build()` refactored into a public wrapper
  that dispatches to `_build_fixed_grid` (original behavior) or
  `_build_with_threshold` (new doubling loop). No behavior change
  for explicit-N builds.
- In auto-N mode, `n_evaluations` and `build_time` now accumulate
  across doubling iterations (not just the final iteration).
- `ChebyshevSpline.total_build_evals` handles heterogeneous-N auto-N
  builds by summing per-piece `n_evaluations`.

## 0.10.1 - 2026-02-20

### Fixed

- Corrected Good (1961) citation: journal is *The Quarterly Journal of
  Mathematics* 12(1):61-68, not *Quarterly Journal of Mechanics and Applied
  Mathematics* 14:195-196. Fixed in `_calculus.py`, `barycentric.py`, and
  `calculus.md`.
- Fixed Trefethen book year from "SIAM 2019" to "SIAM 2013" in `concepts.md`
  and `greeks.md` (2019 is the extended edition; all citations reference the
  2013 first edition).
- Fixed TT-Cross attribution in `tensor-train.md`: now correctly cites both
  Oseledets & Tyrtyshnikov (2010) and Savostyanov & Oseledets (2011).
- Added 30+ missing inline citations across 11 documentation pages, verified
  against original sources. Key additions: Runge (1901) for Runge's phenomenon,
  Berrut & Trefethen (2004) for barycentric formula and differentiation matrices,
  Trefethen (2013) chapter references for Lebesgue constant, Bernstein ellipse,
  spectral convergence of derivatives, and Chebyshev node generation.
- Added formal References sections to `concepts.md`, `spline.md`, `sliding.md`,
  and `tensor-train.md`.

## 0.10.0 - 2026-02-20

### Added

- `ChebyshevApproximation.nodes()` static method to generate Chebyshev grid
  points without evaluating any function. Returns per-dimension node arrays,
  the full Cartesian product grid, and the expected tensor shape.
- `ChebyshevApproximation.from_values()` class method to construct a fully
  functional interpolant from pre-computed function values. Supports all
  operations: evaluation, derivatives, integration, rootfinding, optimization,
  algebra, extrusion/slicing, and serialization.
- `ChebyshevSpline.nodes()` static method returning per-piece node information
  for piecewise Chebyshev interpolation with knots.
- `ChebyshevSpline.from_values()` class method to construct a spline from
  per-piece pre-computed values.
- Guard in `build()` for both classes: raises `RuntimeError` with a clear
  message when `function=None` (e.g., after `from_values()`, `load()`, or
  algebra operations).
- Input validation in `from_values()`: shape mismatch, NaN/Inf detection,
  dimension consistency, and domain ordering.
- 65 new tests covering core equivalence (bit-identical to `build()`),
  edge cases (NaN/Inf, shape mismatch, domain validation, duplicate knots,
  boundary evaluation, 4D, algebra chains), and cross-compatibility.
- Documentation page: "Pre-computed Values" with workflow, indexing convention,
  mathematical justification, API reference, and MoCaX Extend comparison.

## 0.9.5 - 2026-02-15

### Added

- Sub-interval integration via `bounds` parameter on `integrate()` for both
  `ChebyshevApproximation` and `ChebyshevSpline`. Uses generalized Fejér-1
  quadrature with sub-interval Chebyshev moments computed from closed-form
  antiderivatives (Trefethen 2013, Ch. 19).
- Spline sub-interval integration with automatic piece overlap clipping:
  pieces with no overlap are skipped, partial overlaps receive sub-interval
  bounds, fully contained pieces use standard Fejér-1 weights.
- 22 new tests for sub-interval integration (14 for ChebyshevApproximation,
  8 for ChebyshevSpline), including polynomial exactness, scipy cross-validation,
  additivity, and error handling.

## 0.9.0 - 2026-02-15

### Added

- `integrate()` method on `ChebyshevApproximation` and `ChebyshevSpline` for
  definite integration via Fejér-1 quadrature (Waldvogel 2006), with O(n log n)
  weight computation via DCT-III and O(n^d) multi-D contraction via BLAS.
- `roots()` method on `ChebyshevApproximation` and `ChebyshevSpline` for finding
  all real roots along a dimension via companion matrix eigenvalues
  (`numpy.polynomial.chebyshev.chebroots`).
- `minimize()` / `maximize()` methods on `ChebyshevApproximation` and
  `ChebyshevSpline` for global optimization via derivative rootfinding and
  endpoint evaluation.
- Partial integration returns a lower-dimensional `ChebyshevApproximation`
  (analogous to `slice()`).
- Internal `_calculus.py` module with shared helpers for Fejér-1 weights,
  1-D rootfinding, and 1-D optimization.
- New documentation page: Chebyshev Calculus (integration, roots, optimization).
- 52 new tests for calculus operations (test_calculus.py).

## 0.8.0 - 2026-02-15

### Added

- `extrude()` and `slice()` methods on `ChebyshevApproximation`, `ChebyshevSpline`, and `ChebyshevSlider`.
- Extrusion adds new dimensions where the function is constant, enabling portfolio combination across different risk-factor sets.
- Slicing fixes a dimension at a value, reducing dimensionality via barycentric interpolation (with fast path at exact nodes).
- Extrude-then-slice round-trip preserves the original interpolant exactly.
- Internal `_extrude_slice.py` module with shared validation and tensor manipulation helpers.
- New documentation page: Extrusion & Slicing (mathematical proofs, API reference, portfolio use case).
- `compare_extrude_slice.py` -- MoCaX comparison script (local only, not in CI).
- 63 new tests for extrusion and slicing across all three classes.

## 0.7.0 - 2026-02-14

### Added

- Arithmetic operators (`+`, `-`, `*`, `/`, unary `-`, `+=`, `-=`, `*=`, `/=`) for `ChebyshevApproximation`, `ChebyshevSpline`, and `ChebyshevSlider`.
- Portfolio-level combination of Chebyshev interpolants via weighted sums -- no re-evaluation needed.
- Derivatives and error estimates propagate correctly through algebraic operations.
- Internal `_algebra.py` module with shared compatibility validation.
- `_from_grid()` factory on `ChebyshevApproximation`, `_from_pieces()` on `ChebyshevSpline`, `_from_slides()` on `ChebyshevSlider`.

## 0.6.0 - 2026-02-14

### Added

- `ChebyshevSpline` class for piecewise Chebyshev interpolation with user-specified knots (Section 3.8, Ruiz & Zeron 2021)
- Knot-based domain partitioning: place knots at kinks or discontinuities to restore spectral convergence on each piece
- `eval()`, `eval_multi()`, `eval_batch()` with automatic piece routing via `np.searchsorted`
- Analytical derivatives within each piece via spectral differentiation matrices (inherited from `ChebyshevApproximation`)
- `ValueError` raised when requesting derivatives at knot boundaries (left/right derivatives differ)
- `error_estimate()` returning the maximum error across all disjoint pieces
- `save()` / `load()` serialization following the same pattern as other PyChebyshev classes
- `num_pieces`, `total_build_evals`, `build_time` properties
- New documentation page: Chebyshev Splines (mathematical justification, usage guide)
- `compare_spline.py` — MoCaX spine comparison script (local only, not in CI)
- ~34 new tests for spline construction, accuracy, derivatives, batch eval, serialization

## 0.5.0 - 2026-02-12

### Added

- `ChebyshevTT` class for Chebyshev interpolation in Tensor Train format (Chapter 6, Ruiz & Zeron 2021)
- TT-Cross approximation (`method='cross'`) for building from O(d * n * r^2) function evaluations instead of O(n^d)
- TT-SVD build option (`method='svd'`) for validation and moderate-dimension problems
- `eval()` for single-point evaluation via TT inner product with Chebyshev polynomial contraction
- `eval_batch()` for vectorized batch evaluation of multiple points simultaneously via numpy einsum
- `eval_multi()` for finite-difference derivatives (1st and 2nd order, including cross-derivatives)
- `error_estimate()` for approximate error estimation from Chebyshev coefficient cores
- `save()` / `load()` serialization with version compatibility checks (same pattern as other classes)
- `tt_ranks` and `compression_ratio` properties for inspecting the TT decomposition
- `_maxvol()` module-level function implementing the maximum-volume row selection algorithm
- `_tt_cross()` module-level function implementing TT-Cross with alternating left-right sweeps and maxvol pivot selection

## 0.4.0 - 2026-02-10

### Added

- `error_estimate()` method on `ChebyshevApproximation` — estimates supremum-norm interpolation error from Chebyshev expansion coefficients via DCT-II, without needing the true function (Ruiz & Zeron 2021, Section 3.4)
- `error_estimate()` method on `ChebyshevSlider` — returns sum of per-slide error estimates
- `_chebyshev_coefficients_1d()` static method for computing Chebyshev expansion coefficients from values at Type I nodes
- Error estimate shown in `__str__()` output for both classes when built
- New documentation page: Error Estimation (mathematical background, usage examples)
- 12 new tests for error estimation (8 for barycentric, 4 for slider)
- `compare_error_estimation.py` — local benchmarking script comparing PyChebyshev vs MoCaX error estimates

## 0.3.0 - 2026-02-10

### Deprecated

- `fast_eval()` — use `vectorized_eval()` instead, which is ~150x faster via BLAS GEMV
- `[jit]` optional dependency (Numba) — no longer needed since BLAS path outperforms JIT
- `_jit.py` module — will be removed in a future version

### Changed

- README, docs, and CLAUDE.md updated to reflect BLAS GEMV as the primary fast path
- Removed Numba JIT installation instructions from all documentation
- Removed `numba` from dev dependencies

## 0.2.1 - 2026-02-10

### Added

- `save()` and `load()` methods on `ChebyshevApproximation` and `ChebyshevSlider` for persisting built interpolants to disk (pickle-based)
- `__repr__` and `__str__` methods on both classes for human-readable printing
- Version compatibility check on load with warning for mismatched versions
- New documentation page: Saving & Loading Interpolants
- 21 new tests for serialization and printing

## 0.2.0 - 2026-02-09

### Added

- `ChebyshevSlider` class for high-dimensional approximation via the Sliding Technique (Ch. 7, Ruiz & Zeron 2021)
- Additive decomposition into low-dimensional slides around a pivot point
- Analytical derivatives per slide with correct cross-group mixed partial handling (returns 0)
- Documentation page for the Sliding Technique with usage examples and limitations
- 24 new tests for slider (additive, coupled, 5D, cross-group derivatives, validation)

### Changed

- README updated: repositioned as a library (was standalone educational script)
- Getting Started section now uses `pip install pychebyshev` with code examples
- Fixed repo URL in docs (`maxjingwezhang` → `0xC000005`)

## 0.1.1 - 2026-02-07

### Fixed

- README images now load on PyPI (use absolute GitHub URLs instead of relative paths)

## 0.1.0 - 2026-02-07

### Added

- `ChebyshevApproximation` class for multi-dimensional Chebyshev tensor interpolation
- Barycentric interpolation with full weight pre-computation
- Analytical derivatives via spectral differentiation matrices (1st and 2nd order)
- `vectorized_eval()` using BLAS matrix-vector products (~0.065 ms/query)
- `vectorized_eval_multi()` with shared barycentric weights (~0.29 ms for price + 5 Greeks)
- `fast_eval()` with Numba JIT compilation (optional)
- Node coincidence handling for all evaluation methods
- MkDocs + Material documentation with KaTeX math rendering
- pytest test suite (22 tests covering 3D/5D accuracy and method consistency)
- GitHub Actions CI/CD for testing and PyPI publishing
