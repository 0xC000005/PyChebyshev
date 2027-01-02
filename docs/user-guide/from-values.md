# Pre-computed Values

## Motivation -- Nodes First, Values Later

In production environments -- HPC clusters, distributed pricing engines, cloud
compute -- the function to be interpolated often cannot be called from within
Python.  The evaluation may run on a separate process, a remote node, or inside
a proprietary pricing library.

PyChebyshev's standard workflow (`__init__` + `build()`) requires a Python
callable.  The **pre-computed values** workflow decouples node generation from
function evaluation:

1. **Generate nodes** -- call `nodes()` to get the Chebyshev grid points.
2. **Evaluate externally** -- feed the points to your own pricing engine.
3. **Load values** -- call `from_values()` to construct the interpolant.

The resulting object is *fully functional*: evaluation, derivatives,
integration, rootfinding, optimization, algebra, extrusion/slicing, and
serialization all work identically to a `build()`-based interpolant.

## Workflow

### ChebyshevApproximation

```python
import numpy as np
from pychebyshev import ChebyshevApproximation

# Step 1: Get nodes (no function needed)
info = ChebyshevApproximation.nodes(
    domain=[[-1, 1], [0, 2]],
    n_nodes=[15, 11],
)
# info['nodes_per_dim']  -> [array(15,), array(11,)]
# info['full_grid']      -> array(165, 2)
# info['shape']          -> (15, 11)

# Step 2: Evaluate externally
# Each row of full_grid is one (x0, x1) point.
# Feed these to your pricing engine, collect results.
values = my_pricing_engine(info['full_grid'])

# Step 3: Reshape and build
tensor = values.reshape(info['shape'])
cheb = ChebyshevApproximation.from_values(
    tensor, domain=[[-1, 1], [0, 2]],
)

# Now use it like any other interpolant
price     = cheb.eval([0.5, 1.0])
delta     = cheb.eval([0.5, 1.0], [1, 0])
integral  = cheb.integrate()
```

### ChebyshevSpline

For piecewise interpolation with knots, the same pattern applies per piece:

```python
from pychebyshev import ChebyshevSpline

# Step 1: Get per-piece nodes
info = ChebyshevSpline.nodes(
    domain=[[-1, 1]],
    n_nodes=[15],
    knots=[[0.0]],
)
# info['pieces']       -> list of 2 dicts (one per piece)
# info['num_pieces']   -> 2
# info['piece_shape']  -> (2,)

# Step 2: Evaluate each piece externally
piece_values = []
for piece in info['pieces']:
    vals = my_engine(piece['full_grid']).reshape(piece['shape'])
    piece_values.append(vals)

# Step 3: Build
spline = ChebyshevSpline.from_values(
    piece_values, domain=[[-1, 1]], knots=[[0.0]],
)
```

The node counts come from the shape of the values. With knots, `n_nodes` can also hold
one count per sub-interval, such as `[[15, 9]]` here. Pieces that share an interval need the
same count on it.

## Fit existing results at scattered points

If you already have a file of results and cannot choose the points, use `from_samples()`.
It fits a polynomial by least squares and returns an ordinary `ChebyshevApproximation`.
The file here stands for 500 stored option prices, rounded to the cent:

```python
import numpy as np
from scipy.stats import norm
from pychebyshev import ChebyshevApproximation

rng = np.random.default_rng(0)
spot, vol = rng.uniform(80, 120, 500), rng.uniform(0.1, 0.4, 500)
d1 = (np.log(spot / 100) + 0.03 + vol**2 / 2) / vol
price = spot * norm.cdf(d1) - 100 * np.exp(-0.03) * norm.cdf(d1 - vol)
np.savetxt("results.csv", np.column_stack([spot, vol, price]), fmt=["%.4f", "%.4f", "%.2f"])

data = np.loadtxt("results.csv")
points, values = data[:, :2], data[:, 2]
domain = [[80, 120], [0.1, 0.4]]

# Keep the last 100 rows to measure the error.
model = ChebyshevApproximation.from_samples(points[:400], values[:400], domain, degree=6)
errors = model.eval_batch(points[400:]) - values[400:]
print(np.sqrt(np.mean(errors**2)))       # 0.0076
print(model.eval([100, 0.2], [1, 0]))    # 0.5995, the exact delta is 0.5987
```

- **Number of samples.** In `d` dimensions, degree `p` has `math.comb(p + d, d)` terms: 28 here.
  Use at least three times as many samples. With fewer samples than terms you get an error.
- **Check with rows you left out.** The error on the rows used for the fit is too low. In one test
  with 88 samples and 84 terms it was 0.01, while the true error was 1.6.
- **Correlated inputs.** The model is only good near the samples. With three inputs that have a
  correlation of 0.99, 400 samples and degree 4, the error was 0.05 near the samples and 71 over the
  whole domain. The left-out rows did not show this, because they lie near the other samples.
  `integrate()`, `sobol_indices()`, `minimize()` and `maximize()` use the whole domain, so do not
  trust them in this case. `from_samples()` warns when the condition number of the fit is above 500,
  but weaker correlation also makes the model worse without a warning.
- **If you can choose the points, use `nodes()` and `from_values()`.** In this example a grid of 25
  points is about as accurate as the 400 samples.

## Indexing Convention

The tensor entries must satisfy:

$$
\texttt{values}[i_0, i_1, \ldots] = f\!\bigl(\texttt{nodes\_per\_dim}[0][i_0],\; \texttt{nodes\_per\_dim}[1][i_1],\; \ldots\bigr)
$$

The rows of `full_grid` follow `np.ndindex(*n_nodes)` order (C-order,
row-major), so `values.reshape(info['shape'])` produces the correct tensor
automatically.

!!! warning "Use C-order reshape"
    Always reshape with the default C-order: `values.reshape(info['shape'])`.
    Do **not** use `order='F'` (Fortran-order), which would silently produce
    incorrect tensor entries and lead to wrong interpolation results.

For **spline pieces**, the list order follows `np.ndindex(*piece_shape)`
(C-order).  In 2D with knots `[[0.0], [1.0]]` on domain `[[-1,1], [0,2]]`,
the four pieces are:

| Index | piece_index | sub_domain                    |
|-------|-------------|-------------------------------|
| 0     | (0, 0)      | [(-1, 0), (0, 1)]            |
| 1     | (0, 1)      | [(-1, 0), (1, 2)]            |
| 2     | (1, 0)      | [(0, 1), (0, 1)]             |
| 3     | (1, 1)      | [(0, 1), (1, 2)]             |

## Mathematical Justification

Everything the interpolant needs -- *except* the function values themselves --
depends only on the node positions:

| Pre-computed data          | Depends on          |
|----------------------------|---------------------|
| Chebyshev nodes            | domain, n_nodes     |
| Barycentric weights        | nodes               |
| Differentiation matrices   | nodes, weights      |
| Fejér quadrature weights   | nodes               |

The function values appear only in `values`.  The Chebyshev nodes are
the zeros of $T_n(x)$, mapped to each dimension's domain (Trefethen 2013,
Ch. 3).  Since `from_values()` computes all of the above from the same node
formula as `build()`, the resulting interpolant is **bit-identical** to one
built the traditional way.

## Examples

### 1-D: sin(x) on [0, pi]

```python
import numpy as np
from pychebyshev import ChebyshevApproximation

info = ChebyshevApproximation.nodes([[0, 3.14159]], [20])
values = np.sin(info['full_grid'][:, 0]).reshape(info['shape'])
cheb = ChebyshevApproximation.from_values(values, [[0, 3.14159]])

# Integral of sin(x) on [0, pi] ~ 2.0
print(cheb.integrate())  # 1.9999999...
```

### Combine with Algebra

```python
# Two proxies built externally
cheb_a = ChebyshevApproximation.from_values(vals_a, domain)
cheb_b = ChebyshevApproximation.from_values(vals_b, domain)

# Portfolio-level proxy
portfolio = 0.6 * cheb_a + 0.4 * cheb_b
```

### Save & Load

```python
cheb.save("my_proxy.pkl")
loaded = ChebyshevApproximation.load("my_proxy.pkl")
```

## Error Handling

| Error                        | Raised when                                     |
|------------------------------|--------------------------------------------------|
| `ValueError` (shape)        | `values` does not have one axis per dimension    |
| `ValueError` (NaN/Inf)      | `values` contains non-finite values              |
| `ValueError` (pieces)       | The number of pieces is wrong, or two pieces on the same interval have different node counts |
| `ValueError` (domain)       | `lo >= hi` for any dimension                     |
| `RuntimeError` (build)      | Calling `build()` on a `from_values` object (no function) |

!!! note "Calling `build()` on a `from_values` result"
    Objects created via `from_values()` have `function=None`.  To re-build
    with a different set of values, create a new object via `from_values()`.
    To re-build from a callable, assign a function first:
    `cheb.function = my_func`, then `cheb.build()`.

## Combining with Other Features

Objects created via `from_values()` support **all** PyChebyshev operations:

- **Evaluation & derivatives** -- `eval()`, `eval_batch()`, `eval_multi()`
- **Calculus** -- `integrate()`, `roots()`, `minimize()`, `maximize()`
- **Algebra** -- `+`, `-`, `*`, `/` (including with `build()`-based objects)
- **Extrusion & slicing** -- `extrude()`, `slice()`
- **Serialization** -- `save()`, `load()`
- **Error estimation** -- `error_estimate()`

## API Reference

### `ChebyshevApproximation.nodes()`

| Parameter         | Type                     | Description                    |
|-------------------|--------------------------|--------------------------------|
| `domain`          | list of (float, float)   | Bounds per dimension           |
| `n_nodes`         | list of int              | Nodes per dimension            |

**Returns** `dict` with keys `'nodes_per_dim'`, `'full_grid'`, `'shape'`.

### `ChebyshevApproximation.from_values()`

| Parameter               | Type              | Description                        |
|-------------------------|-------------------|------------------------------------|
| `values`                | array             | Function values, one axis per dimension. The shape gives the node counts |
| `domain`                | list of (float, float) | Bounds per dimension          |
| `max_derivative_order`  | int (default 2)   | Maximum derivative order           |

**Returns** `ChebyshevApproximation` with `function=None`.

### `ChebyshevApproximation.from_samples()`

| Parameter               | Type              | Description                        |
|-------------------------|-------------------|------------------------------------|
| `points`                | array             | One row per sample, one column per dimension |
| `values`                | array             | One result per row                 |
| `domain`                | list of (float, float) | Bounds per dimension. All samples must be inside |
| `degree`                | int               | Highest total degree               |
| `max_derivative_order`  | int (default 2)   | Maximum derivative order           |

**Returns** `ChebyshevApproximation` with `function=None`.

### `ChebyshevSpline.nodes()`

| Parameter         | Type                     | Description                    |
|-------------------|--------------------------|--------------------------------|
| `domain`          | list of (float, float)   | Bounds per dimension           |
| `n_nodes`         | list of int, or list of list of int | Nodes per dimension for every piece, or per sub-interval |
| `knots`           | list of list of float    | Knot positions per dimension   |

**Returns** `dict` with keys `'pieces'`, `'num_pieces'`, `'piece_shape'`.

### `ChebyshevSpline.from_values()`

| Parameter               | Type                  | Description                        |
|-------------------------|-----------------------|------------------------------------|
| `values`                | list of arrays        | One array per piece, in C-order    |
| `domain`                | list of (float, float)| Bounds per dimension               |
| `knots`                 | list of list of float | Knot positions per dimension       |
| `max_derivative_order`  | int (default 2)       | Maximum derivative order           |

**Returns** `ChebyshevSpline` with `function=None`.

## Comparison with MoCaX Extend

PyChebyshev's `nodes()` + `from_values()` is analogous to the MoCaX Extend
workflow, which also supports decoupled node generation and value loading:

| Step                | PyChebyshev                                | MoCaX Extend                                   |
|---------------------|--------------------------------------------|-------------------------------------------------|
| Get nodes           | `ChebyshevApproximation.nodes()`           | `MocaxExtend.cheb_pts_per_dimension`            |
| Load values         | `ChebyshevApproximation.from_values()`     | `MocaxExtend.set_subgrid_values()`              |
| Finalize            | (immediate)                                | `MocaxExtend.run_rank_adaptive_algo()`          |
| Grid type           | Full tensor grid                           | Random subgrid (TT compression)                 |
| Compression         | None (exact on grid)                       | TT decomposition (lossy)                        |

## See Also

- [Chebyshev Algebra](algebra.md) -- combine from_values interpolants
- [Chebyshev Calculus](calculus.md) -- integrate, find roots, optimize
- [Extrusion & Slicing](extrude-slice.md) -- add/fix dimensions
- [Saving & Loading](serialization.md) -- persist from_values objects

## References

- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.*
  SIAM. Chapter 3.
