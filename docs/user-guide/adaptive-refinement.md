# Adaptive Refinement

Three features for handling functions you don't fully understand a priori.

## Auto-knot detection

Discover kinks in your function automatically and build a `ChebyshevSpline`
with knots placed at them:

```python
import math
from pychebyshev import ChebyshevSpline

def f(x):
    return abs(x[0] - 0.3) + math.sin(x[0])

spl = ChebyshevSpline.auto_knots(
    f, [[-1, 1]],
    max_knots_per_dim=5,
    n_scan_points=200,
    threshold_factor=5.0,
)
spl.eval([0.3])  # works without you specifying knots=[[0.3]]
```

Each dimension is scanned along several lines, because a kink may not show on all
of them. A kink is a spike in the second difference. Each spike is then narrowed
down by scanning again around it, so the knot lands on the kink, not on the
nearest scan point.

It can still miss a kink. Check the result against points you hold out:

- **Kinks that move.** Knots split a dimension at a fixed value. The kink in
  `max(x + y, 0)` depends on both inputs, so it gets no knot. Use a change of
  variables, such as spot divided by strike.
- **Weak kinks.** Lower `threshold_factor` to catch kinks that are small next to the
  function's own curvature. Raise it for noisy functions.
- **Kinks seen on one line only.** With two or more inputs, a kink must show in the
  same place on at least two of the five lines.

- `max_knots_per_dim` — max interior knots per dimension (prevents over-segmentation)
- `n_scan_points` — scan points per line
- `threshold_factor` — multiplier on the mean-based threshold (`mean(|d²f|)`); default 5.0

Returns a `ChebyshevSpline` with auto-discovered knots and equal nodes per piece.

## Sobol indices

Compute first-order and total-order Sobol sensitivity indices directly
from spectral coefficients (no Monte Carlo, no extra function evals):

```python
from pychebyshev import ChebyshevApproximation

def g(x):
    return x[0] * x[1] + 0.5 * x[2]

cheb = ChebyshevApproximation(g, [[-1, 1]] * 3, [5, 5, 5]).build()

result = cheb.sobol_indices()
# Rounded:
# {
#   "first_order": {0: 0.0, 1: 0.0, 2: 0.429},
#   "total_order": {0: 0.571, 1: 0.571, 2: 0.429},
#   "variance": 0.194,
# }
```

- `first_order[i]` — fraction of total variance driven by dimension `i` alone
- `total_order[i]` — fraction including all interactions involving dimension `i`
- `variance` — variance of the output

Inputs 0 and 1 act only through their product, so their first-order indices are zero although
they carry 57% of the variance. Use the total-order index to decide whether an input
matters.

For nonconstant functions, first-order indices sum to one for additive models.
The deficit `1 − Σ S_i` measures interaction effects. Total-order indices
include every interaction involving the corresponding dimension. These methods
are available on `ChebyshevApproximation`, `ChebyshevSpline` and `ChebyshevTT`.

### Use your own input distributions

By default every input is uniform on its domain, so a wider domain gives an input more
weight. If you know how your inputs vary, pass one `scipy.stats` distribution per
dimension. `None` keeps an input uniform:

```python
from scipy import stats

result = cheb.sobol_indices([stats.norm(0, 0.2), None, None])
# Rounded:
# {
#   "first_order": {0: 0.0, 1: 0.0, 2: 0.862},
#   "total_order": {0: 0.138, 1: 0.138, 2: 0.862},
#   "variance": 0.097,
# }
```

- The inputs are independent. Correlated inputs are not supported.
- Use continuous distributions. Discrete ones give only two or three correct digits.
- Each distribution is conditioned on the domain, because the model knows nothing outside it.
  Build the model on a domain that covers the values you expect.
- For a sample of past values, pass `stats.rv_histogram(np.histogram(values, 50), density=False)`.

Knots do not change the result, because they do not change the input distributions.

## Auto dim-reordering for Tensor Train

`ChebyshevTT` rank depends on dimension order: inputs that interact should sit next
to each other. `with_auto_order` searches for a better order than the one you gave:

```python
from pychebyshev import ChebyshevTT

tt = ChebyshevTT.with_auto_order(f, domain, n_nodes=[10] * 5, max_rank=10)
tt.eval([s, k, t, r, sigma])  # original dim order — permutation is transparent
print(tt.dim_order)            # e.g. [4, 0, 2, 1, 3]
```

It builds your order, then moves one dimension at a time through every position and
keeps the order with the smallest ranks (*sifting*, Rudell 1993). That search runs on the
finished model and never calls `f`. Finally it builds the best order it found.

- **Accuracy comes first.** A build that met `tolerance` always beats one that did not.
  Ranks only decide between builds that both met it. If neither did, you get the one with
  the smaller residual and a `RuntimeWarning`.
- **Cost.** Two full builds at most. If your order misses `tolerance`, there is also one with at
  most four nodes per dimension and a higher rank limit. It is usually cheaper than a full
  build, but can cost twice as much when your grid is already that small.
- **Limits.** The search is a heuristic, so a better order can exist. If your order misses
  `tolerance`, the search can fail on eight or more inputs that all interact. When you
  know which inputs interact, put them next to each other yourself.
- `n_trials` — maximum passes over the dimensions. It stops when a pass finds nothing better.

### Realigning two auto-ordered TTs with `reorder()`

When two TTs are independently built with `with_auto_order`, they
typically end up with different best dim_orders. Adding them directly
raises `ValueError` (PyChebyshev intentionally avoids hidden rank
blow-up). Use `reorder()` to opt into the alignment cost explicitly:

```python
import numpy as np
from pychebyshev import ChebyshevTT

def f(p):
    return np.sin(p[0] * p[2]) + p[1]

def g(p):
    return np.sin(p[0] * p[1]) + p[2]

a = ChebyshevTT.with_auto_order(
    f, [[-1, 1]] * 3, [11] * 3, tolerance=1e-8
)
b = ChebyshevTT.with_auto_order(
    g, [[-1, 1]] * 3, [11] * 3, tolerance=1e-8
)

# a + b  →  ValueError if a.dim_order != b.dim_order
b_aligned = b.reorder(a.dim_order)        # explicit alignment via TT-swap
s = a + b_aligned                          # works; result inherits a.dim_order

# Optional: tighten max_rank during the swap
b_tight = b.reorder(a.dim_order, max_rank=8, tolerance=1e-6)
```

`reorder()` performs a sequence of adjacent-axis SVDs (TT-swap) to
realign storage. Each swap may grow the local bond rank; `max_rank=`
and `tolerance=` (defaulting to `self.max_rank` / `self.tolerance`)
control truncation.

### Full TT surface under non-identity `dim_order`

Every `ChebyshevTT` method works with any `dim_order`. Users always work in the original-dim
numbering, and `domain` and `n_nodes` follow it too. Only `dim_order` shows how the cores are stored.

```python
tt = ChebyshevTT.with_auto_order(
    f, [[-1, 1]] * 3, [11] * 3, tolerance=1e-8
)
# tt.dim_order may be e.g. [2, 0, 1] — storage is permuted internally.

tt.eval([0.3, -0.7, 0.5])              # original-dim order; works
tt.eval_multi([0.3, -0.7, 0.5], [[1, 0, 0]])  # 1st-derivative wrt orig dim 0
tt.slice(1, 0.0)                       # slice original dim 1 at 0
tt.extrude((0, (-2, 2), 5))            # insert new dim at result-position 0
tt.integrate(dims=[2])                 # partial integrate original dim 2
tt.to_dense()                          # axes returned in original-dim order
(-tt).eval([0.1, 0.2, 0.3])            # unary algebra preserves dim_order
2.0 * tt + tt                          # binary algebra succeeds (matching orders)
```

## Sensitivity analysis workflow

Combine auto-knots + Sobol to understand and simplify complex models:

```python
# 1. Auto-discover kinks
spl = ChebyshevSpline.auto_knots(f, domain, max_knots_per_dim=3)

# 2. Compute Sobol indices
sobol = spl.sobol_indices()

# 3. Find the inputs that matter, alone or through interactions
important_dims = [i for i, s in sobol["total_order"].items() if s > 0.01]
print(f"Inputs that matter: {len(important_dims)} / 5")

# 4. Fix the other inputs at typical values, build a smaller model and check held-out points
```

## See Also

- [Chebyshev Splines](spline.md) — manual knot placement and the piecewise interpolation strategy
- [Tensor Train](tensor-train.md) — TT construction and rank reduction
- [Error-Driven Construction](error-driven-construction.md) — auto-N doubling for per-piece refinement

## References

- Rudell, R. (1993). "Dynamic variable ordering for ordered binary decision diagrams." *ICCAD*, 42–47.
- Saltelli, A., Annoni, P., Azzini, I., et al. (2010). "Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index." *Computer Physics Communications*, 181(2), 259–270.
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM. Chapter 6.
