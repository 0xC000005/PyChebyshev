# Tensor Train Interpolation

## Introduction

The **Tensor Train (TT)** format enables Chebyshev interpolation of functions with
5 or more dimensions by decomposing the full coefficient tensor into a chain of
small 3D cores (Oseledets 2011). Instead of storing and building the full $n^d$
tensor (infeasible for $d \geq 6$), TT stores $O(d \cdot n \cdot r^2)$ elements,
where $r$ is the **TT rank** -- a measure of the function's internal complexity.

### When to use which class

| Scenario | Class | Why |
|----------|-------|-----|
| $d \leq 5$ | `ChebyshevApproximation` | Full tensor is feasible; analytical derivatives |
| $d \geq 5$, general function | `ChebyshevTT` | TT-Cross builds from $O(d \cdot n \cdot r^2)$ evaluations |
| $d \gg 5$, separable function | `ChebyshevSlider` | Additive decomposition; cheapest build, but loses cross-group coupling |

`ChebyshevTT` fills the gap between the full tensor approach (limited to low
dimensions) and the sliding technique (limited to separable functions). It handles
general functions -- including those with strong multiplicative coupling like
Black-Scholes -- at a fraction of the full tensor cost.

## Quick Start

```python
import math
from scipy.stats import norm
from pychebyshev import ChebyshevTT

def black_scholes_5d(x):
    """European call price: V(S, K, T, sigma, r)."""
    S, K, T, sigma, r = x
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)

tt = ChebyshevTT(
    black_scholes_5d,
    domain=[[80, 120], [90, 110], [0.25, 1.0], [0.15, 0.35], [0.01, 0.08]],
    n_nodes=[11, 11, 11, 11, 11],
    max_rank=15,
    tolerance=1e-5,
)
tt.build(seed=42)
price = tt.eval([100, 100, 1.0, 0.25, 0.05])
print(f"TT price: {price:.6f}")
```

With the default tolerance of `1e-6` this build stops short of its target and gives a
`RuntimeWarning`; see [Best-cores tracking](#best-cores-tracking).

The quick start uses zero dividends. This sample output from `print(tt)`
uses Python 3.13. Timings and pivot choices can vary across machines.

```
ChebyshevTT (5D, built)
  Nodes:       [11, 11, 11, 11, 11]
  TT ranks:    [1, 11, 13, 13, 8, 1]
  Compression: 161,051 -> 4,785 elements (33.7x)
  Build:       0.553s (11,030 function evals)
  Domain:      [80, 120] x [90, 110] x [0.25, 1.0] x [0.15, 0.35] x [0.01, 0.08]
  Error est:   5.74e-04
```

## How It Works

### TT format

A $d$-dimensional tensor $\mathcal{A}$ with indices $j_1, \ldots, j_d$ is
represented as a chain of 3D cores:

$$\mathcal{A}(j_1, \ldots, j_d) = G_1(j_1) \cdot G_2(j_2) \cdots G_d(j_d)$$

(Oseledets 2011, Definition 1). Each core $G_k$ is a 3D array of shape $(r_{k-1}, n_k, r_k)$, and for a fixed
index $j_k$ the slice $G_k(j_k)$ is an $r_{k-1} \times r_k$ matrix. The product
of these matrices yields the tensor element. The boundary ranks are $r_0 = r_d = 1$,
so the result is a scalar.

**Storage**: The full tensor has $\prod_k n_k$ elements. The TT format stores
$\sum_k r_{k-1} \cdot n_k \cdot r_k$ elements -- exponentially smaller when ranks
are moderate.

### TT-Cross build algorithm

The key advantage of `ChebyshevTT` over full tensor interpolation is how it is
**built**. Instead of evaluating the function at every node combination ($n^d$
points), the TT-Cross algorithm (Oseledets & Tyrtyshnikov 2010; Savostyanov &
Oseledets 2011) evaluates at strategically selected grid points.
For the quick start, with 5 dimensions and $n = 11$:

- Full tensor: **161,051** evaluations
- TT-Cross: **11,030** unique evaluations (6.8% of the full grid)

The algorithm performs alternating sweeps:

**1. Initialize.** Randomly select multi-index sets $J_{\text{right}}[k]$ for each
dimension, each containing $r_k$ multi-indices into the "right" dimensions $k+1, \ldots, d-1$.
The first coordinate is sampled without replacement to keep columns distinct.

**2. Left-to-right sweep.** For each dimension $k = 0, \ldots, d-2$:

- **Build a cross matrix** $C$ of shape $(r_{k-1} \cdot n_k, r_k)$.
  Each row corresponds to a (left multi-index, node index) pair, and each
  column to a right multi-index. Each entry is a function evaluation at
  the combined grid point. This is the most expensive step -- it evaluates
  the function at $r_{k-1} \cdot n_k \cdot r_k$ grid points (with caching,
  many of these are free on subsequent sweeps).

- **SVD for rank selection.** Compute $C = U \Sigma V^T$ and determine the
  effective rank by counting singular values above a tight threshold
  (`min(1e-12, tolerance) * sigma_max`). This is further capped by the per-mode
  rank bound (see [Optimizations](#optimizations) below).

- **Maxvol pivot selection.** Apply the maxvol algorithm (Goreinov,
  Tyrtyshnikov & Zamarashkin 1997) to the left singular vectors $U$
  to select the $r$ rows whose submatrix has approximately maximal
  determinant. These pivots identify the most "informative" (left,
  node) index pairs.

- **Form the TT core** via cross interpolation:
  $\hat{C} = U \cdot U[\text{pivots}]^{-1}$, then reshape to
  $(r_{k-1}, n_k, r_k)$. The identity $\hat{C}[\text{pivots}] = I$
  ensures exact interpolation at the selected cross points.

- **Update left index set** for dimension $k+1$ by expanding each
  pivot into its constituent (left multi-index, node index) pair.

**3. Convergence check.** After the forward sweep, skip the backward
sweep if the selection residual is below `tolerance`.

**4. Right-to-left sweep.** Analogous to L$\to$R but processes dimensions
from $d-1$ down to 1. The transposed cross matrix $C^T$ is used, and
the maxvol pivots update the right index sets.

**5. Convergence and plateau check.** After the R$\to$L sweep, evaluate error
again. The algorithm tracks the best cores seen across all checks (see
[Best-cores tracking](#best-cores-tracking)) and stops if no improvement
has been observed for three consecutive checks and the best error is below 0.001.
If another sweep is needed, the point with the largest sampled residual
supplies a candidate column at each bond below its rank cap. This can recover
a missing direction. Check accuracy on separate points for your application.

**6. Repeat** sweeps until converged, stale, or `max_sweeps` is reached.

### Maxvol algorithm

The **maximum-volume** (maxvol) algorithm is a key subroutine within TT-Cross.
Given a tall matrix $A$ of shape $(m, r)$ with $m \geq r$, it finds $r$ row
indices such that the submatrix $A[\text{idx}]$ has approximately maximal
$|\det|$.

**Why maximum volume?** The cross interpolation formula
$\hat{C} = A \cdot A[\text{idx}]^{-1}$ requires inverting the $r \times r$
submatrix $A[\text{idx}]$. A near-singular submatrix (small determinant) would
amplify errors in this inversion, producing inaccurate TT cores. Maximizing
$|\det(A[\text{idx}])|$ is equivalent to selecting the $r$ most linearly
independent rows of $A$ -- this minimizes the condition number of the inversion
and ensures numerically stable cross interpolation.

In the context of TT-Cross, each row of $A$ corresponds to a particular grid
point (a combination of left multi-index and Chebyshev node). Maxvol therefore
selects the grid points that carry the most "information" about the function,
avoiding redundant or nearly-collinear samples.

The implementation uses two phases:

1. **Initialization via column-pivoted QR.** Compute
   `Q, R, piv = qr(A.T, pivoting=True)`. The first $r$ pivot indices
   identify the $r$ most linearly independent rows of $A$ -- a good
   starting point.

2. **Iterative refinement.** Compute the coefficient matrix
   $B = A \cdot A[\text{idx}]^{-1}$ (shape $m \times r$). While
   $\max|B_{ij}| > 1.05$:
    - Find the entry $(i, j)$ with largest $|B_{ij}|$.
    - Swap: replace row $j$ in the index set with row $i$.
    - Rank-1 update of $B$ (avoids re-inverting the full matrix).

Each swap strictly increases $|\det(A[\text{idx}])|$, and the algorithm
converges in $O(r^2)$ iterations in practice.

### Coefficient conversion

After TT-Cross produces cores containing function values at Chebyshev nodes, a
**DCT-II** is applied along the middle axis of each core to convert from function
values to Chebyshev expansion coefficients:

```python
from scipy.fft import dct

# core shape: (r_{k-1}, n_k, r_k)
coeff_core = dct(core[:, ::-1, :], type=2, axis=1) / n_k
coeff_core[:, 0, :] /= 2
```

The reversal (`::-1`) converts from ascending to descending node order, which is
the convention expected by the DCT-II. The division by $n_k$ normalizes the
transform, and halving the zeroth coefficient accounts for the Chebyshev series
convention ($\frac{c_0}{2} T_0 + c_1 T_1 + \cdots$). See
[Error Estimation: Computing coefficients via DCT-II](error-estimation.md#computing-coefficients-via-dct-ii)
for the mathematical justification.

### Evaluation via TT inner product

Given the pre-computed coefficient cores $\mathcal{C}$ and a query point $p$,
evaluation computes the inner product:

$$I(p) = \langle \mathcal{C},\, \mathcal{T}_p \rangle$$

where $\mathcal{T}_p$ is a rank-1 tensor whose entries are Chebyshev polynomial
values $[T_0(\tilde{x}_k), T_1(\tilde{x}_k), \ldots, T_{n_k-1}(\tilde{x}_k)]$
at the scaled query coordinate $\tilde{x}_k$ in each dimension $k$.

In practice, this inner product is computed as a chain of matrix contractions:

```python
result = np.ones((1, 1))
for k in range(num_dims):
    q = chebyshev_polynomials(scaled_x[k], n_nodes[k])   # (n_k,)
    v = np.einsum('j,ijk->ik', q, coeff_cores[k])        # (r_{k-1}, r_k)
    result = result @ v
value = result[0, 0]
```

Each step contracts one dimension, reducing the chain until a scalar remains.
The cost is $O(d \cdot n \cdot r^2)$ per point.

## Optimizations

PyChebyshev's TT-Cross implementation includes several optimizations that
reduce function evaluations by **10--20x** compared to a naive implementation.

### Eval caching

Function evaluations are cached in a dictionary keyed by the grid index tuple.
When the same grid point is needed again -- whether during the R$\to$L sweep
of the same iteration, or in subsequent sweeps -- the cached value is returned
without another call to the pricing function.

### Per-mode rank caps

At bond $k$, the theoretical maximum TT rank is
$\min(\prod_{i<k} n_i,\; \prod_{i \geq k} n_i)$. For example, with 5 dimensions
of 11 nodes each, the first bond can have rank at most $\min(11, 14641) = 11$.
PyChebyshev automatically caps the rank at each bond to this theoretical limit,
preventing the algorithm from attempting ranks that are mathematically impossible.

### SVD-based adaptive rank

Instead of always using `max_rank` columns from a QR decomposition, the cross
matrix is decomposed via SVD. Singular values below `min(1e-12, tolerance) * sigma_max`
are dropped, so dimensions where the function has low effective rank naturally
get smaller cores. For the 5D Black-Scholes example, this produces adaptive ranks
`[1, 11, 13, 13, 8, 1]`. The first and last interior ranks cannot exceed 11.
The middle two could reach the requested cap of 15.

### Best-cores tracking

Every half-sweep scores candidates on the same points. Grids with at most
64 entries are checked exhaustively. On larger grids, 32 distinct random points
guide selection and enrichment. Another 32 points outside that set check a fit
that meets the tolerance. If it fails there, those points join the first set,
32 new ones replace them and the sweeps go on. Either set can overlap sampled
fibers. These checks need at most 64 extra function calls, plus 32 for each
rejected fit.

`build()` gives a `RuntimeWarning` when the fit misses `tolerance`. `tt.cross_diagnostics`
holds the details. The residual is the L2 norm of the error
divided by the L2 norm of the function on the check set, or the absolute L2
error when that denominator is zero. It measures the selected value cores
before the coefficient transform. The stop reason is one of the following.

- `tolerance` means all applicable grid checks passed.
- `verification_failed` means the second sample rejected an apparent success and
  no sweeps were left.
- `stagnation` means three checks without a 10% improvement while the best
  error was below 0.001.
- `sweep_limit` means the sweep budget ran out.

The best candidate is retained even when its improvement is below 10%.
Check the fit on separate physical inputs before relying on it off the grid.

### Name the points that matter

The random checks can miss a narrow peak, and the build then reports success.
If you know where something happens, name the point:

```python
# At the money, at the shortest maturity. One row per point.
tt.build(check_points=[[100, 100, 0.25, 0.15, 0.05]])
```

The sweeps must then fit the grid node nearest to each point. After the build,
the model is compared with the function at the points themselves. A warning
that says to use more nodes means that the peak is too narrow for the grid.
This does not find features that you did not name.

### TT-SVD (validation build)

For moderate dimensions ($d \leq 6$), the `method='svd'` option builds the
full tensor and decomposes it via sequential truncated SVD. This produces
**optimal** TT ranks (up to the SVD truncation tolerance) and is useful for:

- Validating TT-Cross accuracy against the best possible TT decomposition.
- Confirming that the function's intrinsic TT rank structure matches
  expectations.
- Problems where the function is cheap to evaluate and a full tensor build
  is acceptable.

```python
# TT-SVD — for validation or moderate dimensions
tt.build(method="svd")
```

In TT-SVD, singular values below `tolerance * sigma_max` are discarded at each
unfolding. For a separable function like $\sin(x) + \sin(y) + \sin(z)$, TT-SVD
finds exact rank `[1, 2, 2, 1]`.

When `max_rank` cuts off larger singular values, `build(method="svd")` and `from_values()`
give a `RuntimeWarning`. The fit can then be far less accurate than `tolerance`.

## Controlling Accuracy

### `max_rank`

The TT rank controls how much "coupling" between dimensions the approximation can
capture. Higher rank means more accurate, but more expensive to build and store.

| `max_rank` | Typical use |
|------------|-------------|
| 5--10 | Smooth, nearly separable functions |
| 10--15 | General smooth functions (e.g., Black-Scholes) |
| 20--30 | Functions with strong nonlinear coupling |

!!! tip "Start low, increase if needed"
    Begin with `max_rank=10` and compare with the true function at points you hold out.
    If the error is too large, increase to 15 or 20. Do not use `error_estimate()` for
    this: it does not measure rank error.

The quick start uses 11 nodes per dimension, `tolerance=1e-5` and build seed 42. The
table gives the largest absolute price error against `black_scholes_5d`
on 50 held-out points generated with
`np.random.default_rng(42).uniform([80,90,.25,.15,.01], [120,110,1,.35,.08], (50,5))`.

| `max_rank` | Unique evals | Max absolute price error | TT ranks |
|------------|-------------|--------------------------|----------|
| 8 | 4,797 | 0.0101233 | [1, 8, 8, 8, 7, 1] |
| 10 | 6,738 | 0.0032940 | [1, 10, 10, 10, 7, 1] |
| 15 | 11,030 | 0.0001546 | [1, 11, 13, 13, 8, 1] |

`error_estimate()` does not show this improvement. It gives 0.0002, 0.0006 and 0.0006 for the
three rows, because it measures only whether the node counts are high enough. At `max_rank=3`
it gives 0.001 while the true error is 0.7. Check held-out prices directly.

### `tolerance`

TT-Cross requires a finite, positive convergence tolerance. Zero raises `ValueError`. The algorithm checks relative error
on a fixed set of grid points after each half-sweep. When the error drops below this
threshold, iteration stops. The default `1e-6` is appropriate for most problems.

Both sweep directions use a relative singular value cutoff of
`min(1e-12, tolerance)`. This retains weak interactions above tight
targets, subject to `max_rank` and the per-mode caps. Tightening the
tolerance cannot recover information lost to floating-point rounding.

### `max_sweeps`

The maximum number of alternating left-right sweeps. The default of 10 is
sufficient for most well-behaved functions. In practice, the best-cores tracking
and stale-check stopping mean the algorithm often finishes in 2--3 sweeps.

### Build method

The `build()` method accepts a `method` parameter:

- `method='cross'` (default): TT-Cross algorithm -- evaluates only
  $O(d \cdot n \cdot r^2)$ points. Use for high-dimensional problems.
- `method='svd'`: Builds the full tensor and decomposes via truncated SVD.
  Only feasible for moderate dimensions ($d \leq 6$), but produces optimal
  ranks and is useful for validation.

```python
# TT-Cross (default) — efficient for high dimensions
tt.build(method="cross", seed=42)

# TT-SVD — for validation or moderate dimensions
tt.build(method="svd")
```

### Error estimation

`error_estimate()` tells you whether the node counts are high enough:

```python
tt.build()
print(f"Estimated error: {tt.error_estimate():.2e}")
```

!!! warning "Approximate for TT"
    The estimate uses the last Chebyshev coefficients in each dimension. It does not
    account for rank error, so the true error can be far larger at low ranks.

## Derivatives

`ChebyshevTT` differentiates the Chebyshev basis in each dimension and contracts
it with the stored cores. This needs neither the full tensor nor a step size.
The maximum derivative order per dimension is `max_derivative_order`, 2 by default.

`eval()` and `eval_batch()` take a derivative order, as on the other classes.
`eval_multi()` computes price and Greeks in a single call:

```python
point = [100, 100, 1.0, 0.25, 0.05]

results = tt.eval_multi(point, [
    [0, 0, 0, 0, 0],  # price
    [1, 0, 0, 0, 0],  # Delta (dV/dS)
    [2, 0, 0, 0, 0],  # Gamma (d²V/dS²)
    [0, 0, 0, 1, 0],  # Vega  (dV/dsigma)
    [0, 0, 0, 0, 1],  # Rho   (dV/dr)
])
price, delta, gamma, vega, rho = results
```

!!! note "Exact for the interpolant, not for your function"
    The result is the derivative of the fitted polynomial. Errors from too few
    nodes, rank truncation or TT-Cross sampling are amplified by differentiation,
    most strongly near the domain edges. Compare important Greeks with
    analytical values or held-out checks.

## Batch Evaluation

For evaluating many points at once -- common in portfolio pricing -- use
`eval_batch()`:

```python
import numpy as np

# 1000 random points in the domain
points = np.column_stack([
    np.random.uniform(80, 120, 1000),    # S
    np.random.uniform(90, 110, 1000),    # K
    np.random.uniform(0.25, 1.0, 1000),  # T
    np.random.uniform(0.15, 0.35, 1000), # sigma
    np.random.uniform(0.01, 0.08, 1000), # r
])

prices = tt.eval_batch(points)  # (1000,) array
```

`eval_batch()` vectorizes the TT inner product over all points simultaneously
using `np.einsum` for batched matrix contractions, which is significantly
faster than calling `eval()` in a loop. Typical speedup is 15--20x.

## Performance Comparison

### PyChebyshev vs MoCaX Extend (Tensor Train)

Both PyChebyshev `ChebyshevTT` and MoCaX `MocaxExtend` build Chebyshev
interpolants in Tensor Train format. They differ in **how** the TT is
constructed:

| | PyChebyshev `ChebyshevTT` | MoCaX `MocaxExtend` |
|---|---|---|
| **Build algorithm** | TT-Cross (maxvol pivoting) | Rank-adaptive ALS on random subgrid |
| **Point selection** | Adaptive via cross interpolation | Random subset of full Chebyshev grid |
| **Eval implementation** | Vectorized NumPy (einsum, BLAS) | Python loops + deep copies |
| **Coefficient cores** | Pre-computed via DCT-II | Recomputed on every eval call |

The [benchmark results](../benchmarks.md#tensor-train-tt-vs-mocax-extend)
use a dividend yield of 0.02. This changes the function and the samples
selected by TT-Cross. The seeded benchmark used 17,567 evaluations, while
the zero-dividend quick start used 11,030.

!!! note "MoCaX results are nondeterministic"
    MoCaX uses a random subgrid for its ALS optimization, so its accuracy
    varies between runs. The benchmark page identifies the historical MoCaX run.

## Comparison with Other PyChebyshev Methods

| | `ChebyshevApproximation` | `ChebyshevTT` | `ChebyshevSlider` |
|---|---|---|---|
| **Dimensions** | $\leq 5$ (practical) | $5+$ | Any (with caveats) |
| **Build cost** | $O(n^d)$ evaluations | $O(d \cdot n \cdot r^2)$ evaluations | $\sum_i O(n_{g_i}^{|G_i|})$ evaluations |
| **Eval cost** | $O(n^d)$ via BLAS | $O(d \cdot n \cdot r^2)$ via einsum | $\sum_i O(n_{g_i}^{|G_i|})$, one small grid per slide |
| **Derivatives** | Analytical (spectral) | Analytical, up to `max_derivative_order` per dimension | Analytical (per-slide) |
| **Accuracy** | Spectral convergence | Rank-dependent | Depends on separability |
| **Best for** | Low-$d$, high-accuracy Greeks | Moderate-$d$, general functions | High-$d$, separable functions |

## Serialization

`ChebyshevTT` supports saving and loading via pickle, following the same pattern
as the other PyChebyshev classes:

```python
# Save after building
tt.save("bs_5d_tt.pkl")

# Load later (no rebuild needed)
from pychebyshev import ChebyshevTT
tt_loaded = ChebyshevTT.load("bs_5d_tt.pkl")
price = tt_loaded.eval([100, 100, 1.0, 0.25, 0.05])
```

!!! note
    The original function is **not** saved -- only the pre-computed coefficient
    cores and metadata. After loading, `eval()`, `eval_batch()`, and `eval_multi()`
    work normally, but `build()` cannot be called again without re-supplying the
    function.

## Limitations

- **Error estimates are approximate.** The `error_estimate()` method captures
  error from too few nodes but not rank error. Check held-out points.
- **Convergence depends on function structure.** TT-Cross works best for functions
  with low-rank structure (smooth, with moderate coupling between variables). Not
  all functions have good low-rank TT approximations -- highly oscillatory or
  discontinuous functions may require very high ranks.
- **Build cost grows with rank.** While $O(d \cdot n \cdot r^2)$ is much better
  than $O(n^d)$, a large `max_rank` (say, 50+) can still be expensive for costly
  functions.

## Other Operations

### Static `nodes()` and classmethod `from_values()`

```python
# Generate the Chebyshev grid without evaluating any function
grid = ChebyshevTT.nodes([[-1, 1], [-1, 1]], [10, 10])
# grid["nodes_per_dim"] is a list of per-dim arrays

# Build directly from a precomputed full tensor (skip TT-Cross)
tt = ChebyshevTT.from_values(dense, [[-1, 1], [-1, 1]])
```

The `from_values()` path runs TT-SVD compression on the input dense tensor.
Useful when function values are computed externally (e.g. on a distributed
cluster) and you want to skip TT-Cross.

### `extrude()` and `slice()`

```python
# Add a constant dim:
extruded = tt.extrude((1, (0.0, 1.0), 5))  # insert at position 1, domain [0,1], 5 nodes

# Fix a dim:
sliced = tt.slice(0, 100.0)  # fix dim 0 at 100
```

`extrude()` inserts a rank-preserving constant core (Kronecker delta on rank, c_0=1
in coefficient space). `slice()` contracts the targeted dim's core via barycentric
weights and absorbs the contracted matrix into a neighbor.

### Algebra (`+`, `-`, `*` scalar)

```python
result = tt_a + tt_b               # block-diagonal core stacking + TT-SVD rounding
result = tt_a - tt_b               # same
result = tt_a * 2.5                # scale leftmost core
result = -tt                       # negate one core
```

Result rank is automatically rounded to `max(tt_a.max_rank, tt_b.max_rank)` to
prevent rank explosion on chained operations. Rebuild both
models with a larger `max_rank` if the sum needs more accuracy.

`+=`, `-=`, `*=` and `/=` change the model itself, which keeps its derivative IDs.

`tt_a * tt_b` (TT-by-TT product) is **not supported** -- Chebyshev expansion is
linear in coefficients, but the product of two Chebyshev expansions has higher
degree and cannot fit on the same grid.

### `to_dense()`

```python
dense = tt.to_dense()  # shape tuple(n_nodes); the materialized N-D tensor
```

Inverse of `from_values()`. Useful for inspection or piping through
`ChebyshevApproximation.from_values(...)` for barycentric conversion.
Use sparingly: storage is `prod(n_nodes)` floats.

## References

- Goreinov, S. A., Tyrtyshnikov, E. E. & Zamarashkin, N. L. (1997).
  "A theory of pseudoskeleton approximations." *Linear Algebra and its
  Applications* 261:1--21.
- Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on
  Scientific Computing* 33(5):2295--2317.
- Oseledets, I. V. & Tyrtyshnikov, E. E. (2010). "TT-cross approximation for
  multidimensional arrays." *Linear Algebra and its Applications* 432(1):70--88.
- Ruiz, I. & Zeron, M. (2022). *Machine Learning for Risk Calculations.*
  Wiley Finance. Chapter 6.
- Savostyanov, D. V. & Oseledets, I. V. (2011). "Fast adaptive interpolation
  of multi-dimensional arrays in tensor train format." *Proceedings of the 7th
  International Workshop on Multidimensional (nD) Systems*, pp. 1--8.
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.*
  SIAM. Chapter 4 (Chebyshev series and DCT-II).

## API Reference

::: pychebyshev.tensor_train.ChebyshevTT
    options:
      show_source: false
      docstring_style: numpy
      members_order: source
