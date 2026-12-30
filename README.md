# PyChebyshev

[![PyPI version](https://img.shields.io/pypi/v/pychebyshev)](https://pypi.org/project/pychebyshev/)
[![Python versions](https://img.shields.io/pypi/pyversions/pychebyshev)](https://pypi.org/project/pychebyshev/)
[![Tests](https://github.com/0xC000005/PyChebyshev/actions/workflows/test.yml/badge.svg)](https://github.com/0xC000005/PyChebyshev/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/0xC000005/PyChebyshev/graph/badge.svg)](https://codecov.io/gh/0xC000005/PyChebyshev)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**A fast Python library for multi-dimensional Chebyshev tensor interpolation with analytical derivatives**

PyChebyshev builds numerical surrogates with NumPy and SciPy. You can evaluate prices and sensitivities repeatedly after sampling the original function on a Chebyshev grid.

## Performance comparison

In a 5D Black-Scholes benchmark, both dense models used 11 nodes per dimension. The table reports the largest relative errors across 200 shared test points. The Greek column takes the maximum across delta, gamma, vega, theta and rho.

| Method | Max price error | Max Greek error | Mean price query |
|---|---:|---:|---:|
| PyChebyshev 0.21.1 | 0.0467% | 0.8139% | 0.0766 ms |
| MoCaX Standard 4.3.1 | 0.0315% | 0.3920% | 0.4898 ms |

These timings come from one run on an i7-12700K. See the [benchmark setup, per-Greek errors and separate TT results](https://0xc000005.github.io/PyChebyshev/benchmarks/).

---

## Visual Comparison: Spectral Convergence

### Error Surface at 12×12 Nodes

**Chebyshev Barycentric (Python)**
<p align="center">
  <img src="https://raw.githubusercontent.com/0xC000005/PyChebyshev/main/barycentric_2d_error_n12.png" width="80%" alt="Chebyshev Barycentric Error Surface">
</p>

**MoCaX Standard (C++)**
<p align="center">
  <img src="https://raw.githubusercontent.com/0xC000005/PyChebyshev/main/mocax_2d_error_n12.png" width="80%" alt="MoCaX Error Surface">
</p>

These plots vary strike and maturity with the other inputs fixed. They illustrate a separate two-dimensional experiment.

### Convergence Analysis

**Chebyshev Barycentric**
<p align="center">
  <img src="https://raw.githubusercontent.com/0xC000005/PyChebyshev/main/barycentric_2d_convergence.png" width="80%" alt="Barycentric Convergence Plot">
</p>

**MoCaX Standard**
<p align="center">
  <img src="https://raw.githubusercontent.com/0xC000005/PyChebyshev/main/mocax_2d_convergence.png" width="80%" alt="MoCaX Convergence Plot">
</p>

The plots track price and theta errors as the interpolation grid grows from 4×4 to 12×12 nodes.

## Features

- **Full tensor interpolation** via `ChebyshevApproximation` — spectral accuracy for up to ~5 dimensions
- **Piecewise Chebyshev (splines)** via `ChebyshevSpline` — knots at kinks/discontinuities restore spectral convergence for non-smooth functions
- **Tensor Train decomposition** via `ChebyshevTT` — TT-Cross builds from O(d·n·r²) evaluations for 5+ dimensions
- **Tensor Train ALS and algebra** — `method='als'` rank-adaptive build,
  `run_completion()` to sharpen any TT without rebuilding, TT-level
  `inner_product()` and `orth_left`/`orth_right` canonicalization sweeps.
- **Sliding technique** via `ChebyshevSlider` — additive decomposition for separable high-dimensional functions
- **Arithmetic operators** (`+`, `-`, `*`, `/`) — combine interpolants into portfolio-level proxies with no re-evaluation
- **Extrusion & slicing** — add or fix dimensions to combine interpolants across different risk-factor sets
- **Integration, rootfinding & optimization** — spectral calculus directly on interpolants, no re-evaluation needed
- **Analytical derivatives** via spectral differentiation matrices (no finite differences)
- **Vectorized evaluation** using BLAS matrix-vector products (~0.065ms/query)
- **Error-driven construction** — pass `error_threshold=ε` and PyChebyshev auto-picks node counts per dimension
- **Special points in the core API** — declare kinks directly on `ChebyshevApproximation` via `special_points=[[...]]`; auto-dispatches to a piecewise Chebyshev spline.
- **Portable `.pcb` binary format** for cross-language model sharing (C, Rust,
  Julia consumers can read PyChebyshev interpolants without Python).
- **MoCaX-style ergonomics (v0.15)**: `additional_data=` ctor kwarg,
  descriptor, derivative-id registry, and introspection (`get_used_ns`,
  `get_constructor_type`, `is_construction_finished`).
- **Pure Python** — NumPy + SciPy only, no compiled extensions needed

## Acknowledgments

**Special thanks to MoCaX** for their high-quality [videos](https://www.youtube.com/@MoCaX) on YouTube explaining the mathematical foundations behind their library. These resources were invaluable for understanding and implementing the barycentric Chebyshev interpolation algorithm.

---

## Getting Started

### Installation

The development branch requires Python 3.11 or newer. Python 3.10 users can still install PyChebyshev 0.21.1 from PyPI.

```bash
pip install pychebyshev
```

### Quick Example

```python
import math
from pychebyshev import ChebyshevApproximation

# Approximate any smooth function
def my_func(x, _):
    return math.sin(x[0]) * math.exp(-x[1])

cheb = ChebyshevApproximation(
    my_func,
    num_dimensions=2,
    domain=[[-1, 1], [0, 2]],
    n_nodes=[15, 15],
)
cheb.build()

# Evaluate function value
value = cheb.vectorized_eval([0.5, 1.0], [0, 0])

# Analytical first derivative w.r.t. x[0]
dfdx = cheb.vectorized_eval([0.5, 1.0], [1, 0])

# Price + all derivatives at once (shared weights, ~25% faster)
results = cheb.vectorized_eval_multi(
    [0.5, 1.0],
    [[0, 0], [1, 0], [0, 1], [2, 0]],
)
```

### High-Dimensional Functions (Tensor Train)

For 5+ dimensional functions where full tensor grids are too expensive, use `ChebyshevTT` with TT-Cross:

```python
from pychebyshev import ChebyshevTT

tt = ChebyshevTT(
    my_func, num_dimensions=5,
    domain=[[-1, 1]] * 5,
    n_nodes=[11] * 5,
    max_rank=10,
)
tt.build()
val = tt.eval([0.5] * 5)

# Batch evaluation (much faster per point)
import numpy as np
points = np.random.uniform(-1, 1, (1000, 5))
vals = tt.eval_batch(points)
```

> **Note:** `ChebyshevTT` uses finite differences for derivatives (not analytical spectral differentiation). First-order Greeks are typically accurate to ~0.03%; see the [docs](https://0xc000005.github.io/PyChebyshev/user-guide/tensor-train/#derivatives-via-finite-differences) for details.

### Separable Functions (Sliding Technique)

For functions that decompose additively, use `ChebyshevSlider`:

```python
from pychebyshev import ChebyshevSlider

slider = ChebyshevSlider(
    my_func, num_dimensions=10,
    domain=[[-1, 1]] * 10,
    n_nodes=[11] * 10,
    partition=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
    pivot_point=[0.0] * 10,
)
slider.build()
val = slider.eval([0.5] * 10, [0] * 10)
```

See the [documentation](https://0xc000005.github.io/PyChebyshev/) for full API reference and usage guides.

---

## How It Works

PyChebyshev uses **Chebyshev tensor interpolation** to pre-compute fast approximations of smooth functions. The approach generalizes to all analytic functions, as proven by [Gaß et al. (2018)](https://arxiv.org/abs/1505.04648), which establishes (sub)exponential convergence rates for Chebyshev interpolation of parametric conditional expectations.

### Four approaches for different scales

| Class | Approach | Build Cost | Eval Cost | Derivatives |
|-------|----------|-----------|-----------|-------------|
| `ChebyshevApproximation` | Full tensor + barycentric weights | $n^d$ evals | $O(d \cdot n)$ via BLAS GEMV | Analytical (spectral) |
| `ChebyshevSpline` | Piecewise Chebyshev at knots | $\text{pieces} \times n^d$ evals | $O(d \cdot n)$ via BLAS GEMV | Analytical (per piece) |
| `ChebyshevTT` | TT-Cross + maxvol pivoting | $O(d \cdot n \cdot r^2)$ evals | $O(d \cdot n \cdot r^2)$ via einsum | Finite differences |
| `ChebyshevSlider` | Additive decomposition into slides | Sum of slide grids | Sum of per-slide evals | Analytical (per-slide) |

### Key ideas

**Barycentric interpolation** (`ChebyshevApproximation`): The barycentric formula separates *node positions* from *function values* — weights $w_i = 1/\prod_{j \neq i}(x_i - x_j)$ depend only on nodes and can be fully pre-computed. This enables $O(N)$ evaluation for all dimensions (vs. $O(N \log N)$ for polynomial coefficient approaches) and **analytical derivatives** via spectral differentiation matrices — no finite differences needed.

**Tensor Train decomposition** (`ChebyshevTT`): The full $n^d$ tensor is never formed. Instead, TT-Cross builds a chain of small 3D cores from strategically selected function evaluations (maxvol pivot selection), reducing 161,051 evaluations to ~7,400 for 5D Black-Scholes.

**BLAS vectorization**: All evaluation paths route tensor contractions through optimized BLAS routines (`numpy.dot`, `numpy.einsum`), achieving ~150x speedup over scalar loops.

For the full mathematical foundation — Chebyshev nodes, Bernstein ellipse theorem, barycentric formula, spectral differentiation matrices, and TT-Cross algorithm — see the [documentation](https://0xc000005.github.io/PyChebyshev/user-guide/concepts/).

