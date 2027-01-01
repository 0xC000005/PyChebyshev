# PyChebyshev

These pages describe the development version. The
[changelog](https://github.com/0xC000005/PyChebyshev/blob/main/CHANGELOG.md) lists what the latest release
does not have yet.

**Fast multi-dimensional Chebyshev tensor interpolation with analytical derivatives.**

PyChebyshev builds a Chebyshev interpolant of any smooth function in up to N dimensions, then evaluates it and its derivatives in microseconds using vectorized NumPy operations. Four classes cover different use cases:

- **[`ChebyshevApproximation`](user-guide/usage.md)** — full tensor interpolation with analytical derivatives (up to ~5 dimensions)
- **[`ChebyshevSpline`](user-guide/spline.md)** — piecewise Chebyshev interpolation with knots at known singularities (kinks, discontinuities)
- **[`ChebyshevTT`](user-guide/tensor-train.md)** — Tensor Train format via TT-Cross for 5+ dimensions
- **[`ChebyshevSlider`](user-guide/sliding.md)** — additive decomposition for separable high-dimensional functions

## Key Features

- **Spectral accuracy** — exponential error decay as node count increases
- **Chebyshev Splines** — piecewise interpolation at kinks restores spectral convergence for non-smooth functions
- **Arithmetic operators** — combine interpolants via `+`, `-`, `*`, `/` for portfolio-level proxies
- **Extrusion & slicing** — add or fix dimensions to combine interpolants across different risk-factor sets
- **Pre-computed values** — generate nodes first, evaluate externally, load values later (`nodes()` + `from_values()`)
- **Integration, rootfinding & optimization** — spectral calculus directly on interpolants, no re-evaluation needed
- **Analytical derivatives** — via spectral differentiation matrices (no finite differences)
- **Tensor Train** — TT-Cross builds from O(d·n·r²) evaluations instead of O(n^d)
- **Fast evaluation** — ~0.065 ms per query (price), ~0.29 ms for price + 5 Greeks
- **Save & load** — persist built interpolants to disk; rebuild-free deployment
- **Pure Python** — NumPy + SciPy only, no compiled extensions needed

## Quick Example

```python
import math
from pychebyshev import ChebyshevApproximation

# Define any smooth function
def my_func(x):
    return math.sin(x[0]) * math.exp(-x[1])

# Build interpolant
cheb = ChebyshevApproximation(
    my_func,
    domain=[[-1, 1], [0, 2]],
    n_nodes=[15, 15],
).build()

# Evaluate
value = cheb.eval([0.5, 1.0])

# First derivative with respect to x[0]
dfdx = cheb.eval([0.5, 1.0], [1, 0])
```

## Installation

PyChebyshev requires **Python 3.11 or newer**.

```bash
pip install pychebyshev
```

<!-- No optional dependencies needed — all evaluation uses BLAS via NumPy -->

## Performance

For 200 points in the 5D Black-Scholes benchmark, the dense PyChebyshev interpolant had a maximum relative price error of 0.0467%. See [Benchmarks](benchmarks.md) for the sampling procedure, timings, Greek errors and separate Tensor Train results.
