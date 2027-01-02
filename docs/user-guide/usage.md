# Usage Patterns

## Basic Workflow

Every PyChebyshev workflow follows three steps:

1. **Define** a callable function
2. **Build** the interpolant (evaluates at Chebyshev nodes, pre-computes weights)
3. **Query** at arbitrary points

```python
import math
from pychebyshev import ChebyshevApproximation

def normal_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))

def black_scholes_call(x):
    S, K, T, sigma, r = x
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * normal_cdf(d1) - K * math.exp(-r * T) * normal_cdf(d2)

cheb = ChebyshevApproximation(
    black_scholes_call,
    domain=[[80, 120], [90, 110], [0.25, 1.0], [0.15, 0.35], [0.01, 0.08]],
    n_nodes=[11, 11, 11, 11, 11],
).build()
result = cheb.eval([100, 100, 1.0, 0.25, 0.05])
```

## Evaluation Methods

| Method | Use it for |
|--------|------------|
| `eval(point)` | The value, or one derivative, at one point |
| `eval_batch(points)` | The value, or one derivative, at many points |
| `eval_multi(point, orders)` | Several derivatives at one point, such as a price and its Greeks |

All four classes have these methods, with the same arguments.

Every evaluation method, on all four classes, raises `ValueError` if a point lies outside the
domain, is not finite or has the wrong number of coordinates. There is no tolerance at the edges.
Each derivative order must be an integer from 0 to `max_derivative_order`, which is 2 unless you
set it in the constructor. Models from `auto_knots()`, `with_auto_order()` or a `.pcb` file start at
2; set `model.max_derivative_order` to go higher.

Simultaneous evaluations of a built fit are safe: each call uses its own temporary arrays.

### `eval()`

Without a derivative order, the result is the value. An order has one entry per dimension:

```python
point = [100, 100, 1.0, 0.25, 0.05]
price = cheb.eval(point)
delta = cheb.eval(point, [1, 0, 0, 0, 0])
```

### `eval_batch()`

Takes one row per point. A model with one input also accepts a flat array:

```python
import numpy as np

points = np.array([
    [100, 100, 1.0, 0.25, 0.05],
    [110, 100, 1.0, 0.25, 0.05],
    [90, 100, 1.0, 0.25, 0.05],
])
prices = cheb.eval_batch(points)
deltas = cheb.eval_batch(points, [1, 0, 0, 0, 0])
```

For a single point, `eval()` is faster.

### `eval_multi()`

Shares the work that the derivatives have in common:

```python
price, delta, gamma, vega, rho = cheb.eval_multi(point, [
    [0, 0, 0, 0, 0],  # price
    [1, 0, 0, 0, 0],  # delta (dV/dS)
    [2, 0, 0, 0, 0],  # gamma (d²V/dS²)
    [0, 0, 0, 1, 0],  # vega  (dV/dσ)
    [0, 0, 0, 0, 1],  # rho   (dV/dr)
])
```

## Function Signature

The function takes one argument, a list with one float per dimension, and returns a number
(or [several](#several-outputs)):

```python
def my_func(point):
    x, y, z = point
    return x**2 + y * z
```

If it needs other data, see
[Passing data to your function](ergonomics.md#passing-data-to-your-function).

## Several Outputs

One pricing run often returns many numbers, such as one price per strike. Return them as a flat
array or list. The function is still called once per node, and there is one model to keep:

```python
import numpy as np
from scipy.stats import norm
from pychebyshev import ChebyshevApproximation

strikes = np.linspace(80, 120, 40)

def smile(point):
    S, T, sigma = point
    d1 = (np.log(S / strikes) + (0.02 + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - strikes * np.exp(-0.02 * T) * norm.cdf(d2)

model = ChebyshevApproximation(smile, [[80, 120], [0.25, 2], [0.1, 0.4]], [13, 9, 9]).build()
model.n_evaluations               # 1053, where one model per strike needs 42120

model.eval([100, 1, 0.2])         # 40 prices
model.eval([100, 1, 0.2], [1, 0, 0])   # 40 deltas
model.eval_batch(points)          # shape (N, 40)

one_strike = model.output(20)     # an ordinary model of one strike
```

Derivatives, `slice()`, `extrude()`, `integrate()`, arithmetic and pickling work on all outputs
together. `roots()`, `minimize()`, `maximize()`, `sobol_indices()`, the 2-D plots and the binary
format need one output, so call `output(j)` first.

All outputs share one grid. With `error_threshold`, the grid grows until the worst output meets the
threshold, so put outputs of very different size on a similar scale first. `error_estimate()` also
covers all outputs at once.

Only `ChebyshevApproximation` takes several outputs. To use values computed elsewhere, give
`from_values()` an array with the outputs on an extra last axis.

## Next Steps

- [Computing Greeks](greeks.md) -- analytical derivatives via spectral differentiation
- [Chebyshev Algebra](algebra.md) -- combine interpolants via `+`, `-`, `*`, `/`
- [Chebyshev Calculus](calculus.md) -- integration, rootfinding & optimization on interpolants
- [Error Estimation](error-estimation.md) -- check accuracy without test points
- [Saving & Loading](serialization.md) -- persist built interpolants for production
- For 5+ dimensions, see [Tensor Train](tensor-train.md) or [Sliding Technique](sliding.md)

## References

- Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation."
  *SIAM Review* 46(3):501--517.
