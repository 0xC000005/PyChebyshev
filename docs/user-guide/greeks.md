# Computing Greeks

PyChebyshev computes option Greeks (and any partial derivatives) analytically
using spectral differentiation matrices — no finite differences needed.

## Derivative Specification

Derivatives are specified as a list of integers, one per dimension. Each integer
is the derivative order with respect to that dimension.

For a 5D function $V(S, K, T, \sigma, r)$:

| Greek | `derivative_order` | Mathematical |
|-------|-------------------|--------------|
| Price | `[0, 0, 0, 0, 0]` | $V$ |
| Delta | `[1, 0, 0, 0, 0]` | $\partial V / \partial S$ |
| Gamma | `[2, 0, 0, 0, 0]` | $\partial^2 V / \partial S^2$ |
| Vega | `[0, 0, 0, 1, 0]` | $\partial V / \partial \sigma$ |
| Rho | `[0, 0, 0, 0, 1]` | $\partial V / \partial r$ |

## Example: Black-Scholes Greeks

```python
import math
from pychebyshev import ChebyshevApproximation

def normal_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))

def black_scholes_call(x, _):
    S, K, T, sigma, r = x
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * normal_cdf(d1) - K * math.exp(-r * T) * normal_cdf(d2)

cheb = ChebyshevApproximation(
    black_scholes_call, 5,
    domain=[[80, 120], [90, 110], [0.25, 1.0], [0.15, 0.35], [0.01, 0.08]],
    n_nodes=[11, 11, 11, 11, 11],
)
cheb.build()

point = [100, 100, 1.0, 0.25, 0.05]

# All Greeks at once (most efficient)
price, delta, gamma, vega, rho = cheb.vectorized_eval_multi(point, [
    [0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [2, 0, 0, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1],
])
```

## How It Works

1. **At build time**: Pre-compute differentiation matrix $D$ from node positions
2. **At query time**: Apply $D$ to the function value tensor before barycentric interpolation
3. For second derivatives: apply $D$ twice ($D^2 \mathbf{f}$)
4. Interpolate the resulting derivative values to the query point

This provides **exact derivatives of the interpolating polynomial**. Because the
differentiation matrix computes derivatives of the degree-$n$ polynomial $p(x)$
exactly (within machine precision), and $p(x)$ converges spectrally to $f(x)$,
the derivative $p'(x)$ also converges spectrally to $f'(x)$
(Trefethen 2013, Ch. 21).

See [Berrut & Trefethen (2004)](https://people.maths.ox.ac.uk/trefethen/barycentric.pdf)
for the derivation of the differentiation matrix formulas. For the full theory of
spectral differentiation, see Trefethen (2013), *Approximation Theory and Approximation
Practice*, SIAM, Chapter 21.

!!! note "Tensor Train derivatives"
    `ChebyshevTT` differentiates the Chebyshev basis analytically, up to
    `max_derivative_order` per dimension, without forming the full tensor. Accuracy depends on the node
    counts and rank error. See
    [Tensor Train: Derivatives](tensor-train.md#derivatives).

## Accuracy

Errors depend on the derivative and the evaluation point. In the [dense 5D benchmark](../benchmarks.md), the largest relative error across the five Greeks was 0.8139% for delta. The maximum for vega was 0.1034%. When the reference Greek is near zero, also check absolute error.

## References

- Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation."
  *SIAM Review* 46(3):501--517.
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.*
  SIAM. Chapter 21.
