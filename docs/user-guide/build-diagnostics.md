# Build & Diagnostics (v0.19)

Three opt-in features to improve the experience of building large interpolants
with slow functions.

## Parallel build (Approximation, Spline)

Pass `n_workers=` to the constructor to evaluate `f` in parallel via
`concurrent.futures.ProcessPoolExecutor`:

```python
cheb = ChebyshevApproximation(
    expensive_f, [[-1, 1]] * 3, [10, 10, 10],
    n_workers=4,           # 4 worker processes
).build()

# Other accepted forms:
cheb = ChebyshevApproximation(..., n_workers=None)  # sequential (default)
cheb = ChebyshevApproximation(..., n_workers=-1)    # use os.cpu_count()
```

Constraints:

- `expensive_f` must be picklable. Functions defined at the top level of a module work.
  Lambdas and functions defined inside other functions don't. To pass data, use
  [`functools.partial`](ergonomics.md#passing-data-to-your-function).
- Starting the processes takes time, often longer than a quick build. Leave
  `n_workers=None` for cheap functions.

For `ChebyshevSpline`, `n_workers` propagates to every piece's underlying
`ChebyshevApproximation` build.

## Price many points per call (`vectorized=True`)

By default a build calls your function once per point. A NumPy function spends most of that
time on starting calls. With `vectorized=True`, it gets an array with one point per row and
returns one value per row:

```python
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevTT

def black_scholes(x):                # x has shape (m, 5)
    S, K, T, sigma, r = x.T          # one column per input
    spread = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / spread
    return S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d1 - spread)   # shape (m,)

domain = [[80, 120], [90, 110], [0.25, 1], [0.15, 0.35], [0.01, 0.08]]
tt = ChebyshevTT(black_scholes, domain, [11] * 5, max_rank=15, vectorized=True).build()
```

All four classes take it, and so do `ChebyshevSpline.auto_knots()` and
`ChebyshevTT.with_auto_order()`. The points and the finished model stay the same. Build times
for this function on one machine:

| Model | Points | Calls | One point per call | `vectorized=True` |
|---|---:|---:|---:|---:|
| Dense, 7 nodes per input | 16,807 | 1 | 103 ms | 0.8 ms |
| Dense, automatic sizes, `error_threshold=0.05` | 186,383 | 14 | 1136 ms | 10 ms |
| Spline, 2 pieces, 5 nodes per input | 6,250 | 2 | 39 ms | 0.5 ms |
| Slider, 3 + 2 inputs, 9 nodes per input | 811 | 3 | 5.3 ms | 0.3 ms |
| Tensor train, 11 nodes per input | 11,486 | 19 | 89 ms | 16 ms |

It does not help when the time goes into the pricing itself. The same formula written with
`math` and called in a loop took 21 ms in the tensor train build either way. A NumPy
Monte Carlo pricer with 20,000 paths per point got slower: the slider build took 67 ms with
one point at a time, and 87 to 160 ms with 5 to 500 points at a time.

- A dense grid arrives in one call. Split it inside your function if memory is short.
- `n_workers` sends single points, so the two cannot be combined. To use several processes,
  split the batch yourself. This also works for sliders and tensor trains, which have no `n_workers`:

```python
from concurrent.futures import ProcessPoolExecutor

with ProcessPoolExecutor(4) as pool:
    def price(x):                    # slow_price takes one point
        return list(pool.map(slow_price, x.tolist()))

    tt = ChebyshevTT(price, domain, [11] * 5, vectorized=True).build()
```

## Progress bars (`verbose=2`)

```python
cheb.build(verbose=2)  # opt-in tqdm progress bar
```

Available on all four classes. By default a build prints nothing. `verbose=True` prints
its progress as text, and `verbose=2` *adds* a tqdm progress bar.

If `tqdm` isn't installed, the build emits a one-time warning and proceeds
without a bar. Install via `pip install pychebyshev[viz]`.

## Plot helpers

```python
cheb.plot_1d()                          # 1-D source: plots f(x)
cheb.plot_1d(fixed={1: 0.5, 2: 0.0})    # multi-D: pin all but one
cheb.plot_2d_surface(n_points=50)       # 3-D surface plot
cheb.plot_2d_contour(n_levels=20)       # filled contour
cheb.plot_convergence(target_error=1e-6, max_n=64)  # Approximation only; best for 1 or 2 inputs
```

All four classes support `plot_1d`, `plot_2d_surface`, `plot_2d_contour`.
`plot_convergence` is `ChebyshevApproximation`-only (Spline/Slider/TT have
different convergence regimes).

All return a matplotlib Axes — use `ax=` to compose with your own figures.

Requires `pip install pychebyshev[viz]`.
