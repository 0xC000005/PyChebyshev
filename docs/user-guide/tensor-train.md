---
title: "Many inputs: tensor train"
description: Use ChebyshevTT when a function has too many inputs for a full grid and the inputs affect each other.
---

# Many inputs: tensor train

`ChebyshevTT` models a function of many inputs without calling it on the full grid.

## When to use it

A full grid with 11 nodes in each of five inputs needs 161,051 calls. Each further input multiplies that by 11.
`ChebyshevTT` picks a small part of the grid, calls your function there, and fills in the rest from the pattern it
finds.

<figure markdown="span">
  ![Numbers stored against the number of inputs. The full grid reaches trillions at 12 inputs, a tensor train of rank 5 needs about 3,000 and a slider with pairs of inputs about 700.](../images/grid-cost-light.svg#only-light)
  ![Numbers stored against the number of inputs. The full grid reaches trillions at 12 inputs, a tensor train of rank 5 needs about 3,000 and a slider with pairs of inputs about 700.](../images/grid-cost-dark.svg#only-dark)
  <figcaption>Figure 1. Why the full grid stops working. Each extra input multiplies it by 11, but only adds a little to a tensor train or a slider. The line for the tensor train assumes that rank 5 is enough.</figcaption>
</figure>

It works when the function is smooth and the pattern is simple enough. Test points tell you whether it is.

- If you can afford the full grid, use [`ChebyshevApproximation`](../getting-started.md). It is simpler and has no
  rank to choose.
- If the inputs fall into groups that barely affect each other, [sliding](sliding.md) needs even fewer calls.

The [home page](../index.md#choose-a-model) compares all four model classes.

## Quick start { #quick-start }

A Black-Scholes call with all five inputs free. It has a formula, so here it stands in for a slow pricer.

```python
import math
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevTT

def call(x):
    spot, strike, maturity, vol, rate = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

domain = [[80, 120], [90, 110], [0.25, 1], [0.15, 0.35], [0.01, 0.08]]
tt = ChebyshevTT(
    call, domain, n_nodes=[11] * 5, max_rank=15, tolerance=1e-5
).build(seed=42)

point = [100, 100, 1, 0.25, 0.05]
print(f"model {tt.eval(point):.4f}, exact {call(point):.4f}")
print(f"{tt.total_build_evals:,} calls, ranks {tt.tt_ranks}")
```

```text
model 12.3360, exact 12.3360
11,030 calls, ranks [1, 11, 13, 13, 8, 1]
```

That is 7% of the full grid. The build starts from random grid points. The seed makes it repeatable, and 0 is the
default. Call counts and ranks can differ a little on another machine.

## Choose `max_rank`

The [ranks](concepts.md#tensor-train) say how complicated the link is between the inputs on either side of a cut.
`max_rank` limits them. A higher limit allows a better fit and costs more calls.

Start with the default of 10 and compare the model with your function at points it has not seen. Raise the limit until
the error is small enough:

```python
low, high = np.array(domain).T
points = np.random.default_rng(42).uniform(low, high, (50, 5))
exact = np.array([call(p) for p in points])

print("max_rank   calls  max error  error_estimate()")
for max_rank in [3, 8, 10, 15]:
    trial = ChebyshevTT(
        call, domain, n_nodes=[11] * 5, max_rank=max_rank, tolerance=1e-5
    ).build(seed=42)
    error = np.max(np.abs(trial.eval_batch(points) - exact))
    calls, estimate = trial.total_build_evals, trial.error_estimate()
    print(f"{max_rank:8} {calls:7,} {error:10.4f} {estimate:10.4f}")
```

```text
max_rank   calls  max error  error_estimate()
       3     814     0.7388     0.0011
       8   4,797     0.0101     0.0002
      10   6,738     0.0033     0.0006
      15  11,030     0.0002     0.0006
```

`max error` is the largest error at the 50 test points. The first three builds also give a `RuntimeWarning`, because
they miss the tolerance.

**`error_estimate()` does not see rank error.** With `max_rank=3` it gives 0.001 while the true error is 0.7. It only
hints at whether there are enough nodes. Always use test points, and more than 50 before you rely on a model: see
[Check the accuracy](error-estimation.md).

If a higher `max_rank` no longer helps, add nodes.

## `tolerance`

The relative error that the build aims for at sampled grid points, 1e-6 by default. If it cannot reach it, you get a
`RuntimeWarning`: raise `max_rank`, or loosen `tolerance` if the accuracy is good enough for you.

`tt.cross_diagnostics` says how the build ended:

```python
print(tt.cross_diagnostics.stop_reason)
```

```text
tolerance
```

`tolerance` means that the build met its target at the grid points it checked. Between the nodes the error can be
larger. [How it works](concepts.md#tensor-train) lists the other reasons.

## Name the points that matter { #check-points }

A build checks itself at a few points. These can miss a narrow peak, and the build then reports success. If you
know where something happens, name the point:

```python
import numpy as np
from pychebyshev import ChebyshevTT

def smooth_with_peak(x):
    return np.exp(-0.3 * x.sum(axis=1)) + 5 * np.exp(-40 * ((x - 0.3) ** 2).sum(axis=1))

peak = [0.3] * 5
exact = smooth_with_peak(np.array([peak]))[0]
model = ChebyshevTT(smooth_with_peak, [[-1, 1]] * 5, [51] * 5, tolerance=1e-5, vectorized=True)

print(f"{abs(model.build().eval(peak) - exact):.0e}")
print(f"{abs(model.build(check_points=[peak]).eval(peak) - exact):.0e}")
```

```text
5e+00
2e-07
```

The first build missed the peak without a warning. With `check_points`, the build must fit the grid node nearest to each
point. The finished model is then compared with your function at the points themselves. If it is wrong there, you get a
`RuntimeWarning`: use more nodes or a smaller tolerance. Peaks that you did not name can still be missed.
`ChebyshevTT.with_auto_order()` takes `check_points` too.

## Derivatives { #derivatives }

Derivatives work as in the other classes, up to `max_derivative_order` in each input, 2 by default:

```python
price, delta, gamma, vega, rho = tt.eval_multi(point, [
    [0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [2, 0, 0, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1],
])
print(f"Delta {delta:.4f}, Gamma {gamma:.5f}, Vega {vega:.3f}, Rho {rho:.3f}")
```

```text
Delta 0.6274, Gamma 0.01514, Vega 37.842, Rho 50.406
```

The exact values are 0.6274, 0.01514, 37.842 and 50.405.

These are exact derivatives of the model, not of your function. Each derivative makes the fitting error larger, most
of all near the edges of the domain, so check Greeks separately. [Compute Greeks](greeks.md#units) explains the units.

## Many points

`eval_batch()` takes one row per point. It is much faster than a loop: see the [benchmarks](../benchmarks.md).

```python
values = tt.eval_batch(points)
deltas = tt.eval_batch(points, [1, 0, 0, 0, 0])
```

### Every first derivative of a whole book { #several-derivatives }

To get several derivatives at many points, pass a list of orders to `eval_batch()`. The result has
one row per point and one column per order:

```python
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevTT

def black_scholes(x):  # one row per point
    spot, strike, maturity, vol, rate = x.T
    sd = vol * np.sqrt(maturity)
    d = (np.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * np.exp(-rate * maturity) * ndtr(d - sd)

domain = [[80, 120], [90, 110], [0.25, 1], [0.15, 0.35], [0.01, 0.08]]
tt = ChebyshevTT(
    black_scholes, domain, [11] * 5, max_rank=15, tolerance=1e-5, vectorized=True
).build()

lo, hi = np.transpose(domain)
trades = np.random.default_rng(0).uniform(lo, hi, (10_000, 5))

orders = np.vstack([np.zeros(5, int), np.eye(5, dtype=int)])  # the value, then each input
table = tt.eval_batch(trades, orders)
print(table.shape)

spot, strike, maturity, vol, rate = trades.T
d = (np.log(spot / strike) + (rate + vol**2 / 2) * maturity) / (vol * np.sqrt(maturity))
print(f"largest price error {np.abs(table[:, 0] - black_scholes(trades)).max():.4f}")
print(f"largest delta error {np.abs(table[:, 1] - ndtr(d)).max():.4f}")
```

```text
(10000, 6)
largest price error 0.0008
largest delta error 0.0002
```

Ask for everything in one call. A tensor train is a chain of small matrices, one per input. The delta
of one input changes one link, so the products to its left and right are computed once and shared by
all the deltas. Microseconds per point, for 20,000 points and 11 nodes per input:

| Inputs | Largest rank | Value only | Value and all deltas, one call per order | In one call |
|---|---|---|---|---|
| 5 | 11 | 1.3 | 9.6 | 2.8 |
| 10 | 13 | 2.3 | 31 | 6.0 |
| 20 | 15 | 4.1 | 93 | 9.4 |

At a single point, `eval_multi()` shares the work in the same way: 0.55 ms for the value and 20
deltas, against 4.1 ms for 21 calls of `eval()`. Timings are from one machine.

- Columns follow your list and your input order, also after `reorder()` or `with_auto_order()`.
- Second derivatives in one input share the work too. A mixed derivative shares only the
  part of the chain outside its inputs.
- The answers are the same as from separate calls. Sharing makes them faster, not more accurate.

## Input order { #input-order }

The order of the inputs matters. Inputs that affect each other should sit next to each other, because that keeps the
ranks small. Take a book of three calls on three stocks, with the spots listed first and the volatilities last:

<figure markdown="span">
  ![Two chains of four inputs. In the order x, y, z, w the ranks are 2, 1, 2 and the model stores 64 numbers. In the order x, z, y, w the ranks are 2, 4, 2 and it stores 160.](../images/tt-order-light.svg#only-light)
  ![Two chains of four inputs. In the order x, y, z, w the ranks are 2, 1, 2 and the model stores 64 numbers. In the order x, z, y, w the ranks are 2, 4, 2 and it stores 160.](../images/tt-order-dark.svg#only-dark)
  <figcaption>Figure 2. The function is (1 + xy)(1 + zw), with 8 nodes per input. The lines between two inputs show the rank. Keep partners together and little has to pass through the middle.</figcaption>
</figure>

```python
def book(x):
    """Inputs: three spots, then the three volatilities."""
    return sum(call([x[i], strike, 1, x[i + 3], 0.03])
               for i, strike in enumerate([95, 100, 105]))

book_domain = [[80, 120]] * 3 + [[0.1, 0.4]] * 3
settings = {"n_nodes": [11] * 6, "max_rank": 15, "tolerance": 1e-5}

as_given = ChebyshevTT(book, book_domain, **settings).build()
ordered = ChebyshevTT.with_auto_order(book, book_domain, **settings)

for model in [as_given, ordered]:
    print(f"order {model.dim_order}, ranks {model.tt_ranks}, "
          f"{model.total_build_evals:,} calls")
```

```text
order [0, 1, 2, 3, 4, 5], ranks [1, 8, 13, 13, 13, 7, 1], 19,526 calls
order [0, 3, 1, 4, 2, 5], ranks [1, 9, 2, 9, 2, 8, 1], 22,330 calls
```

`with_auto_order()` put each volatility next to its own spot. After reordering you still use your own order of the
inputs everywhere: in points, derivative orders, `slice()` and the rest. Only `dim_order` shows how the model is
stored.

**What it costs.** `with_auto_order()` first builds your order, then searches on that model without calling your
function, then builds the best order it found. The count above covers both builds. The second one needed only 2,804
calls, so save the order if you will build again. If your order misses the tolerance, there is one more build on a
coarse grid.

If you know which inputs belong together, list them that way yourself and use plain `build()`.

**What it can miss.** The search tries one input at a time, so a better order can exist. With eight or more inputs
that all affect each other, it can fail when your order misses the tolerance.

**Adding two models.** They must be stored in the same order. Use `reorder()` on one of them first:

```python
both = as_given.reorder(ordered.dim_order) + ordered
print(both.dim_order)
```

```text
[0, 3, 1, 4, 2, 5]
```

`reorder()` does not call your function. It can raise the ranks, and it rounds to the model's own `max_rank` and
`tolerance` unless you pass others. You get a `RuntimeWarning` if `max_rank` is too small for the new order. See
[Combine trades](algebra.md) for the other rules.

## Small grids (SVD)

With few inputs you can call the function on the full grid and compress the result. This finds the ranks from every grid
value, not a sample, so it is a good check on the default method:

```python
def waves(x):
    return math.sin(x[0]) + math.sin(x[1]) + math.sin(x[2])

small = ChebyshevTT(waves, [[-1, 1]] * 3, n_nodes=[11] * 3).build(method="svd")
print(small.tt_ranks, f"{small.total_build_evals:,} calls")
```

```text
[1, 2, 2, 1] 1,331 calls
```

If you already have the values on a full grid, use [`from_values()`](from-values.md) instead.

## What goes wrong

| What you see | What to do |
|---|---|
| A `RuntimeWarning` that the tolerance was missed | Check the error at test points. If it is too large, raise `max_rank` |
| A higher `max_rank` does not help | Add nodes |
| The ranks always reach `max_rank` | Try another input order. If that fails, the function may not suit this format |
| The function has a kink or a jump | More nodes help only slowly. Build one model on each side of it |
| The build makes too many calls | Lower `max_rank`, use fewer nodes, or try [sliding](sliding.md) |
