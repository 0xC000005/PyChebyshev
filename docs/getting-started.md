---
title: Get started
description: Install PyChebyshev, build a model of a pricing function, read prices and Greeks from it, and save it.
hide:
  - navigation
---

# Get started

Build a model of a pricing function, read values and Greeks from it, and save it for later.

## Installation { #installation }

PyChebyshev needs Python 3.11 or newer. NumPy and SciPy are installed with it.

```bash
pip install pychebyshev
```

To change the code itself, read [CONTRIBUTING.md](https://github.com/0xC000005/PyChebyshev/blob/main/CONTRIBUTING.md).

## Build a model

Write a function that takes one argument, a list with one number per input, and returns a number. Then give
the range of each input and the number of nodes in it.

```python
import math
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

def call(x, strike=100, rate=0.03):
    spot, vol, maturity = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

domain = [[80, 120], [0.1, 0.4], [0.25, 2]]  # spot, volatility, maturity
model = ChebyshevApproximation(call, domain, [13, 11, 11]).build()
print(model.n_evaluations)
```

```text
1573
```

The Black-Scholes formula stands in for a slow pricer here, so that you can check the results. The
build called it at every point of a 13 x 11 x 11 grid. From now on, the model does not call it again.

This page uses `ChebyshevApproximation`, the model for smooth functions of a few inputs. The home page
shows [when to use another one](index.md#choose-a-model).

## Evaluate

| Method | Use it for |
|---|---|
| `eval(point)` | The value, or one derivative, at one point |
| `eval_batch(points)` | The value, or one derivative, at many points |
| `eval_multi(point, orders)` | Several derivatives at one point, such as a price and its Greeks |

All four model classes have these methods, with the same arguments.

```python
point = [100, 0.2, 1]  # spot, volatility, maturity
price = model.eval(point)
delta = model.eval(point, [1, 0, 0])
print(f"{price:.4f}  {delta:.4f}")
```

```text
9.4134  0.5987
```

The second argument says how many times to differentiate in each input. `[1, 0, 0]` is the first derivative
in spot. Orders go up to `max_derivative_order`, 2 by default. You can raise it on a finished model:
`model.max_derivative_order = 3`. A model loaded from a `.pcb` file always starts with 2.

A point outside the domain raises `ValueError`, even if it is only just outside. So does a
point that is not finite or has the wrong number of inputs:

```python
try:
    model.eval([130, 0.2, 1])
except ValueError as error:
    print(error)
```

```text
point[0]=130.0 is outside domain [80.0, 120.0]
```

Choose ranges a little wider than the values you will ask for, because errors are often largest at the edges. If the
market moves outside them, build a new model with a wider domain.

Several threads can evaluate the same finished model at the same time.

## Several values at once

Use `eval_multi()` for a price and its Greeks. This shares the work that the derivatives have in common,
so it is faster than separate calls.

```python
price, delta, gamma, vega = model.eval_multi(
    point, [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]]
)
print(f"{price:.4f}  {delta:.4f}  {gamma:.4f}  {vega:.4f}")
```

```text
9.4134  0.5987  0.0193  38.6667
```

Vega here is per 1.00 of volatility. [Compute Greeks](user-guide/greeks.md#units) explains the units.

Use `eval_batch()` for many points. Give it one row per point:

```python
scenarios = [[90, 0.25, 1], [100, 0.25, 1], [110, 0.25, 1]]
print(model.eval_batch(scenarios).round(4))
print(model.eval_batch(scenarios, [1, 0, 0]).round(4))
```

```text
[ 6.1981 11.3484 18.0344]
[0.43   0.5968 0.7344]
```

## Ladders { #ladders }

`eval_grid()` takes one list per input and returns every combination. This is a spot and volatility
ladder. The third input, maturity, is held at six months:

```python
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

def call(x):
    spot, vol, maturity = x.T
    sd = vol * np.sqrt(maturity)
    d = (np.log(spot / 100) + (0.05 + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - 100 * np.exp(-0.05 * maturity) * ndtr(d - sd)

model = ChebyshevApproximation(
    call, [[80, 120], [0.15, 0.35], [0.25, 1]], [15, 15, 15], vectorized=True
).build()
spots, vols = [90, 100, 110], [0.18, 0.2, 0.22, 0.25]
print(model.eval_grid([spots, vols, [0.5]])[:, :, 0].round(3))
print(model.eval_grid([spots, vols, [0.5]], [1, 0, 0])[:, :, 0].round(3))  # Delta
```

```text
[[ 1.909  2.349  2.805  3.507]
 [ 6.342  6.889  7.437  8.26 ]
 [13.685 14.075 14.495 15.166]]
[[0.285 0.309 0.33  0.357]
 [0.603 0.598 0.594 0.591]
 [0.843 0.822 0.803 0.779]]
```

It exists on all four classes. On `ChebyshevApproximation` it is also fast, because it works along one
input at a time. Times in milliseconds, on models with 15 nodes per input:

| Ladder | Points | `eval_batch()` | `eval_grid()` |
|---|---|---|---|
| 21 x 11 | 231 | 0.12 | 0.04 |
| 200 x 100 | 20,000 | 7.9 | 0.09 |
| 21 x 11 x 5 | 1,155 | 0.63 | 0.06 |
| 100 x 20 x 10 | 20,000 | 13.1 | 0.10 |

On the other classes it takes as long as `eval_batch()` and saves you building the list of points.

## A function with several outputs { #several-outputs }

One pricing run often gives many numbers, such as one price per strike. Return them as a flat array or
list. The function is still called once per node, and there is one model to keep:

```python
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

strikes = np.linspace(80, 120, 5)

def smile(x):
    spot, vol, maturity = x
    sd = vol * np.sqrt(maturity)
    d = (np.log(spot / strikes) + (0.03 + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strikes * np.exp(-0.03 * maturity) * ndtr(d - sd)

model = ChebyshevApproximation(smile, [[80, 120], [0.1, 0.4], [0.25, 2]], [13, 11, 11]).build()
print(model.n_evaluations)
print(model.eval([100, 0.2, 1]).round(2))             # five prices
print(model.eval([100, 0.2, 1], [1, 0, 0]).round(3))  # five deltas

at_the_money = model.output(2)  # an ordinary model of one strike
print(round(at_the_money.eval([100, 0.2, 1]), 2))
```

```text
1573
[23.22 15.43  9.41  5.29  2.77]
[0.914 0.781 0.599 0.41  0.254]
9.41
```

- `eval_batch()` returns one row per point. Derivatives, `slice()`, `extrude()`, `integrate()`, arithmetic and
  pickling work on all outputs together.
- `roots()`, `minimize()`, `maximize()`, `sobol_indices()`, the 2-D plots and the binary format need one output.
  Call `output(j)` first.
- All outputs share one grid. With `error_threshold`, it grows until the worst output meets the threshold, so
  bring outputs of very different size to a similar scale first.
- With `vectorized=True`, return an array of shape `(m, outputs)`.
- For an ordinary model, return a plain number. An array of length 1 counts as several outputs.
- Only `ChebyshevApproximation` takes several outputs. The other classes raise an error.

## Passing data to your function { #passing-data-to-your-function }

The model passes only the point to your function. If the function needs anything else, fix it first with
`functools.partial`:

```python
from functools import partial

otm_call = ChebyshevApproximation(
    partial(call, strike=110, rate=0.05), domain, [13, 11, 11]
).build()
print(f"{otm_call.eval(point):.4f}")
```

```text
6.0401
```

A lambda works too: `lambda x: call(x, strike=110, rate=0.05)`. Use `partial` when you
[build with several processes](user-guide/slow-builds.md#parallel-builds), because a lambda cannot be sent to
another process.

## How many nodes

More nodes give a smaller error and a slower build. The number of calls is the product of the node
counts, so it grows fast: five inputs with 11 nodes each need 161,051 calls.

This loop measures the largest error at 200 random points and the eight corners of the domain:

```python
import itertools
import numpy as np

low, high = np.array(domain).T
points = np.vstack([
    np.random.default_rng(0).uniform(low, high, (200, 3)),
    list(itertools.product(*domain)),
])
exact = np.array([call(p) for p in points])

for n in (7, 11, 15, 19):
    trial = ChebyshevApproximation(call, domain, [n, n, n]).build()
    error = np.abs(trial.eval_batch(points) - exact).max()
    print(f"{n:2d} nodes  {trial.n_evaluations:5d} calls  error {error:.6f}")
```

```text
 7 nodes    343 calls  error 0.058625
11 nodes   1331 calls  error 0.003802
15 nodes   3375 calls  error 0.000164
19 nodes   6859 calls  error 0.000005
```

For a smooth function each extra node cuts the error by a roughly constant factor, until rounding takes over.
A kink stops this: [split there](user-guide/spline.md).

Start with about 10 nodes per input. Then [check the accuracy](user-guide/error-estimation.md), and add
nodes where you need them. The library can also
[choose the counts](user-guide/error-estimation.md#automatic-node-counts), at the price of more calls.

## Save

Save the model, so that you build it only once:

```python
model.save("call.pkl")
loaded = ChebyshevApproximation.load("call.pkl")
print(f"{loaded.eval(point):.4f}")
```

```text
9.4134
```

Load only files you trust: a pickle file can run code. [Save and load](user-guide/serialization.md) covers
the other format and what is not saved.
