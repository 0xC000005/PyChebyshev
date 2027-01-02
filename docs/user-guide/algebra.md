---
title: Combine trades
description: Add fitted models into one model of the whole book, including trades that depend on different inputs.
---

# Combine trades

Add fitted models together, and one evaluation prices the whole book.

If you can, fit the whole book once: make a function that returns its total value. Add models when the
trades were fitted separately.

## Quick start

The book here holds 40 calls with strikes from 85 to 115. A call has a formula, so it only stands in for
a slow pricer.

```python
import math
from functools import partial, reduce
from operator import add

import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

def call(x, strike=100, rate=0.03):
    spot, vol, maturity = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

domain = [[80, 120], [0.1, 0.4], [0.25, 2]]  # spot, volatility, maturity
strikes = np.linspace(85, 115, 40)
trades = [
    ChebyshevApproximation(
        partial(call, strike=k), domain, [13, 11, 11]
    ).build()
    for k in strikes
]

book = reduce(add, trades)

point = [100, 0.2, 1]
print(f"book   {book.eval(point, [0, 0, 0]):.4f}")
print(f"direct {sum(call(point, strike=k) for k in strikes):.4f}")
print(f"Delta  {book.eval(point, [1, 0, 0]):.4f}")
```

```text
book   406.1944
direct 406.1942
Delta  23.8546
```

Use `reduce`, because Python's `sum()` starts from the number 0 and a model cannot be added to a number.

The book is a normal model. It has the same size as one trade, and you can evaluate it, differentiate it or
save it. Adding these models changes nothing but rounding:

```python
low, high = np.array(domain).T
scenarios = np.random.default_rng(0).uniform(low, high, (2000, 3))

together = book.eval_batch(scenarios, [0, 0, 0])
one_by_one = sum(trade.eval_batch(scenarios, [0, 0, 0]) for trade in trades)
print(np.max(np.abs(together - one_by_one)) < 1e-10)
```

```text
True
```

For these 2,000 scenarios the book took 1 ms and the 40 separate models took 39 ms, on one thread of
an Intel Core i7-12700K.

The errors of the trades can add up, so [check the accuracy](error-estimation.md) of the book and not only
of each trade.

## Weights and hedges

You can add, subtract and negate models, and multiply or divide them by a number. `+=`, `-=`, `*=` and `/=`
change the model on the left.

```python
spread = 100 * trades[0] - 50 * trades[-1]
print(f"{spread.eval(point, [0, 0, 0]):.2f}")
```

```text
1720.16
```

## Different inputs { #different-inputs }

Two trades often depend on different inputs. `extrude()` adds an input that the model ignores, so that both
trades end up with the same inputs. Here one trade depends on spot and rate, the other on spot and volatility.

```python
def rate_trade(x):
    spot, rate = x
    return call([spot, 0.2, 1], rate=rate)

def vol_trade(x):
    spot, vol = x
    return call([spot, vol, 1], strike=110)

spots, vols, rates = (80, 120), (0.1, 0.4), (0.01, 0.08)
a = ChebyshevApproximation(rate_trade, [spots, rates], [13, 7]).build()
b = ChebyshevApproximation(vol_trade, [spots, vols], [13, 11]).build()

# The common inputs are spot, rate, volatility.
a3 = a.extrude((2, vols, 11))  # add volatility at position 2
b3 = b.extrude((1, rates, 7))  # add the rate at position 1
both = a3 + b3

print(f"model  {both.eval([100, 0.05, 0.25], [0, 0, 0]):.4f}")
print(f"direct {rate_trade([100, 0.05]) + vol_trade([100, 0.25]):.4f}")
```

```text
model  17.7064
direct 17.7064
```

Each new input is `(position, (low, high), nodes)`. The position counts in the result, and 0 puts the input
first. Use the range and the node count of the other model. To add several inputs, pass a list.

`slice()` does the opposite: it fixes an input at one value and removes it.

```python
today = both.slice(1, 0.05)  # fix the rate: spot and volatility are left
print(f"{today.eval([100, 0.25], [0, 0]):.4f}")
```

```text
17.7064
```

To fix several inputs, pass pairs: `both.slice([(1, 0.05), (2, 0.25)])`. At least one input must be left.
On a knot of a spline, `slice()` uses the piece to the right.

Neither step adds an error of its own. Both work on all four classes.

## A table of trades and scenarios { #trades-scenarios }

Trades and scenarios are two separate lists of points, not ladders. Put the trade terms first in the
model. Then the whole table is three matrices multiplied:

```python
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

def call(x):
    strike, maturity, spot, vol = x.T
    sd = vol * np.sqrt(maturity)
    d = (np.log(spot / strike) + (0.05 + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * np.exp(-0.05 * maturity) * ndtr(d - sd)

terms, market = [[90, 110], [0.25, 1]], [[80, 120], [0.15, 0.35]]
model = ChebyshevApproximation(call, terms + market, [11] * 4, vectorized=True).build()

rng = np.random.default_rng(0)
trades = rng.uniform([90, 0.25], [110, 1], (1000, 2))
scenarios = rng.uniform([80, 0.15], [120, 0.35], (200, 2))

left = ChebyshevApproximation(None, terms, [11, 11], defer_build=True).basis(trades)
right = ChebyshevApproximation(None, market, [11, 11], defer_build=True).basis(scenarios)
table = left @ model.tensor_values.reshape(121, 121) @ right.T
print(table.shape, abs(table[7, 3] - model.eval([*trades[7], *scenarios[3]])) < 1e-10)
```

```text
(1000, 200) True
```

With five inputs (two trade terms, three market inputs, 11 nodes each), 1,000 trades and 200 scenarios
took 8 ms this way and 3.0 s with `eval_batch()` on all 200,000 pairs. The Black-Scholes formula itself
took 6 ms in NumPy, so this only pays when the real pricer is slow.

## Rules

Both models must have the same:

- domain, node counts and `max_derivative_order`
- knots, for splines
- groups and pivot point, for sliders

Different grids raise `ValueError`. Different model types raise `TypeError`. A model that is not built
raises `RuntimeError`.

```python
wide_domain = [[80, 120.001], [0.1, 0.4], [0.25, 2]]
wider = ChebyshevApproximation(call, wide_domain, [13, 11, 11]).build()
try:
    book + wider
except ValueError as error:
    print("ValueError:", str(error).split(":")[0])
```

```text
ValueError: Domain mismatch
```

Domains may differ only by rounding. Here 120 became 120.001, and that is already too much.

A new model made this way has no function. Set `model.function` first if you want to build it again.

## Products

Products are not supported. Build a model of the product instead. The product of two polynomials has a
higher degree than either of them, so it does not fit on the same grid.

## Tensor trains

- Adding two tensor trains adds their ranks. The sum is rounded back to the larger `max_rank` of the two.
  This can lose accuracy, and there is no warning. Test the sum, and build both models with a larger `max_rank` if it
  is not good enough.
- Tensor trains also need the same `dim_order`; use [`reorder()`](tensor-train.md#input-order).
- They do not check `max_derivative_order`. The result keeps that of the left model.
- `inner_product()` multiplies the Chebyshev coefficients of two models and adds them up. It is not the
  integral of f times g.
