---
title: Slow or outside pricers
description: Build a model from prices computed in another system, or spread a slow build over several processes.
---

# Slow or outside pricers

Build a model from prices that another system computed, or spread a slow build over several processes.

## Values from another system

Ask for the grid, price every point, and load the prices. Your function never has to run inside Python.

First write the points to a file:

```python
import numpy as np
from pychebyshev import ChebyshevApproximation

domain = [[80, 120], [0.1, 0.4], [0.25, 2]]  # spot, volatility, maturity
grid = ChebyshevApproximation.nodes(domain, [13, 11, 11])
np.savetxt("points.csv", grid["full_grid"], delimiter=",")
print(grid["full_grid"].shape)
```

```text
(1573, 3)
```

Then run your pricing system on `points.csv`. This block stands in for it. It writes one price per line, in
the same order:

```python
import math
from scipy.special import ndtr

def call(x, strike=100, rate=0.03):
    spot, vol, maturity = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

with open("points.csv") as points, open("prices.csv", "w") as prices:
    for line in points:
        print(call([float(x) for x in line.split(",")]), file=prices)
```

Read the prices back and make the model:

```python
values = np.loadtxt("prices.csv").reshape(grid["shape"])
model = ChebyshevApproximation.from_values(values, domain)

point = [100, 0.2, 1]
print(f"model  {model.eval(point, [0, 0, 0]):.4f}")
print(f"direct {call(point):.4f}")
```

```text
model  9.4134
direct 9.4134
```

It works like any other model, but it has no function, so it cannot build again.

`ChebyshevTT.from_values(values, domain)` takes the same full grid and compresses it. Get the points from
`ChebyshevApproximation.nodes()`; `ChebyshevTT.nodes()` returns only the nodes of each input. Sliders have
neither method.

### Pieces

A spline has one grid per piece. Price each grid, keep the list in the same order, and pass the same knots:

```python
from pychebyshev import ChebyshevSpline

def payoff(x):
    spot, rate = x
    return max(spot - 100, 0) * math.exp(-rate)

spline_domain = [[80, 120], [0.01, 0.08]]
knots = [[100], []]
pieces = ChebyshevSpline.nodes(spline_domain, [5, 7], knots)["pieces"]
piece_values = [
    np.array([payoff(x) for x in piece["full_grid"]]).reshape(piece["shape"])
    for piece in pieces
]
spline = ChebyshevSpline.from_values(piece_values, spline_domain, knots)
print(f"{spline.eval([110, 0.05], [0, 0]):.4f} {payoff([110, 0.05]):.4f}")
```

```text
9.5123 9.5123
```

Each entry of `pieces` also has a `sub_domain`, which says where the piece lies.

### Order of the values

`values[i, j, k]` is the price at node `i` of the first input, node `j` of the second and node `k` of the
third. In `full_grid` the last input changes fastest, so a plain `reshape(grid["shape"])` is right. Do not
use `order="F"`.

A transposed array is accepted without an error, so check one known price, as above.

### Fill in the values later

With `defer_build=True` you make the model first and give it the values later. The model then holds its own
domain and node counts, so you do not have to pass them around.

```python
later = ChebyshevApproximation(None, domain, [13, 11, 11], defer_build=True)
points = later.get_evaluation_points()  # the same points, in the same order
later.set_original_function_values(values)
print(f"{later.eval(point, [0, 0, 0]):.4f}")
```

```text
9.4134
```

## Several processes { #parallel-builds }

If your function is slow and runs in Python, set `n_workers`. Save this as a script and run it:

```python title="parallel_build.py"
import time
from pychebyshev import ChebyshevApproximation

def slow_price(x):
    time.sleep(0.01)  # stands in for a slow pricer
    spot, rate = x
    return spot * (1 - rate) ** 2

if __name__ == "__main__":
    model = ChebyshevApproximation(
        slow_price, [[80, 120], [0.01, 0.08]], [20, 20], n_workers=4
    ).build()
    print(model.n_evaluations, f"{model.eval([100, 0.05], [0, 0]):.4f}")
```

```text
400 90.2500
```

With four workers this script takes 1.3 s. With one it takes 4.3 s.

Without the `if __name__ == "__main__":` line the workers fail to start on macOS, Windows, and Linux with
Python 3.14 or newer.

- `None`, the default, uses one process. `-1` uses every core.
- The function must be defined at the top level of a file. A lambda does not work. To pass data to it, use
  [`functools.partial`](../getting-started.md#passing-data-to-your-function).
- Starting the processes takes time. For a fast function one process is quicker.
- Only `ChebyshevApproximation` and `ChebyshevSpline` take `n_workers`. Sliders, tensor trains and
  `auto_knots()` raise `TypeError`.

## Progress

A build prints nothing by default. `build(verbose=True)` prints progress as text. `build(verbose=2)` adds a
tqdm bar for splines, sliders and tensor trains. Dense models show no bar. The bar needs
`pip install "pychebyshev[viz]"`.

## When some points fail

If your function raises an error or returns NaN, `build()` stops and the prices so far are lost.
`from_values()` does not accept NaN either. In order of safety:

1. **Shrink the domain** so that the failing corner is outside it.
2. **Refill the gap from its neighbours,** if only one node per line is missing and the true price is smooth
   there. In the table below, a second missing node makes the error ten times larger. Do not refill if the
   pricer fails because the price itself blows up.
3. **Never fill with zero.** That damages the whole model, not only the corner.

This refills along one input. Choose the input that lost the fewest nodes per line.

```python
from numpy.polynomial.chebyshev import chebfit, chebval

def refill(values, nodes, domain, axis):
    """Replace NaN along one input with a fit through the good nodes of the same line."""
    values = np.moveaxis(values.copy(), axis, -1)
    low, high = domain[axis]
    u = (2 * nodes[axis] - low - high) / (high - low)
    for i in np.ndindex(values.shape[:-1]):
        good = np.isfinite(values[i])
        if not good.all():
            fit = chebfit(u[good], values[i][good], good.sum() - 1)
            values[i][~good] = chebval(u[~good], fit)
    return np.moveaxis(values, -1, axis)

broken = values.copy()
spot, vol, maturity = np.meshgrid(*grid["nodes_per_dim"], indexing="ij")
broken[(vol < 0.11) & (maturity < 0.5)] = np.nan
refilled = refill(broken, grid["nodes_per_dim"], domain, axis=1)
print(f"{np.isnan(broken).sum()} prices refilled, off by at most {np.abs(refilled - values).max():.4f}")
```

```text
39 prices refilled, off by at most 0.0010
```

Here is the largest error at 4,000 random points for the model above, when the pricer fails at low volatility
and a maturity below half a year:

| Volatility nodes lost per line | Outside the corner | Inside it |
|---|---:|---:|
| 1, refilled | 0.0003 | 0.0008 |
| 2, refilled | 0.003 | 0.01 |
| 3, refilled | 0.02 | 0.02 |
| 1, filled with zero | 6.7 | 23 |

With no failures the largest error is 0.0005.

Prices inside the corner are guesses. Check a few points just outside it with the real pricer.

## Resume a build that stopped

Wrap the function so that it writes every price to a file, and reads the file when it starts:

```python
import os

class Recorded:
    """Append every price to a CSV file and read it back on restart."""
    def __init__(self, function, path):
        self.function, self.path, self.seen = function, path, {}
        if os.path.exists(path):
            with open(path) as file:
                text = file.read()
            complete = text[:text.rfind("\n") + 1]  # drop a line that was cut off
            with open(path, "w") as file:
                file.write(complete)
            for line in complete.splitlines():
                *x, price = map(float, line.split(","))
                self.seen[tuple(x)] = price

    def __call__(self, x):
        key = tuple(map(float, x))
        if key not in self.seen:
            self.seen[key] = float(self.function(x))
            with open(self.path, "a") as file:
                print(*key, self.seen[key], sep=",", file=file)
        return self.seen[key]
```

After a crash, run the same script again. Here the pricer stops at call 1,000:

```python
from pathlib import Path

Path("prices_so_far.csv").unlink(missing_ok=True)  # only so that this example can run twice
calls = 0

def unreliable(x):
    global calls
    calls += 1
    if calls == 1000:
        raise ConnectionError("the pricing server went away")
    return call(x)

try:
    ChebyshevApproximation(Recorded(unreliable, "prices_so_far.csv"), domain, [13, 11, 11]).build()
except ConnectionError as error:
    print(error)

calls_before = calls
resumed = ChebyshevApproximation(
    Recorded(unreliable, "prices_so_far.csv"), domain, [13, 11, 11]
).build()
print(calls - calls_before, "calls in the second run")
print(np.array_equal(resumed.tensor_values, values))
```

```text
the pricing server went away
574 calls in the second run
True
```

Delete the file when the pricer or the market data changes. Use this with one process, not with `n_workers`.
