---
title: Speed up a slow build
description: Price many points per call, use several processes, show progress, and resume after a crash.
---

# Speed up a slow build

Price many points per call, use several processes, show progress, and resume after a crash.

If another system computes the prices, [load them from a file](from-values.md) instead.

## Many points per call { #vectorized }

By default a build calls your function once per point. A NumPy function spends most of that time on
starting calls. With `vectorized=True` it gets an array with one point per row and returns one
value per row:

```python
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevTT

calls = 0

def black_scholes(x):  # x has shape (m, 5)
    global calls
    calls += 1
    spot, strike, maturity, vol, rate = x.T  # one column per input
    sd = vol * np.sqrt(maturity)
    d = (np.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * np.exp(-rate * maturity) * ndtr(d - sd)  # shape (m,)

domain = [[80, 120], [90, 110], [0.25, 1], [0.15, 0.35], [0.01, 0.08]]
model = ChebyshevTT(
    black_scholes, domain, [11] * 5, max_rank=15, tolerance=1e-5, vectorized=True
).build()
print(model.total_build_evals, "points in", calls, "calls")
print(round(model.eval([100, 100, 1, 0.2, 0.05]), 3))
```

```text
10847 points in 20 calls
10.451
```

- All four classes take it, and so do `ChebyshevSpline.auto_knots()` and `ChebyshevTT.with_auto_order()`.
- It does not help when the time goes into the pricing itself.
- A dense grid arrives in one call. Split it inside your function if memory is short.
- `n_workers` sends single points, so the two cannot be combined. To use several processes, split the
  array inside your function. This also works for sliders and tensor trains, which have no `n_workers`.
- Without `vectorized=True`, your function gets a list of Python floats.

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

## Resume a build that stopped { #resume }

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
            # Drop a last line that was cut off.
            complete = text[:text.rfind("\n") + 1]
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
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

def call(x, strike=100, rate=0.03):
    spot, vol, maturity = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

domain = [[80, 120], [0.1, 0.4], [0.25, 2]]  # spot, volatility, maturity
path = "prices_so_far.csv"
calls = 0

def unreliable(x):
    global calls
    calls += 1
    if calls == 1000:
        raise ConnectionError("the pricing server went away")
    return call(x)

try:
    ChebyshevApproximation(
        Recorded(unreliable, path), domain, [13, 11, 11]
    ).build()
except ConnectionError as error:
    print(error)

calls_before = calls
resumed = ChebyshevApproximation(
    Recorded(unreliable, path), domain, [13, 11, 11]
).build()
print(calls - calls_before, "calls in the second run")
direct = ChebyshevApproximation(call, domain, [13, 11, 11]).build()
print(np.array_equal(resumed.tensor_values, direct.tensor_values))
Path(path).unlink()  # this example is done with its prices
```

```text
the pricing server went away
574 calls in the second run
True
```

Delete the file when the pricer or the market data changes. Use this with one process, not with `n_workers`.
