---
title: Prices from another system
description: Build a model from prices computed in another system, and deal with points that failed.
---

# Prices from another system

Build a model from prices that another system computed, for example from a CSV file.

## Quick start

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

Read the prices back and make the model. They must be in the [same order](#order-of-the-values) as the points:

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
neither method. If it warns that it stopped at `max_rank`, pass a larger `max_rank`.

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

<figure markdown="span">
  ![A grid of two rows and three columns. The numbers 0, 1, 2 run along the first row and 3, 4, 5 along the second.](../images/grid-order-light.svg#only-light)
  ![A grid of two rows and three columns. The numbers 0, 1, 2 run along the first row and 3, 4, 5 along the second.](../images/grid-order-dark.svg#only-dark)
  <figcaption>Figure 1. The order of the values for two nodes in x and three in y. Go along y first, then move to the next x.</figcaption>
</figure>

A transposed array is accepted without an error, so check a few prices against your pricer. Avoid the exact middle
of the domain: there a transposed array can give the right price too.

For [several outputs](../getting-started.md#several-outputs), put them on an extra last axis of the values.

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

## Fit existing results at scattered points { #scattered }

If you already have a file of results and cannot choose the points, use `from_samples()`. It fits a polynomial by least
squares and returns an ordinary `ChebyshevApproximation`. The file here stands for 500 stored option prices, rounded to
the cent:

```python
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

rng = np.random.default_rng(0)
spot, vol = rng.uniform(80, 120, 500), rng.uniform(0.1, 0.4, 500)
d = (np.log(spot / 100) + 0.03 + vol**2 / 2) / vol
price = spot * ndtr(d) - 100 * np.exp(-0.03) * ndtr(d - vol)
np.savetxt("results.csv", np.column_stack([spot, vol, price]), fmt=["%.4f", "%.4f", "%.2f"])

data = np.loadtxt("results.csv")
points, values = data[:, :2], data[:, 2]
domain = [[80, 120], [0.1, 0.4]]

# Keep the last 100 rows to measure the error.
model = ChebyshevApproximation.from_samples(points[:400], values[:400], domain, degree=6)
errors = model.eval_batch(points[400:]) - values[400:]
print(f"{np.sqrt(np.mean(errors**2)):.4f}")
print(f"{model.eval([100, 0.2], [1, 0]):.4f}")  # the exact delta is 0.5987
```

```text
0.0076
0.5995
```

- **Number of samples.** With `d` inputs, degree `p` has `math.comb(p + d, d)` terms: 28 here. Use at least three times as
  many samples. With fewer samples than terms you get an error. It is practical up to about 10 inputs, because the model stores
  `(p + 1)**d` values.
- **Check with rows you left out.** The error on the rows used for the fit is too low.
- **Correlated inputs.** The model is only good near the samples. If the inputs move together, parts of the domain are empty and the model
  can be very wrong there. The left-out rows do not show this, because they lie near the other samples. `integrate()`,
  `sobol_indices()`, `minimize()` and `maximize()` use the whole domain, so do not trust them in this case. `from_samples()` warns
  when the fit is badly determined, but weaker correlation also makes the model worse without a warning.
- **If you can choose the points, use `nodes()` and `from_values()`.** They need far fewer points for the same accuracy.

## When some points fail

`from_values()` does not accept NaN. `build()` stops if your function returns NaN or raises an error, and the prices so
far are lost unless you [record them](slow-builds.md#resume). In order of safety:

1. **Shrink the domain** so that the failing corner is outside it.
2. **Refill the gap from its neighbours,** if only one node per line is missing and the true price is smooth
   there. In the table below, a second missing node makes the error ten times larger. Do not refill if the
   pricer fails because the price itself blows up.
3. **Never fill with zero.** That damages the whole model, not only the corner.

This refills along one input. Choose the input that lost the fewest nodes per line. A line with one
good node left gets a constant, and a line with none raises an error.

```python
from numpy.polynomial.chebyshev import chebfit, chebval

def refill(values, nodes, domain, axis):
    """Replace NaN with a fit through the good nodes of the same line."""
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
error = np.abs(refilled - values).max()
print(f"{np.isnan(broken).sum()} prices refilled, off by at most {error:.4f}")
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
