# PyChebyshev

[![PyPI version](https://img.shields.io/pypi/v/pychebyshev)](https://pypi.org/project/pychebyshev/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](https://0xc000005.github.io/PyChebyshev/getting-started/#installation)
[![Tests](https://github.com/0xC000005/PyChebyshev/actions/workflows/test.yml/badge.svg)](https://github.com/0xC000005/PyChebyshev/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/0xC000005/PyChebyshev/graph/badge.svg)](https://codecov.io/gh/0xC000005/PyChebyshev)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Replace a slow pricing function with a fast copy, and get its Greeks too.**

PyChebyshev calls your function at a few hundred chosen points and fits a polynomial through them.
After that, values, derivatives, integrals and roots come from the polynomial, and your function is
not called again. It needs only NumPy and SciPy.

```bash
pip install pychebyshev
```

## What you gain

Take a one-year knock-out call that is checked against its barrier every day. It has no closed-form
price. The direct method below steps back through 252 days.

| | Direct | PyChebyshev |
|---|---:|---:|
| One price | 7 ms | 0.011 ms |
| Each price in a large batch | 7 ms | 0.0007 ms |
| Cost up front | none | 495 prices, about 3 s |
| Largest price error | | 0.00002 |
| Largest Delta error | | 0.0002 |
| Largest Gamma error | | 0.0005 |

```python
import math

import numpy as np
from scipy.special import ndtr

from pychebyshev import ChebyshevApproximation

STRIKE, BARRIER, DAYS = 100.0, 85.0, 252
NODES, WEIGHTS = np.polynomial.legendre.leggauss(300)


def knock_out_call(x):
    """One-year call that dies if the spot is at or below 85 at a daily check."""
    spot, vol, rate = x
    sd = vol * math.sqrt(1 / DAYS)
    drift = (rate - vol**2 / 2) / DAYS
    discount = math.exp(-rate / DAYS)
    low, high = math.log(BARRIER), math.log(spot) + 6 * vol
    y = low + (high - low) * (NODES + 1) / 2  # log spot
    w = WEIGHTS * (high - low) / 2

    def one_day(start):
        z = (y - start - drift) / sd
        return discount * w * np.exp(-z * z / 2) / (sd * math.sqrt(2 * math.pi))

    # Start from the Black-Scholes price one day before expiry and step back.
    d = (y - math.log(STRIKE) + drift) / sd
    value = np.exp(y) * ndtr(d + sd) - STRIKE * discount * ndtr(d)
    step = one_day(y[:, None])
    for _ in range(DAYS - 2):
        value = step @ value
    return float(one_day(math.log(spot)) @ value)


model = ChebyshevApproximation(
    knock_out_call,
    domain=[[90, 120], [0.15, 0.40], [0.00, 0.05]],  # spot, volatility, rate
    n_nodes=[11, 9, 5],
).build(verbose=False)  # calls knock_out_call 495 times

market = [100, 0.25, 0.03]
price, delta, gamma = model.eval_multi(market, [[0, 0, 0], [1, 0, 0], [2, 0, 0]])
print(f"{price:.4f}  {delta:.4f}  {gamma:.4f}")
```

```text
10.3053  0.6889  0.0077
```

The second argument of `eval_multi` says how many times to differentiate in each input.

The errors are the largest over 200 random points and a grid that includes the edges of the domain,
against the direct price and its finite differences. Delta and Gamma are worst at the edges, so build
on a slightly wider domain than you will query. The times are from one thread of an Intel Core i7-12700K.

## Is it right for your problem?

It pays off when **all three** are true:

- **The function is slow,** even when it is written well. If a formula gives the answer, use the formula.
- **You need more values than the build costs.** The example breaks even after about 500 prices.
- **The function is smooth,** or you know where its kinks are. Monte Carlo prices are noisy, so use the
  same random numbers at every grid point.

## Choose a model

| Your function | Use |
|---|---|
| Smooth, and the full grid is affordable (7 inputs with 11 nodes each is already 19 million values) | [`ChebyshevApproximation`](https://0xc000005.github.io/PyChebyshev/getting-started/) |
| Has a kink or jump at a known place, such as a strike | [`ChebyshevSpline`](https://0xc000005.github.io/PyChebyshev/user-guide/spline/) |
| Many inputs, in groups that barely affect each other | [`ChebyshevSlider`](https://0xc000005.github.io/PyChebyshev/user-guide/sliding/) |
| Many inputs that do affect each other | [`ChebyshevTT`](https://0xc000005.github.io/PyChebyshev/user-guide/tensor-train/) |

## Documentation

- [Get started](https://0xc000005.github.io/PyChebyshev/getting-started/): build, evaluate and save a model.
- [Check the accuracy](https://0xc000005.github.io/PyChebyshev/user-guide/error-estimation/) before you use the numbers.
- [Compute Greeks](https://0xc000005.github.io/PyChebyshev/user-guide/greeks/), [add trades into one model](https://0xc000005.github.io/PyChebyshev/user-guide/algebra/) or
  [load prices computed in another system](https://0xc000005.github.io/PyChebyshev/user-guide/from-values/).
- [API reference](https://0xc000005.github.io/PyChebyshev/api/reference/), [benchmarks](https://0xc000005.github.io/PyChebyshev/benchmarks/) and
  [changelog](https://github.com/0xC000005/PyChebyshev/blob/main/CHANGELOG.md).

Report problems on the [issue tracker](https://github.com/0xC000005/PyChebyshev/issues). To change the
code, read [CONTRIBUTING.md](https://github.com/0xC000005/PyChebyshev/blob/main/CONTRIBUTING.md).

The [MoCaX videos](https://www.youtube.com/@MoCaX) explain the method well and helped in writing this library.

MIT license.
