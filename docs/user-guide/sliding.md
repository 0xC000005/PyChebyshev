---
title: "Many inputs: sliding"
description: Use ChebyshevSlider when a function has many inputs that fall into groups that barely affect each other.
---

# Many inputs: sliding

`ChebyshevSlider` splits the inputs into groups, fits a small model to each group and adds them up.

That takes few calls: 364 for the six inputs below, where the full grid needs 1.8 million. But it ignores every effect
between groups.

## Quick start

A book of three calls on three stocks. The inputs are three spots and three volatilities. Suppose your system returns
only the total value, and slowly.

```python
import math
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevSlider

def call(spot, strike, maturity, vol, rate):
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

def book(x):
    """Inputs: three spots, then the three volatilities."""
    return sum(call(x[i], strike, 1, x[i + 3], 0.03)
               for i, strike in enumerate([95, 100, 105]))

domain = [[80, 120]] * 3 + [[0.1, 0.4]] * 3
slider = ChebyshevSlider(
    book,
    domain,
    n_nodes=[11] * 6,
    partition=[[0, 3], [1, 4], [2, 5]],    # each spot with its own volatility
    pivot_point=[100, 100, 100, 0.25, 0.25, 0.25],
).build()

point = [105, 100, 90, 0.2, 0.25, 0.3]
print(f"model {slider.eval(point):.4f}, exact {book(point):.4f}")
print(f"{slider.total_build_evals} grid calls")
```

```text
model 33.6522, exact 33.6522
363 grid calls
```

The full grid would need 1,771,561 calls. The slider needs one small grid per group, 3 x 121 calls. One more call at the
pivot makes 364.

## How it works

While one group moves, all other inputs stay at the **pivot point**. The model starts from the value at the pivot and
adds the change that each group makes on its own:

$$f(x) \approx f(z) + \sum_i \bigl[ s_i(x_i) - f(z) \bigr]$$

Here $z$ is the pivot, $x_i$ holds the inputs of group $i$, and $s_i$ is the small model of that group. So you pay for
the sum of the group grids, not for their product.

<figure markdown="span">
  ![The slider knows the function along two lines through the pivot. At the point (0.75, 0.5) it adds 1, 0.75 and 0.5 to get 2.25. The exact value is 2.625. The missing 0.375 is the product of x and y.](../images/slider-gap-light.svg#only-light)
  ![The slider knows the function along two lines through the pivot. At the point (0.75, 0.5) it adds 1, 0.75 and 0.5 to get 2.25. The exact value is 2.625. The missing 0.375 is the product of x and y.](../images/slider-gap-dark.svg#only-dark)
  <figcaption>Figure 1. A slider on (1 + x)(1 + y) with the pivot in the middle. It knows what x does alone and what y does alone. It never sees what they do together.</figcaption>
</figure>

## When to use it

- The full grid is too large, usually above about five inputs.
- The effects between groups are weak, or zero as in this book.

If the inputs all affect each other, use a [tensor train](tensor-train.md). The [home page](../index.md#choose-a-model) compares all
four model classes.

## Choose the groups and the pivot

**Put inputs that affect each other in the same group.** The groups are the most important choice. Here is the same
book with each input on its own, tested at 1,000 random points:

```python
single = ChebyshevSlider(
    book, domain, n_nodes=[11] * 6,
    partition=[[0], [1], [2], [3], [4], [5]],
    pivot_point=[100, 100, 100, 0.25, 0.25, 0.25],
).build()

low, high = np.array(domain).T
points = np.random.default_rng(0).uniform(low, high, (1000, 6))
exact = np.array([book(p) for p in points])
for name, model in [("pairs ", slider), ("single", single)]:
    error = np.max(np.abs(model.eval_batch(points) - exact))
    print(f"{name} {model.total_build_evals:4} calls, error {error:.1e}, "
          f"error_estimate() {model.error_estimate():.1e}")
```

```text
pairs   363 calls, error 3.7e-05, error_estimate() 9.4e-04
single   66 calls, error 4.7e+00, error_estimate() 3.6e-05
```

**`error_estimate()` does not see the effects between groups.** Here it is even smaller for the model that is wrong by
4.7. Only [test points](error-estimation.md) show the problem.

**Put the pivot where you need the best accuracy,** such as today's market. The model is most accurate close to it.

## Derivatives

Derivatives work as in the other classes. This gives the first stock's Delta, its Vanna, and the cross Gamma between
the first two stocks:

```python
delta, vanna, cross_gamma = slider.eval_multi(point, [
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 1, 0, 0],
    [1, 1, 0, 0, 0, 0],
])
print(f"{delta:.4f}  {vanna:.4f}  {cross_gamma:.4f}")
```

```text
0.7735  -0.8286  0.0000
```

**A cross derivative between two groups is always exactly zero.** That is right for this book. In general it is not,
so put two inputs in one group if you need their cross derivative.

## What goes wrong

Errors grow when inputs in different groups move away from the pivot together. Take one call with five free inputs, one
input per group:

```python
one_call = ChebyshevSlider(
    lambda x: call(*x),
    domain=[[80, 120], [90, 110], [0.25, 1], [0.15, 0.35], [0.01, 0.08]],
    n_nodes=[11] * 5,
    partition=[[0], [1], [2], [3], [4]],
    pivot_point=[100, 100, 0.6, 0.25, 0.045],
).build()

for p in [[80, 110, 0.25, 0.15, 0.01], [90, 105, 0.4, 0.2, 0.02]]:
    print(f"model {one_call.eval(p):7.3f}, exact {call(*p):.3f}")
```

```text
model -10.185, exact 0.000
model  -2.209, exact 0.751
```

The model returns negative prices. All five inputs of a call affect each other, so no split suits it. Use a [tensor
train](tensor-train.md) instead.

The method is described in [1, chapter 7].

## References

1. Ruiz, I. & Zeron, M. (2022). *Machine Learning for Risk Calculations.* Wiley.
