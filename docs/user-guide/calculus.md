---
title: Integrals, roots and extremes
description: Find break-even levels, worst cases and averages from a fitted model, without calling the pricer again.
---

# Integrals, roots and extremes

Find break-even levels, worst cases and averages from the fitted model. None of this calls your function again.

The example is the profit of a call bought for 9.41. A call has a formula, so it only stands in for a slow pricer.

```python
import math
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

def call(x, strike=100, rate=0.03):
    spot, vol, maturity = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

def profit(x):
    return call(x) - 9.41

domain = [[80, 120], [0.1, 0.4], [0.25, 2]]  # spot, volatility, maturity
model = ChebyshevApproximation(profit, domain, [13, 11, 11]).build()

break_even = model.roots(dim=0, fixed={1: 0.2, 2: 1})
print(*[f"{spot:.3f}" for spot in break_even])
```

```text
99.994
```

All four classes support these methods.

## Integrate

Without arguments, `integrate()` integrates over the whole domain and returns a number. Divide by the size of
the domain to get the average:

```python
size = (120 - 80) * (0.4 - 0.1) * (2 - 0.25)
print(f"{model.integrate() / size:.4f}")
```

```text
3.5450
```

The average gives every point of the domain the same weight. An expected exposure is different: it needs the
probability of each scenario, and the exposure max(V, 0) has a kink where V is zero.

## Integrate over part of the domain

`bounds` limits the range. Here is the average profit between the break-even spot and 120, at a volatility of
0.2 and one year:

```python
curve = model.slice([(1, 0.2), (2, 1)])  # only spot is left
start = float(break_even[0])
area = curve.integrate(bounds=(start, 120))
print(f"{area / (120 - start):.4f}")
```

```text
7.1039
```

This is the average over the profitable spots only. Divide by 120 - 80 instead for the average of max(profit, 0) over
the whole range. Fitting max(profit, 0) itself is less accurate, because it has a kink at the root. With several
roots, integrate each part where the profit is positive and add the results.

With more than one input, give `bounds` as a list with one pair per input. `None` in the list means the full range.

## Integrate out some inputs

`dims` names the inputs to integrate out. The result is a model of the inputs that are left. This one is the
profit at each spot, averaged over volatility from 0.15 to 0.25 and maturity from 0.5 to 1.5:

```python
total = model.integrate(dims=[1, 2], bounds=[(0.15, 0.25), (0.5, 1.5)])
average = total / (0.1 * 1.0)
print(f"Profit {average.eval([100], [0]):.4f}")
print(f"Delta  {average.eval([100], [1]):.4f}")
```

```text
Profit -0.0861
Delta  0.5988
```

<figure markdown="span">
  ![Left: the model against y for x = 0.5 and x = 1.5, with the area under the second line shaded. Right: that area as a curve in x, with the points 2.5 and 6.5 marked.](../images/integrate-out-light.svg#only-light)
  ![Left: the model against y for x = 0.5 and x = 1.5, with the area under the second line shaded. Right: that area as a curve in x, with the points 2.5 and 6.5 marked.](../images/integrate-out-dark.svg#only-dark)
  <figcaption>Figure 1. Integrating y out of x² + y. Each line on the left becomes one point on the right.</figcaption>
</figure>

Bounds go with `dims` in the order you give them.

A partial integral is a normal model of the same type. You can evaluate it, differentiate it, integrate it
again or save it. It has no function, so you cannot rebuild it.

## Roots

`roots()` works along one input, `dim`. Fix every other input with `fixed`. A model with one input needs neither.

It returns a sorted array of the roots inside the domain, so check its length before you use it. Roots that only touch
zero, and jumps, [need care](#what-goes-wrong). With a volatility of 0.4 and two years left, the
call is worth more than 9.41 at every spot in the domain, and the array is empty:

```python
print(len(model.roots(dim=0, fixed={1: 0.4, 2: 2})))
```

```text
0
```

A position can also break even more than once. This one is a call and a put with the same strike, bought for 16:

```python
def straddle_profit(x):
    spot, vol, maturity = x
    put = call(x) - spot + 100 * math.exp(-0.03 * maturity)
    return call(x) + put - 16

straddle = ChebyshevApproximation(straddle_profit, domain, [13, 11, 11]).build()
print(*[f"{spot:.2f}" for spot in straddle.roots(dim=0, fixed={1: 0.2, 2: 1})])
```

```text
89.73 100.62
```

## Smallest and largest value

`minimize()` and `maximize()` take the same arguments and return the value and where it is. They look at the
edges of the domain too.

```python
worst, spot = straddle.minimize(dim=0, fixed={1: 0.2, 2: 1})
print(f"worst {worst:.3f} at spot {spot:.2f}")
```

```text
worst -0.617 at spot 95.12
```

They search along one input only. To estimate the worst case over several inputs, evaluate the model on many points
with `eval_batch()`. The true minimum can be lower than the lowest of them.

## What goes wrong

- **A root that only touches zero can be missed,** or come back as two close values. Which one you get depends
  on the node count. Use `minimize()` or `maximize()` to look for one:

    ```python
    touching = ChebyshevApproximation(
        lambda x: (x[0] - 0.3) ** 2, [[-1, 1]], [9]
    ).build()
    value, where = touching.minimize()
    print(f"minimum {abs(value):.4f} at {where:.4f}")
    ```

    ```text
    minimum 0.0000 at 0.3000
    ```

- **A spline can report a root at a jump.** If the function jumps to the opposite sign at a knot, `roots()`
  returns the knot, although the function is never zero there.
- **Bounds and fixed values must lie inside the domain.** Otherwise you get a `ValueError`. You also
  get one if `dims` lists every input: leave `dims` out instead.
- **The results are only as good as the model.** An error in the price moves the root, most of all where
  the price is flat. [Check the accuracy](error-estimation.md) first.

See [How it works](concepts.md) for the method behind each result.
