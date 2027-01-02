---
title: Check the accuracy
description: Compare a model with your function at new points, check its Greeks, and choose the number of nodes.
---

# Check the accuracy

Before you use a model, compare it with your function at points it has not seen.

The example is a Black-Scholes call. It has a formula, so it only stands in for a slow pricer here.

```python
import itertools
import math
import numpy as np
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

def call(x, strike=100, rate=0.03):
    spot, vol, maturity = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

domain = [[80, 120], [0.1, 0.4], [0.25, 2]]  # spot, volatility, maturity
model = ChebyshevApproximation(call, domain, [13, 11, 11]).build()

def largest_error(model, points):
    exact = np.array([call(p) for p in points])
    return np.max(np.abs(model.eval_batch(points) - exact))

low, high = np.array(domain).T
random_points = np.random.default_rng(0).uniform(low, high, (299, 3))
corners = np.array(list(itertools.product(*domain)))

print(f"random  {largest_error(model, random_points):.1e}")
print(f"corners {largest_error(model, corners):.1e}")
```

```text
random  1.0e-04
corners 8.2e-04
```

**Always include the corners.** Errors are often largest at the edges of the domain, and random points
rarely land there. The test costs 307 calls. The build cost 1,573.

**Why 299 points?** If you draw them independently from the distribution you will use in production, you can say
with 95% confidence that at least 99% of future points have an error no larger than the largest one you saw.
The reason is that 1 - 0.99²⁹⁹ = 0.95. This says nothing about the worst 1%, and it does not hold if you used
the same points to choose the model.

Look at the error in price units first. A relative error is misleading for an option that is worth almost nothing.

## Check the Greeks

A good price does not guarantee a good Greek. If you have no exact Greeks, build a second model with more
nodes and compare the two.

```python
finer = ChebyshevApproximation(call, domain, [17, 15, 15]).build()

def largest_gap(model, points, order):
    gap = model.eval_batch(points, order) - finer.eval_batch(points, order)
    return np.max(np.abs(gap))

greeks = {"Delta": [1, 0, 0], "Gamma": [2, 0, 0], "Vega": [0, 1, 0]}
for name, order in greeks.items():
    print(f"{name}  random {largest_gap(model, random_points, order):.1e}"
          f"  corners {largest_gap(model, corners, order):.1e}")
```

```text
Delta  random 7.3e-05  corners 6.6e-03
Gamma  random 1.9e-04  corners 1.7e-02
Vega  random 9.1e-03  corners 4.2e-02
```

Gamma is good inside the domain but not at the corners: a gap of 0.017 is almost as large as Gamma at the money, 0.019.
To fix the edges, build on a wider domain than you will query, and add nodes to cover the extra width.

```python
wide_domain = [[76, 124], [0.1, 0.4], [0.25, 2]]
wider = ChebyshevApproximation(call, wide_domain, [15, 11, 11]).build()
print(f"Gamma  corners {largest_gap(wider, corners, [2, 0, 0]):.1e}")
```

```text
Gamma  corners 2.9e-03
```

**The finer model costs 3,825 calls, and it is not exact either.** This 0.0029 is the gap between two fits. Against the
formula, the largest Gamma error at the corners is only 0.001 for the wider model, and 0.002 for the finer one. Once the
gap is as small as the finer model's own error, it tells you no more. If your pricer is slow, it is cheaper to bump it
at a few points, corners included, and compare those Greeks with the model.

## `error_estimate()`

`error_estimate()` guesses the error from the model alone. Use it to compare grids, not to sign off a model.

```python
print(f"{model.error_estimate():.1e}")
```

```text
2.6e-03
```

On a fixed grid it makes no calls. It looks at the last two Chebyshev coefficients along each input and adds
the inputs together. Small ones suggest that more nodes would change little, but the error can still be large.
[How it works](concepts.md#coefficients) explains why.

For a function as smooth as exp(x), the estimate and the true error fall together:

```python
for n in [5, 8, 10, 12]:
    exp_model = ChebyshevApproximation(
        lambda x: math.exp(x[0]), [[-1, 1]], [n]
    ).build()
    points = np.linspace(-1, 1, 1001)[:, None]
    error = np.max(np.abs(exp_model.eval_batch(points) - np.exp(points[:, 0])))
    estimate = exp_model.error_estimate()
    print(f"{n:2d} nodes: estimate {estimate:.1e}, true error {error:.1e}")
```

```text
 5 nodes: estimate 4.4e-02, true error 6.4e-04
 8 nodes: estimate 4.5e-05, true error 2.2e-07
10 nodes: estimate 2.0e-07, true error 6.0e-10
12 nodes: estimate 5.5e-10, true error 1.1e-12
```

For a spline it is the largest estimate of any piece. For a slider it is the sum over its groups. For a tensor
train it does not see rank error.

## What the estimate misses

The estimate sees only the values on the grid. It cannot know what your function does between them.

<figure markdown="span">
  ![The function wiggles between -1 and 1. The model is a flat line at zero, because the function is zero at all three nodes.](../images/aliasing-light.svg#only-light)
  ![The function wiggles between -1 and 1. The model is a flat line at zero, because the function is zero at all three nodes.](../images/aliasing-dark.svg#only-dark)
  <figcaption>Figure 1. A wrong model with a perfect error estimate. The function is zero at all three nodes, so the model is zero everywhere.</figcaption>
</figure>

| Function | True largest error | `error_estimate()` |
|---|---:|---:|
| exp(x), the easy case | 1.8e-15 | 2.2e-17 |
| 1 / (1 + 25x²) | 2.9e-4 | 2.3e-4 |
| Kink: abs(x - 0.3) | 1.4e-2 | 1.6e-3 |
| Jump at 0.3 | 0.98 | 2.4e-2 |
| Narrow spike: exp(-((x - 0.01) / 0.01)²) | 0.64 | 1.8e-2 |
| cos(41 arccos(x)), zero at every node | 1.0 | 2.6e-15 |
| exp(x) rounded to 0.01 | 1.1e-2 | 3.8e-4 |
| Slider on xy, with x and y in separate groups | 1.0 | 0 |
| Tensor train on exp(xy + yz), with `max_rank=2` | 0.51 | 2.5e-6 |

Every input runs from -1 to 1. The first seven rows have one input with 41 nodes and 20,001 test points. The
slider has 41 nodes per input and is tested at (1, 1). The tensor train has 11 nodes per input and 2,000
random test points. Only the tensor train gave a warning when it was built.

Test points near the trouble catch all of these. A few random points can miss a narrow spike too, so use what you know
about your function.

## Automatic node counts { #automatic-node-counts }

Pass `error_threshold` and leave out `n_nodes`, and the library chooses the counts.

```python
auto = ChebyshevApproximation(call, domain, error_threshold=1e-2).build()
print(auto.n_nodes, auto.n_evaluations)

auto.error_threshold = 1e-3  # build again with a tighter threshold
auto.build()
print(auto.n_nodes, auto.n_evaluations)
```

```text
[12, 12, 12] 13799
[24, 12, 12] 27623
```

The build starts at 3 nodes and doubles. It stops when the last coefficients are below the threshold and the fit
also matches your function at points between the nodes. These checks call your function too, and `n_evaluations`
counts them. A narrow feature can still fall between the checks.

After such a build, `error_estimate()` is not the number that a fixed grid gives. It is the sum of the very last
coefficients, or the largest difference at these points if that is larger.

**It costs far more calls than a good guess.** The hand-picked grid at the top of this page needs 1,573. Use automatic
counts when calls are cheap, or when you have no idea where to start.

With four or more inputs this can need millions of calls: 24 nodes in each of five inputs is 8 million. Start with a
loose threshold, or use a [tensor train](tensor-train.md).

You can set the counts in three ways:

| `n_nodes` | `error_threshold` | Result |
|---|---|---|
| `[13, 11, 11]` | not used | This grid |
| left out | needed | All counts are automatic |
| `[13, 11, None]` | needed | Only the `None` inputs are automatic |

```python
mixed = ChebyshevApproximation(
    call, domain, [13, 11, None], error_threshold=1e-2
).build()
print(mixed.n_nodes, mixed.n_evaluations)
```

```text
[13, 11, 12] 6437
```

No automatic input gets more than `max_n` nodes, 64 by default. If that is not enough, the build gives a
`RuntimeWarning` and keeps its last grid. The usual cause is a kink.

If you know where a narrow feature is, pass it as `build(check_points=[[...], ...])`. The grid then grows
until each point meets `error_threshold` too. If `max_n` nodes are not enough, you get a `RuntimeWarning`:

```python
import math
from pychebyshev import ChebyshevApproximation

def bump(x):
    return math.exp(-0.3 * x[0]) + 5 * math.exp(-5000 * (x[0] - 0.2) ** 2)

model = ChebyshevApproximation(bump, [[-1, 1]], error_threshold=1e-5, max_n=1024)
print(model.build().n_nodes, f"{abs(model.eval([0.2]) - bump([0.2])):.0e}")
model.build(check_points=[[0.2]])
print(model.n_nodes, abs(model.eval([0.2]) - bump([0.2])) < 1e-5)
```

```text
[6] 5e+00
[768] True
```

`ChebyshevSpline` takes `error_threshold` too, but not `check_points`. It helps only if the knot is on the kink. With a kink at 0.3 and a
knot at 0, one piece runs to 64 nodes and warns.

## Plots { #plots }

Plots need matplotlib: `pip install "pychebyshev[viz]"`. Fix every input except the one or two you plot.

```python
ax = model.plot_1d(fixed={1: 0.2, 2: 1.0})       # value against spot
ax.figure.savefig("value.png")

model.plot_2d_surface(fixed={2: 1.0})            # spot and volatility
model.plot_2d_contour(fixed={2: 1.0}, n_levels=20)
```

The plots show the model, not your function.

`plot_convergence()` shows how `error_estimate()` falls as nodes are added. It does not show the true error. It needs
the original function and builds a full grid for each count, so keep `max_n` small when you have several inputs. Only
`ChebyshevApproximation` has it.

```python
model.plot_convergence(max_n=16)
```

## If the error is too large

| What you see | Try |
|---|---|
| The error falls fast as you add nodes | More nodes in the input that needs them |
| The error only halves when you double the nodes | There is a kink: [split there](spline.md) |
| Only the edges are bad | A wider domain, with a few more nodes |
| A slider is wrong away from its pivot | Put inputs that interact in one group, or use a [tensor train](tensor-train.md) |
| A tensor train stops improving with more nodes | A larger `max_rank` |
| The error stops falling, or the Greeks are erratic | Your function is noisy. Tighten its solver, or use the same random numbers at every point |
