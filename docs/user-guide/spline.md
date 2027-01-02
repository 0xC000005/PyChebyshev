---
title: Split at a kink
description: Use ChebyshevSpline when your function has a kink or a jump at a known place, such as a strike or a barrier.
---

# Split at a kink

One polynomial cannot turn a corner. If your function has a kink or a jump, `ChebyshevSpline` splits the domain there
and fits a separate polynomial on each side.

## Quick start { #quick-start }

```python
import math
from pychebyshev import ChebyshevSpline

def payoff(x):
    """Discounted call payoff with strike 100."""
    spot, years = x
    return max(spot - 100, 0) * math.exp(-0.05 * years)

spline = ChebyshevSpline(
    payoff,
    domain=[[80, 120], [0.25, 1.0]],
    n_nodes=[7, 7],       # in each piece
    knots=[[100], []],    # split spot at 100, leave years whole
).build()

print(f"value {spline.eval([110, 0.5]):.4f}")
print(f"Delta {spline.eval([110, 0.5], [1, 0]):.4f}")
```

```text
value 9.7531
Delta 0.9753
```

A split point is called a knot. `knots` has one list per input, and an empty list means no split.

| Fit | Calls | Largest error |
|---|---:|---:|
| One polynomial, 15 nodes in spot | 105 | 0.39 |
| One polynomial, 95 nodes in spot | 665 | 0.06 |
| Two pieces, 7 nodes each | 98 | 1e-14 |

These are the largest errors at 5,000 random points, with 7 nodes in years. Seven nodes are enough because each side is
a straight line in spot. A curved function needs more.

## Where to put knots

| Function | Knot |
|---|---|
| Option payoff | The strike |
| Payoff with a barrier | The barrier, and the strike if the payoff is not zero there |
| Tiered fee or capped coupon | Each threshold |
| abs(x) | 0 |

**A smooth price needs no knot.** A payoff has a kink, but the price some time before expiry does not. For a
Black-Scholes call with at least three months left, 16 nodes in spot gave a largest error of 0.00010. Two pieces with 8
nodes each gave 0.00017.

**A knot is a fixed value of one input.** It cannot follow a kink that moves, such as `max(spot - strike, 0)` when both are
inputs. Model the payoff divided by the strike instead, with spot / strike as the input and a knot at 1. An exercise
boundary moves with time, so a fixed knot cannot follow it.

**Each knot adds cost.** Every piece has its own full grid. This call spread has two kinks, so it has three pieces:

```python
def call_spread(x):
    spot, years = x
    return (max(spot - 90, 0) - max(spot - 110, 0)) * math.exp(-0.05 * years)

spread = ChebyshevSpline(
    call_spread, [[80, 120], [0.25, 1.0]], n_nodes=[7, 7], knots=[[90, 110], []]
).build()
print(spread.num_pieces, spread.total_build_evals)
```

```text
3 147
```

A knot in years as well would make 3 x 2 = 6 pieces.

### Different counts on each side

If one side needs more nodes, give one list of counts per input, with one count per piece:

```python
uneven = ChebyshevSpline(
    payoff, [[80, 120], [0.25, 1.0]], n_nodes=[[3, 9], [7]], knots=[[100], []]
).build()
print(uneven.total_build_evals)
```

```text
84
```

### `special_points`

`ChebyshevApproximation(..., special_points=...)` returns a `ChebyshevSpline`. With `special_points`, give nested node
counts, or leave them out and set `error_threshold`. `ChebyshevSpline(..., knots=...)` also accepts one count per input,
which you need to save as `.pcb`.

```python
from pychebyshev import ChebyshevApproximation

def barrier_call(x):
    """Call payoff with strike 100 that pays only above 110."""
    return max(x[0] - 100, 0) if x[0] > 110 else 0.0

barrier = ChebyshevApproximation(
    barrier_call, [[90, 150]], n_nodes=[[7, 7]], special_points=[[110]]
).build()
print(type(barrier).__name__)
print(f"{barrier.eval([109.99]):.2f} {barrier.eval([110]):.2f} {barrier.eval([110.01]):.2f}")
```

```text
ChebyshevSpline
0.00 10.00 10.01
```

Both pieces are exact, except at the barrier itself. A point on a knot uses the piece on its right, so the model returns
10 at 110, where the function returns 0.

## Values and derivatives on a knot

The slope has two different values at a kink, so a derivative across the knot raises `ValueError`. Ask just to one side:

```python
try:
    spline.eval([100, 0.5], [1, 0])
except ValueError as error:
    print(error)

print(f"below {spline.eval([99.999, 0.5], [1, 0]):.4f}")
print(f"above {spline.eval([100.001, 0.5], [1, 0]):.4f}")
```

```text
Derivative w.r.t. dimension 0 is not defined at knot x[0]=100. The left and right derivatives may differ at this point.
below 0.0000
above 0.9753
```

Values on a knot work, and so do derivatives in the other inputs. Both come from the piece on the right.

## Automatic node counts

Leave out `n_nodes` and set `error_threshold`. Each piece then chooses its own counts. See
[automatic node counts](error-estimation.md#automatic-node-counts) for the cost.

```python
bent = ChebyshevSpline(
    lambda x: math.exp(abs(x[0])), [[-1, 1]], knots=[[0]], error_threshold=1e-8
).build()
print(bent.get_used_ns())
```

```text
[[12], [12]]
```

This works only if each piece is smooth right up to the knot. `abs(x) ** 1.5` is not: its second derivative is infinite
at 0, so with the same threshold both pieces stop at 64 nodes with a warning.

## Find the kinks { #find-kinks }

If you do not know where the kinks are, `auto_knots()` looks for them and returns a built spline.

```python
found = ChebyshevSpline.auto_knots(
    lambda x: abs(x[0] - 0.3) + math.sin(x[0]), [[-1, 1]]
)
print([round(knot, 6) for knot in found.knots[0]])
```

```text
[0.3]
```

| Option | Default | Meaning |
|---|---:|---|
| `n_nodes_per_piece` | 10 | Nodes per input in each piece |
| `max_knots_per_dim` | 5 | Most knots in one input |
| `n_scan_points` | 200 | Points on each line that it scans |
| `threshold_factor` | 5.0 | How far a bend must stand out from the average bend |

**Mind the cost of the final build.** One kink in five inputs means 2 x 10⁵ = 200,000 calls, so pass a smaller
`n_nodes_per_piece`. The scan calls your function too. It uses one line for a single input and five lines per input
otherwise. For the payoff at the top of this page it took 2,900 calls, and the build took 200.

Print `found.knots` and [test the result](error-estimation.md). The scan can go wrong in these ways:

- **Kinks that move** with another input get no knot.
- **Kinks on one line only** are ignored. With two or more inputs, a kink must show at the same place on at least two lines.
- **Weak kinks** can hide behind the normal curvature of the function. Raise `n_scan_points` to catch them. For
  `sin(3x) + 0.1 abs(x - 0.3)`, 200 points miss the kink and 2,000 find it.
- **Noise** looks like kinks. Raise `threshold_factor` if you get knots that make no sense.

## What goes wrong

- **The knot is beside the kink.** Then one piece still has a kink, and more nodes help only slowly.
- **Too many pieces.** Three knots in each of four inputs make 4⁴ = 256 full grids.
- **Too many inputs.** Each piece needs a full grid, so the limit on inputs is the same as for one polynomial. See
  [Choose a model](../index.md).
