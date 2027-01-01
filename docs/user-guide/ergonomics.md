# Ergonomics

Small conveniences for passing data to your function, labelling models and reusing derivative
orders. None of them changes a numerical result.

## Passing data to your function

The model calls your function with the point only. Bind everything else first, with
`functools.partial` or a closure:

```python
import math
from functools import partial

from pychebyshev import ChebyshevApproximation

def normal_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))

def black_scholes(point, rate, sigma):
    S, K, T = point
    d1 = (math.log(S / K) + (rate + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * normal_cdf(d1) - K * math.exp(-rate * T) * normal_cdf(d2)

cheb = ChebyshevApproximation(
    partial(black_scholes, rate=0.05, sigma=0.2),
    [[80, 120], [90, 110], [0.25, 1.0]], [11, 11, 11],
).build()
```

A lambda works too: `lambda point: black_scholes(point, 0.05, 0.2)`. Use `partial` with
[`n_workers`](build-diagnostics.md#parallel-build-approximation-spline), because lambdas cannot be
sent to other processes.

The function and its data are not saved with the model.

## `descriptor`

Label your interpolants:

```python
cheb.descriptor = "vega-rates-curve-A"
print(cheb)  # the summary shows the descriptor
```

The default is `""`. Pickle keeps it. A model loaded from a binary `.pcb` file starts with `""`.

## Derivative IDs

`get_derivative_id()` returns a number for a derivative order, to use in place of the order:

```python
point = [100, 100, 0.5]
maturity_id = cheb.get_derivative_id([0, 0, 1])  # 0
gamma_id = cheb.get_derivative_id([2, 0, 0])   # 1
cheb.get_derivative_id([0, 0, 1])              # 0 again: same order, same id

price = cheb.eval(point)
maturity_slope = cheb.eval(point, derivative_id=maturity_id)
```

Available on all four classes, in `eval()` and `eval_batch()`. Passing both `derivative_order` and
`derivative_id` raises `ValueError`. An unknown id raises `KeyError`.

IDs belong to one model. Pickle and in-place arithmetic such as `model *= 2` keep them. Binary `.pcb`
files and new models such as `2 * model` do not.

## Introspection

```python
cheb.built                   # True: the model is ready to evaluate
cheb.n_nodes                 # [11, 11, 11], also after automatic sizing
cheb.get_constructor_type()  # "ChebyshevApproximation", the class name
```

`built` and `get_constructor_type()` are available on all four classes. `built` is False
before the first `build()`. Loaded models and results of `from_values()`, algebra, `extrude()`,
`slice()` and `integrate()` are already built.

`ChebyshevSpline` also has `get_used_ns()`, because its pieces can have different node counts.
It returns fixed counts per dimension, flat or nested as you gave them. An automatic spline
returns one list of counts per piece after `build()`, such as `[[12, 3], [48, 3]]` for two pieces.

## Derived models

`extrude()`, `slice()`, partial `integrate()` and algebra return a new object. Whether it keeps
`descriptor` depends on the class:

- Dense and spline results start empty.
- Tensor train results keep it.
- A slider's partial integral keeps it. Its other results start empty.

Derivative IDs always start empty.

```python
extruded = cheb.extrude((3, (-1.0, 1.0), 5))
assert extruded.descriptor == ""              # dense models start empty
extruded.descriptor = "derivative-of-source"  # label it again if useful
```

## `clone()`

Return an independent deep copy of any interpolant:

```python
cheb2 = cheb.clone()
cheb2.descriptor = "variant"
# cheb is untouched
```

Available on `ChebyshevApproximation`, `ChebyshevSpline`, `ChebyshevSlider`,
`ChebyshevTT`. Like `save()`/`load()`, the source `function` callable is not
duplicated — the clone has `function = None`.

## Settings and grid

| Member | Available on | Returns |
|---|---|---|
| `max_derivative_order` | all four | `int` |
| `error_threshold` | Approximation, Spline | `float \| None` |
| `get_special_points()` | Approximation, Spline | `list[list[float]] \| None` |
| `get_evaluation_points()` | all four | `np.ndarray` shape `(N, num_dim)` |
| `get_num_evaluation_points()` | all four | `int` |

`get_evaluation_points()` returns the flat `(N, num_dim)` grid, one row per point. Before `build()`
it works on tensor trains, dense models with fixed node counts and models made with `defer_build=True`.

## Static helpers

```python
cheb.save("model.pcb", format="binary")
ChebyshevApproximation.peek_format_version("model.pcb")  # → 1

from pychebyshev import ChebyshevTT
ChebyshevTT.is_dimensionality_allowed(5)  # → True
```

## Deferred construction (Approximation, Spline)

Construct a grid-only interpolant, then fill its tensor in place:

```python
cheb = ChebyshevApproximation(None, [[-1, 1], [-1, 1]], [10, 10], defer_build=True)

# Compute values externally — e.g. on a distributed cluster
points = cheb.get_evaluation_points()  # (100, 2)
values = compute_function_on_cluster(points).reshape(10, 10)

cheb.set_original_function_values(values)
# now evaluable
result = cheb.eval([0.3, -0.4])
```

This is the in-place form of `from_values()`.

## Optional typed helpers

```python
from pychebyshev import Domain, Ns, SpecialPoints, ChebyshevApproximation

cheb = ChebyshevApproximation(
    f,
    Domain([(0.0, 1.0), (0.0, 1.0)]),  # equivalent to [[0,1],[0,1]]
    Ns([15, 15]),                       # equivalent to [15, 15]
)
```

Constructors of all four classes accept both raw lists and these frozen
dataclasses.
