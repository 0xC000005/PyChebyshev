# Ergonomics

Small conveniences for labelling models, passing data to your function and reusing derivative
orders. None of them changes a numerical result.

## `additional_data=` constructor kwarg

Thread context into the user function during build without writing a closure:

```python
import math
from pychebyshev import ChebyshevApproximation

def normal_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))

def black_scholes(point, data):
    S, K, T = point
    r, sigma = data["rate"], data["sigma"]
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * normal_cdf(d1) - K * math.exp(-r * T) * normal_cdf(d2)

cheb = ChebyshevApproximation(
    black_scholes, 3, [[80, 120], [90, 110], [0.25, 1.0]], [11, 11, 11],
    additional_data={"rate": 0.05, "sigma": 0.2},
)
cheb.build()
```

The value is stored on `self.additional_data` (public attribute, mutable).
The function receives it as the second positional arg at every callsite during
`build()`. After build, mutating `additional_data` has no effect on the
already-baked tensor values.

### Persistence

| Path | Behavior |
|---|---|
| Pickle save/load | Preserved (free). |
| Binary `.pcb` save | Raises `NotImplementedError` if `additional_data is not None`. Pass `format='pickle'` for full persistence. |
| Binary `.pcb` load | `self.additional_data = None`. |

## `set_descriptor` / `get_descriptor`

Label your interpolants:

```python
cheb.set_descriptor("vega-rates-curve-A")
print(cheb.get_descriptor())  # "vega-rates-curve-A"
```

Default is `""`. Mutable any time. Pickle preserves; binary `.pcb` resets to
`""` on load.

## `get_derivative_id` registry

Stable session-local integer IDs for repeated partials:

```python
point = [100, 100, 0.5]
maturity_id = cheb.get_derivative_id([0, 0, 1])  # 0
gamma_id = cheb.get_derivative_id([2, 0, 0])   # 1
cheb.get_derivative_id([0, 0, 1])              # 0 again — same orders → same id

price = cheb.eval(point, derivative_order=[0, 0, 0])
maturity_slope = cheb.eval(point, derivative_id=maturity_id)
```

Available on `ChebyshevApproximation`, `ChebyshevSpline`, and `ChebyshevSlider`
(not on `ChebyshevTT`, whose `eval` has no `derivative_order` argument; use
`eval_multi`).

`eval(..., derivative_order=..., derivative_id=...)` requires exactly one of
the two; both → `ValueError`, neither → `ValueError`, unknown id → `KeyError`.

IDs are session-local. Pickle preserves the registry; binary `.pcb` does not.

## Introspection trio

```python
cheb.is_construction_finished()    # bool — True after build / from_values / load / algebra
cheb.get_constructor_type()        # "ChebyshevApproximation" (class name string)
cheb.get_used_ns()                 # [11, 11, 11]  (post-build resolved n_nodes)
```

Available on all four classes.

- `is_construction_finished()` is False after bare `__init__` only; True after
  any successful `build()`, `from_values()`, `load()`, algebra, `extrude()`,
  `slice()`, or `integrate()` along a dim.
- `get_constructor_type()` returns the class name.
- `get_used_ns()` returns the per-dim node count list. For
  `ChebyshevSpline`, the nested vs flat shape per dim is preserved. An automatic
  spline returns one list of counts per piece after `build()`, such as
  `[[12, 3], [48, 3]]` for two pieces.

## Factory-derived interpolants

`extrude()`, `slice()`, partial `integrate()` and algebra return a new object. Whether it keeps
`descriptor` and `additional_data` depends on the class:

- Dense and spline results start empty.
- Tensor train results keep both.
- A slider's partial integral keeps both. Its other results start empty.

The derivative-id registry always starts empty. A model loaded from `.pcb` has no metadata.

```python
extruded = cheb.extrude((3, (-1.0, 1.0), 5))
assert extruded.get_descriptor() == ""           # dense models start empty
extruded.set_descriptor("derivative-of-source")  # re-attach if useful
```

Pickle `load()` is the exception — it preserves the saved object's metadata
(descriptor, additional_data, registry) faithfully.

## MoCaX correspondence

| MoCaX C++ | PyChebyshev |
|---|---|
| `setAdditionalData(payload)` | `additional_data=` ctor kwarg |
| `getDescriptor()` / `setDescriptor(s)` | `get_descriptor()` / `set_descriptor(s)` |
| `getDerivativeId(orders)` | `get_derivative_id(orders)` |
| `eval(point, derivativeId)` | `eval(point, derivative_id=...)` |
| `getConstructorType()` | `get_constructor_type()` |
| `getUsedNs()` | `get_used_ns()` |
| `isConstructionFinished()` | `is_construction_finished()` |

## `clone()`

Return an independent deep copy of any interpolant:

```python
cheb2 = cheb.clone()
cheb2.set_descriptor("variant")
# cheb is untouched
```

Available on `ChebyshevApproximation`, `ChebyshevSpline`, `ChebyshevSlider`,
`ChebyshevTT`. Like `save()`/`load()`, the source `function` callable is not
duplicated — the clone has `function = None`.

## Instance getters

| Method | Available on | Returns |
|---|---|---|
| `get_max_derivative_order()` | all four | `int` |
| `get_error_threshold()` | Approximation, Spline | `float \| None` |
| `get_special_points()` | Approximation, Spline | `list[list[float]] \| None` |
| `get_evaluation_points()` | all four | `np.ndarray` shape `(N, num_dim)` |
| `get_num_evaluation_points()` | all four | `int` |

`get_evaluation_points()` returns the flat `(N, num_dim)` grid (MoCaX style,
matches `len(get_evaluation_points()) == get_num_evaluation_points()`).

## Static helpers

```python
cheb.additional_data = None  # a .pcb file cannot store it
cheb.save("model.pcb", format="binary")
ChebyshevApproximation.peek_format_version("model.pcb")  # → 1

from pychebyshev import ChebyshevTT
ChebyshevTT.is_dimensionality_allowed(5)  # → True
```

## Deferred construction (Approximation, Spline)

Construct a grid-only interpolant, then fill its tensor in place:

```python
cheb = ChebyshevApproximation(None, 2, [[-1,1],[-1,1]], [10,10],
                               defer_build=True)

# Compute values externally — e.g. on a distributed cluster
points = cheb.get_evaluation_points()  # (100, 2)
values = compute_function_on_cluster(points).reshape(10, 10)

cheb.set_original_function_values(values)
# now evaluable
result = cheb.eval([0.3, -0.4], [0, 0])
```

This is the in-place analog of the `from_values()` factory. Bit-identical
results in both paths.

## Optional typed helpers

```python
from pychebyshev import Domain, Ns, SpecialPoints, ChebyshevApproximation

cheb = ChebyshevApproximation(
    f, 2,
    Domain([(0.0, 1.0), (0.0, 1.0)]),  # equivalent to [[0,1],[0,1]]
    Ns([15, 15]),                       # equivalent to [15, 15]
)
```

Constructors of all four classes accept both raw lists and these frozen
dataclasses.
