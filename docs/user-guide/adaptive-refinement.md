---
title: Which inputs matter
description: Use Sobol indices to see how much of a model's variance comes from each input.
---

# Which inputs matter

`sobol_indices()` splits the variance of a model between its inputs, without calling your function again.

**These indices assume that inputs fall near the edges of the domain more often than uniform ones do.** They do not use
your own distribution.

```python
from pychebyshev import ChebyshevApproximation

def f(x):
    return x[0] * x[1] + 0.5 * x[2]

model = ChebyshevApproximation(f, [[-1, 1]] * 3, [5, 5, 5]).build()
result = model.sobol_indices()

for i in range(3):
    alone, total = result["first_order"][i], result["total_order"][i]
    print(f"input {i}: alone {alone:.3f}, total {total:.3f}")
print(f"variance {result['variance']:.3f}")
```

```text
input 0: alone 0.000, total 0.667
input 1: alone 0.000, total 0.667
input 2: alone 0.333, total 0.333
variance 0.375
```

- `first_order` is the share of the variance that an input causes alone.
- `total_order` also counts everything it causes together with other inputs.

**Use `total_order` to decide whether an input matters.** Inputs 0 and 1 act only through their product, so alone they
explain nothing. Together they cause two thirds of the variance.

If an input has a small total, fix it at a typical value and build a smaller model without it. Then
[check that model](error-estimation.md) against the full function, with the fixed input moving.

## Limits

- Sliders do not have this method. The other three classes do.
- The result depends on the domain. A wider range for one input usually raises its share.
- On a spline, each piece counts in proportion to its length, and points fall near the edges of each piece. So adding a
  knot can change the indices of the same function.
- An index describes the model. If the model is wrong, so is the index.
