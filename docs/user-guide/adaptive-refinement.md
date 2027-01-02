---
title: Which inputs matter
description: Use Sobol indices to see how much of a model's variance comes from each input.
---

# Which inputs matter

`sobol_indices()` shows how much of a model's variance each input explains, alone and together with others. It does not
call your function again.

**These indices do not use your own distribution.** They treat the inputs as independent, and each falls near the edges
of its range more often than a uniform one would. On $[-1, 1]$ it is $\cos U$, with $U$ uniform between 0 and $\pi$.
A spline does this [in each piece](#limits).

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

- `first_order` is the share of the variance that an input explains alone.
- `total_order` also counts everything it explains together with other inputs.

**Use `total_order` to decide whether an input matters.** Inputs 0 and 1 act only through their product, so alone they
explain nothing. Together they explain two thirds of the variance. Both totals count that same share, so the three totals
add up to more than 1.

<figure markdown="span">
  ![Bars for x, y and z. x and y each have a total of 0.67, all of it together with another input. z has 0.33, all on its own.](../images/sobol-light.svg#only-light)
  ![Bars for x, y and z. x and y each have a total of 0.67, all of it together with another input. z has 0.33, all on its own.](../images/sobol-dark.svg#only-dark)
  <figcaption>Figure 1. Shares of the variance of xy + 0.5z. Alone, x and y explain nothing. Together they explain two thirds, and both totals count it.</figcaption>
</figure>

If an input has a small total, fix it at a typical value and build a smaller model without it. Then
[check that model](error-estimation.md) against the full function, with the fixed input moving.

## Limits

- Sliders do not have this method. The other three classes do.
- The result depends on the domain. A wider range for one input usually raises its share.
- On a spline, each piece counts in proportion to its length, and points fall near the edges of each piece. So adding a
  knot can change the indices of the same function.
- An index describes the model. If the model is wrong, so is the index.
