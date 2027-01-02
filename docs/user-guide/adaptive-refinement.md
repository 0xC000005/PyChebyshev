---
title: Which inputs matter
description: Use Sobol indices to see how much of a model's variance comes from each input.
---

# Which inputs matter

`sobol_indices()` shows how much of a model's variance each input explains, alone and together with others. It does not
call your function again.

```python
from scipy import stats
from pychebyshev import ChebyshevApproximation

def f(x):
    return x[0] * x[1] + 0.5 * x[2]

def show(result):
    for i in range(3):
        alone, total = result["first_order"][i], result["total_order"][i]
        print(f"input {i}: alone {abs(alone):.3f}, total {total:.3f}")
    print(f"variance {result['variance']:.3f}")

model = ChebyshevApproximation(f, [[-1, 1]] * 3, [5, 5, 5]).build()
show(model.sobol_indices())
```

```text
input 0: alone 0.000, total 0.571
input 1: alone 0.000, total 0.571
input 2: alone 0.429, total 0.429
variance 0.194
```

- `first_order` is the share of the variance that an input explains alone.
- `total_order` also counts everything it explains together with other inputs.

**Use `total_order` to decide whether an input matters.** Inputs 0 and 1 act only through their product, so alone they
explain nothing. Together they explain 57% of the variance. Both totals count that same share, so the three totals
add up to more than 1.

<figure markdown="span">
  ![Bars for x, y and z. x and y each have a total of 0.57, all of it together with another input. z has 0.43, all on its own.](../images/sobol-light.svg#only-light)
  ![Bars for x, y and z. x and y each have a total of 0.57, all of it together with another input. z has 0.43, all on its own.](../images/sobol-dark.svg#only-dark)
  <figcaption>Figure 1. Shares of the variance of xy + 0.5z. Alone, x and y explain nothing. Together they explain 57%, and both totals count it.</figcaption>
</figure>

If an input has a small total, fix it at a typical value and build a smaller model without it. Then
[check that model](error-estimation.md) against the full function, with the fixed input moving.

## Your own input distributions { #distributions }

By default every input is uniform on its domain, so a wider domain usually gives an input a larger share. If you know how
your inputs vary, pass one `scipy.stats` distribution per input. `None` keeps an input uniform:

```python
show(model.sobol_indices([stats.norm(0, 0.2), None, None]))
```

```text
input 0: alone 0.000, total 0.138
input 1: alone 0.000, total 0.138
input 2: alone 0.862, total 0.862
variance 0.097
```

Input 0 now stays close to zero, and so does its product with input 1. Input 2 explains most of the variance.

- Use continuous distributions.
- Each distribution is cut off at the domain, because the model knows nothing outside it. Build the model on a domain
  that covers the values you expect.
- For a sample of past values, pass `stats.rv_histogram(np.histogram(values, 50), density=False)`.

## Limits

- The inputs are independent. Correlated inputs are not supported.
- Sliders do not have this method. The other three classes do.
- An index describes the model. If the model is wrong, so is the index.
