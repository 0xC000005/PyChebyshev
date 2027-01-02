---
title: Fast copies of slow pricing functions
description: PyChebyshev replaces a slow, smooth Python function of several inputs with a polynomial, and gives you its values and Greeks in microseconds.
hide:
  - navigation
---

# PyChebyshev

**Replace a slow pricing function with a fast copy, and get its Greeks too.**

PyChebyshev calls your function at a few hundred chosen points and fits a polynomial through them.
After that, values, derivatives, integrals and roots come from the polynomial, and your function is
not called again. It needs only NumPy and SciPy.

```bash
pip install pychebyshev
```

[Get started](getting-started.md){ .md-button .md-button--primary }
[API](api/reference.md){ .md-button }

## What you gain

Take a one-year knock-out call that is checked against its barrier every day. It has no closed-form
price. The direct method steps back through 252 days.

| | Direct | PyChebyshev |
|---|---:|---:|
| One price | 7 ms | 0.011 ms |
| Each price in a large batch | 7 ms | 0.0007 ms |
| Cost up front | none | 495 prices, about 3 s |
| Largest price error | | 0.00002 |
| Largest Delta error | | 0.0002 |
| Largest Gamma error | | 0.0005 |

`knock_out_call` is your pricer: it takes a list of numbers and returns one number. This script prints one price, its
Delta and its Gamma:

```python
from pychebyshev import ChebyshevApproximation

--8<-- "examples/quick_start.py:model"
```

```text
10.3053  0.6889  0.0077
```

??? example "The whole script, with the pricer"

    ```python
    --8<-- "examples/quick_start.py"
    ```

The second argument of `eval_multi` says how many times to differentiate in each input.

The errors are the largest over 200 random points and a grid that includes the edges of the domain,
against the direct price and its finite differences. Delta and Gamma are worst at the edges, so build
on a slightly wider domain than you will query. The times are from one thread of an Intel Core i7-12700K.
For timings you can rerun, on two other models, see [Benchmarks](benchmarks.md).

## Is it right for your problem?

It pays off when **all three** are true:

- **The function is slow,** even when it is written well. If a formula gives the answer, use the formula.
- **You need more values than the build costs.** The example breaks even after about 500 prices.
- **The function is smooth,** or you know where its kinks are. Monte Carlo prices are noisy, so use the
  same random numbers at every grid point.

## Choose a model { #choose-a-model }

| Your function | Use |
|---|---|
| Smooth, and the full grid is affordable (7 inputs with 11 nodes each is already 19 million values) | [`ChebyshevApproximation`](getting-started.md) |
| Has a kink or jump at a known place, such as a strike | [`ChebyshevSpline`](user-guide/spline.md) |
| Many inputs, in groups that barely affect each other | [`ChebyshevSlider`](user-guide/sliding.md) |
| Many inputs that do affect each other | [`ChebyshevTT`](user-guide/tensor-train.md) |

There is no solver here for early exercise. The [C# version](https://0xc000005.github.io/ChebyshevSharp/) has one.

## Where to go next

- [Get started](getting-started.md): build, evaluate and save a model.
- [Check the accuracy](user-guide/error-estimation.md) before you use the numbers.
- [Compute Greeks](user-guide/greeks.md), [add trades into one model](user-guide/algebra.md) or
  [load prices computed in another system](user-guide/from-values.md).
- Worked studies of an [American put](https://0xc000005.github.io/ChebyshevSharp/docs/american-option-dynamic-chebyshev.html)
  and a [callable bond](https://0xc000005.github.io/ChebyshevSharp/docs/callable-bond-surrogate.html) are on the site of the C# version.

These pages describe the latest code on GitHub. The [release notes](release-notes.md) list what the latest
release does not have yet.

## Plans for the library { #what-is-next }

Version 1.0 will mean a stable API: no breaking changes without a new major version. Until then, each
release lists its breaking changes in the [release notes](release-notes.md). There are no plans for GPU
support, automatic differentiation or built-in log transforms of the inputs.
