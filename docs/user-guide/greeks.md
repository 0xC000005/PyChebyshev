---
title: Compute Greeks
description: Get Delta, Gamma, Vega, Theta and cross Greeks from a model, in the units that you need.
---

# Compute Greeks

A model gives you its derivatives as well as its values, without bumping the inputs.

Say how many times to differentiate in each input. With spot, volatility and maturity as inputs, `[1, 0, 0]` is Delta
and `[1, 1, 0]` is Vanna. The Black-Scholes call below stands in for a slow pricer.

```python
import math
from scipy.special import ndtr
from pychebyshev import ChebyshevApproximation

def call(x, strike=100, rate=0.03):
    spot, vol, maturity = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)

domain = [[80, 120], [0.1, 0.4], [0.25, 2]]  # spot, volatility, maturity
model = ChebyshevApproximation(call, domain, [13, 11, 11]).build()

point = [100, 0.2, 1]
price, delta, gamma, vega, dv_dt, vanna = model.eval_multi(point, [
    [0, 0, 0],
    [1, 0, 0],
    [2, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 0],
])
print(f"{price:.6f} {delta:.6f} {gamma:.6f} {vega:.5f} {dv_dt:.6f} {vanna:.6f}")
```

```text
9.413378 0.598706 0.019335 38.66674 5.380418 -0.096634
```

| | Order | Model | Exact |
|---|---|---:|---:|
| Price | `[0, 0, 0]` | 9.413378 | 9.413403 |
| Delta | `[1, 0, 0]` | 0.598706 | 0.598706 |
| Gamma | `[2, 0, 0]` | 0.019335 | 0.019333 |
| Vega | `[0, 1, 0]` | 38.66674 | 38.66681 |
| dV/dT | `[0, 0, 1]` | 5.380418 | 5.380398 |
| Vanna | `[1, 1, 0]` | -0.096634 | -0.096667 |

For one Greek at many points, use `model.eval_batch(points, [1, 0, 0])`.

## Units { #units }

A first derivative is the change in price per 1.00 of its input. Convert it to the units that you report:

```python
print(f"Vega per volatility point {vega / 100:.4f}")
print(f"Theta per day {-dv_dt / 365:.4f}")
```

```text
Vega per volatility point 0.3867
Theta per day -0.0147
```

| Greek | The model gives | To report it |
|---|---|---|
| Delta | price change per unit of spot | use as it is |
| Gamma | Delta change per unit of spot | use as it is |
| Vega | per 1.00 of volatility | divide by 100 for one point |
| Theta | dV/dT, when the input is time to maturity in years | change the sign, then divide by 365 for one day |
| Rho | per 1.00 of rate | divide by 10,000 for one basis point |

Rho needs the rate as an input. This model does not have it.

## Accuracy

These are exact derivatives of the fitted polynomial, not of your function. Errors grow with each derivative and are
worst at the edges. [Check them separately](error-estimation.md).

## Options and limits

- **Higher orders.** Orders go up to 2 in each input. Set `model.max_derivative_order = 3` to allow more.
- **Splines.** A derivative across a knot [is not defined on the knot](spline.md).
- **Sliders.** A cross Greek between two groups is always zero. See [sliding](sliding.md).
- **Tensor trains.** They use the same calls. See [their derivatives](tensor-train.md#derivatives).
- **A number instead of a list.** `get_derivative_id()` returns a number that stands for an order. Pass it to `eval()` or
  `eval_batch()` as `derivative_id`. Pickled models keep these numbers. `.pcb` files and new models such as `2 * model` do not.

```python
gamma_id = model.get_derivative_id([2, 0, 0])
print(f"{model.eval(point, derivative_id=gamma_id):.6f}")
```

```text
0.019335
```
