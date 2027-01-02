---
title: Solve for an unknown function
description: Find a function from an equation it must satisfy, such as a value function or a price that depends on its own future.
---

# Solve for an unknown function

Most pages start from a function that you can call. Sometimes the function is the answer: a value
function, a price that depends on its own future price, a policy.

A Chebyshev model is linear in its values on the grid. So its value at any point is a weighted sum
of those grid values. `basis(points)` returns the weights, one row per point:

- `model.basis(points) @ values` gives the values at the points.
- `model.basis(points, [1, 0]) @ values` gives the derivatives with respect to the first input.

You do not need the values to get the matrix. That turns an equation for a function into an ordinary
linear system for a few numbers. The steps are always the same:

1. Make a model with `defer_build=True`. It has a grid and no function.
2. Get the grid with `get_evaluation_points()`.
3. Write the equation at the grid points, with `basis()` wherever the unknown function appears.
4. Solve, and give the result to `set_original_function_values()`. You now have an ordinary model.
   With several inputs, pass `values.reshape(model.n_nodes)`.

## A price from one linear solve

A stock pays a dividend that grows at a random rate $x$. The next rate is
$x' = \mu + \rho\,(x - \mu) + \sigma\varepsilon$, where $\varepsilon$ is a standard normal shock. The ratio of price to dividend, $v$, solves

$$v(x) = \mathbb{E}\left[\beta e^{\theta x'}\,(1 + v(x'))\right]$$

The unknown $v$ is on both sides. On the grid it reads $v = P\,(1 + v)$, so one linear solve gives it:

```python
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from pychebyshev import ChebyshevApproximation

beta, theta, mean, rho, sigma = 0.95, -1.5, 0.0179, -0.139, 0.0348
shocks, weights = hermegauss(9)
weights = weights / weights.sum()

model = ChebyshevApproximation(None, [[mean - 0.3, mean + 0.3]], [12], defer_build=True)
x = model.get_evaluation_points()[:, 0]
P = np.zeros((12, 12))
for shock, weight in zip(shocks, weights):
    growth = mean + rho * (x - mean) + sigma * shock
    P += weight * beta * np.exp(theta * growth)[:, None] * model.basis(growth)

v = np.linalg.solve(np.eye(12) - P, P.sum(axis=1))
model.set_original_function_values(v)
print(model.eval([mean]))

# Burnside (1998) gives the answer as a series.
i = np.arange(1, 2000)
a = theta * mean * i + (theta * sigma / (1 - rho)) ** 2 / 2 * (
    i - 2 * rho * (1 - rho**i) / (1 - rho) + rho**2 * (1 - rho ** (2 * i)) / (1 - rho**2)
)
b = theta * rho * (1 - rho**i) / (1 - rho)
test = np.linspace(-0.3, 0.3, 101)
exact = (beta**i * np.exp(a + np.outer(test, b))).sum(axis=1)
print(f"largest relative error: {np.abs(model.eval_batch(mean + test) / exact - 1).max():.0e}")
```

```text
12.481236581822854
largest relative error: 1e-15
```

`P.sum(axis=1)` is $P$ times a vector of ones, which stands for the 1 in the equation. Burnside [1] gives the exact answer.

## A growth model by policy iteration

Capital $k$ and productivity $z$ give output $e^z k^\alpha$. What is not saved is spent, with log
utility. The best policy is known here: save $\alpha\beta$ of output. We start from saving 30%.

Each pass does two things. It solves for the value of the current policy, which is one linear solve.
Then it moves the policy one Newton step towards the best choice. That step needs the first and second
derivatives of the value with respect to capital, and `basis()` gives both:

```python
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from pychebyshev import ChebyshevApproximation

alpha, beta, rho, sigma = 0.36, 0.95, 0.9, 0.02
shocks, weights = hermegauss(5)
weights = weights / weights.sum()

model = ChebyshevApproximation(None, [[0.05, 0.6], [-0.6, 0.6]], [20, 5], defer_build=True)
k, z = model.get_evaluation_points().T
output = np.exp(z) * k**alpha
saved = 0.3 * output

def expected(order):  # beta times the mean over next period's shocks
    return beta * sum(
        weight * model.basis(np.column_stack([saved, rho * z + sigma * shock]), order)
        for shock, weight in zip(shocks, weights)
    )

for _ in range(4):
    spent = output - saved
    value = np.linalg.solve(np.eye(len(k)) - expected([0, 0]), np.log(spent))
    slope, curvature = expected([1, 0]) @ value, expected([2, 0]) @ value
    saved = saved + (slope - 1 / spent) / (1 / spent**2 - curvature)
    print(f"{np.abs(saved / (alpha * beta * output) - 1).max():.0e}")

model.set_original_function_values(value.reshape(model.n_nodes))
```

```text
9e-03
6e-05
2e-05
2e-05
```

Each line is the largest relative error of the policy. It stops falling when the error of the grid is
all that is left. More nodes for capital lower it.

## Averages under a distribution

`integrate()` weighs every point of the domain equally. For a mean under a density, choose quadrature
points for that density and use `basis()` once. The weights then work for any model on the same grid:

```python
import numpy as np
from scipy.stats import norm
from pychebyshev import ChebyshevApproximation

model = ChebyshevApproximation(lambda p: np.exp(p[0]), [[-2, 2]], [20]).build()
x, w = np.polynomial.legendre.leggauss(60)
x, w = 2 * x, 2 * w  # from [-1, 1] to [-2, 2]
node_weights = (w * norm.pdf(x, scale=0.25)) @ model.basis(x)
print(node_weights @ model.tensor_values, np.exp(0.25**2 / 2))
```

```text
1.0317434074990917 1.0317434074991028
```

Use enough quadrature points to follow the density. What lies outside the domain is left out.
Without the density, `w @ model.basis(x)` gives the weights that `integrate()` uses.

## Good to know

- All points must be inside the domain. Choose it so that next period's state stays inside, or clip
  the state and accept an error near the edge.
- The matrix stores one number per point and grid node. 10,000 points on a 30 x 30 grid take 72 MB. For
  values alone, `eval_batch()` does not store it.
- The order of the columns is that of `get_evaluation_points()`: the last input changes fastest.
- If the points do not change between passes, compute the matrix once, outside the loop.
- A kink in the unknown function, such as a borrowing limit or an exercise boundary, makes the fit
  converge slowly. `basis()` is only on `ChebyshevApproximation`, so knots do not help here.
- To fit scattered samples, use `from_samples()`. It limits the total degree, so it needs fewer samples.

## References

1. Burnside, C. (1998). "Solving asset pricing models with Gaussian shocks." *Journal of Economic Dynamics and Control* 22(3), 329–340. [doi:10.1016/S0165-1889(97)00075-4](https://doi.org/10.1016/S0165-1889(97)00075-4)
