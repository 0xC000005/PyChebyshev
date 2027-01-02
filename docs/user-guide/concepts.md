---
title: How it works
description: The theory behind PyChebyshev, from the choice of nodes to the tensor train, in short sections.
hide:
  - navigation
---

# How it works

You do not need this page to use the library. It explains why the method is fast, when it fails, and what the numbers
mean.

## Why these nodes

The library calls your function at a set of points, the nodes, and puts one polynomial through them. Evenly spaced
points are a poor choice: with many of them the polynomial swings wildly near the ends of the interval, even for a
smooth function. This is Runge's phenomenon [1, chapter 13].

Chebyshev nodes crowd towards both ends, which stops this.

<figure markdown="span">
  ![A half circle with six points at equal angles. The points straight below them on the line from -1 to 1 are the nodes. They are 0.26 apart near the end and 0.52 apart in the middle.](../images/chebyshev-nodes-light.svg#only-light)
  ![A half circle with six points at equal angles. The points straight below them on the line from -1 to 1 are the nodes. They are 0.26 apart near the end and 0.52 apart in the middle.](../images/chebyshev-nodes-dark.svg#only-dark)
  <figcaption>Figure 1. Six nodes are six equal steps around a half circle, seen from above. That is why they crowd towards the ends.</figcaption>
</figure>

**Definition 1: Chebyshev nodes**

Counted from $i = 0$ in ascending order, the $n$ nodes on $[-1, 1]$ are

$$t_i = -\cos\left(\frac{(2i+1)\pi}{2n}\right)$$

Three nodes give -0.866, 0 and 0.866. On a domain $[a, b]$ the library uses $x_i = \frac{a+b}{2} + \frac{b-a}{2} t_i$,
and stores the values in the same order. No node lies on the edge of the domain. Just outside the last node the
polynomial has nothing to hold on to, which is one reason why errors are often largest at the edges.

## Convergence { #convergence }

If the function is smooth on the interval and at the complex numbers around it, it is called analytic. Then each extra
node divides the error by about ρ on average, until only rounding or noise is left. The further the function stays
smooth outside the interval, the larger ρ is. Each piece of a spline has its own ρ. A kink inside the interval breaks
the rule. Compare three functions:

```python
import numpy as np
from pychebyshev import ChebyshevApproximation

functions = {
    "exp(x)": lambda x: np.exp(x[0]),
    "1 / (1 + 25x²)": lambda x: 1 / (1 + 25 * x[0] ** 2),
    "abs(x)": lambda x: abs(x[0]),
}
points = np.linspace(-1, 1, 20001)[:, None]

print("largest error    10 nodes  20 nodes  40 nodes")
for name, f in functions.items():
    exact = np.array([f(p) for p in points])
    errors = [
        np.max(np.abs(ChebyshevApproximation(f, [[-1, 1]], [n]).build().eval_batch(points) - exact))
        for n in [10, 20, 40]
    ]
    print(f"{name:15}", *(f"{e:9.1e}" for e in errors))
```

```text
largest error    10 nodes  20 nodes  40 nodes
exp(x)            6.0e-10   1.3e-15   1.3e-15
1 / (1 + 25x²)    2.7e-01   3.8e-02   7.1e-04
abs(x)            1.0e-01   5.0e-02   2.5e-02
```

- **exp(x)** is smooth at every complex number, so the error drops faster than any fixed factor. At 20 nodes only
  rounding is left.
- **1 / (1 + 25x²)** is smooth on the interval, but it is infinite at the complex numbers ±0.2i, close by. That gives
  ρ = 1.22: each extra node divides the error by about 1.22, so ten extra nodes divide it by about 7.
- **abs(x)** has a kink. Twice the nodes only halves the error. [Split at the kink](spline.md) and the fast rate comes
  back, if both sides are smooth.

<figure markdown="span">
  ![Largest error against the number of nodes. exp(x) reaches rounding error at about 15 nodes, 1 / (1 + 25x²) falls in a steady line to about 1e-5 at 60 nodes, and |x| stays above 0.01.](../images/convergence-light.svg#only-light)
  ![Largest error against the number of nodes. exp(x) reaches rounding error at about 15 nodes, 1 / (1 + 25x²) falls in a steady line to about 1e-5 at 60 nodes, and |x| stays above 0.01.](../images/convergence-dark.svg#only-dark)
  <figcaption>Figure 2. The smoother the function, the faster the error falls. The kink in |x| makes extra nodes almost useless.</figcaption>
</figure>

A jump is worse: the error next to it never goes away. For the theory of analytic functions, see [1, chapter 8].

## Coefficients { #coefficients }

**Definition 2: Chebyshev coefficients**

These are the numbers $c_k$ that give the same polynomial as a sum of Chebyshev polynomials $T_k$. Here $t$ is $x$
scaled to $[-1, 1]$:

$$p(x) = \sum_{k=0}^{n-1} c_k T_k(t)$$

$T_k(t) = \cos(k \arccos t)$ wiggles faster as $k$ grows, and always stays between -1 and 1. So $c_k$ says how much
detail of that size the function has. A discrete cosine transform turns the values at the nodes into these coefficients.

If the last coefficients are tiny, the detail has usually run out and more nodes would change little. `error_estimate()`
is built on this. It takes the larger of the last two along each input, because one of the two is zero for an even or
odd function, and adds up the inputs.

**A tiny estimate does not prove a small error.** The coefficients come from the values at the nodes, and nothing else.
$T_n$ itself is zero at all $n$ nodes, so its model and its estimate are zero while the error is 1. A narrow spike
between two nodes can leave no trace either. With a kink, each coefficient is small but there are endlessly many of them
left out, so the error is much larger than the last one. Use [test points](error-estimation.md), some of them near the
trouble.

## Evaluation

The library does not use the coefficients to evaluate a grid model. It uses the barycentric formula [2], which works
directly with the function values $f_i$ at the nodes:

$$p(x) = \frac{\sum_i \frac{w_i}{x - x_i} f_i}{\sum_i \frac{w_i}{x - x_i}}$$

The weights $w_i$ depend only on the nodes, so they are computed once. If x falls on a node, the stored value is
returned.

The library computes the weights from the stored nodes. It scales the node differences by the width of the interval
and adds logarithms instead of multiplying, so the products cannot overflow or underflow. Any common factor in the
weights cancels in the formula.

## Derivatives { #derivatives }

The derivative of a polynomial is again a polynomial. Its values at the nodes come from the original values by one
matrix multiplication. The matrix depends only on the nodes, so it is also computed once. A second derivative applies it
twice. The result is then evaluated with the barycentric formula, like the value. There is no step size to choose.

The derivative is exact for the polynomial, not for your function. A small error that wiggles quickly has a large
slope, so each derivative loses accuracy. For 1 / (1 + 25x²) with 40 nodes, the largest error is 0.0007 in the value,
0.04 in the first derivative and 23 in the second, where the function's own second derivative reaches 50. Both
derivative errors are largest at the ends of the interval. With 80 nodes the three errors are 2e-7, 6e-5 and 0.13.

<figure markdown="span">
  ![Three error curves. The largest error is 0.0007 in the value, 0.04 in the first derivative and 23 in the second derivative. In both derivatives it sits at the ends of the interval.](../images/derivative-error-light.svg#only-light)
  ![Three error curves. The largest error is 0.0007 in the value, 0.04 in the first derivative and 23 in the second derivative. In both derivatives it sits at the ends of the interval.](../images/derivative-error-dark.svg#only-dark)
  <figcaption>Figure 3. The error of one model of 1 / (1 + 25x²) with 40 nodes. Each curve has its own scale. Every derivative makes the error larger, most of all at the ends.</figcaption>
</figure>

## Several inputs

With several inputs, the nodes form a grid and the model stores one value per grid point. To evaluate, the library
applies the barycentric formula along the last input, which removes that input from the grid, then along the next one,
until one number is left.

The first step reads the whole grid, so time and memory grow with the grid. Seven inputs with 11 nodes each already
mean 19 million values. Two classes avoid the full grid: a [slider](sliding.md) adds up small grids, and a [tensor
train](#tensor-train) stores a compressed one.

## Integrals and roots

**Integrals.** The integral of a polynomial is a weighted sum of its values at the nodes. The library uses Fejér's
weights, computed with a fast cosine transform [3]. The result is exact for the polynomial, up to rounding.

**Roots.** The roots of a polynomial are the eigenvalues of a small matrix built from its Chebyshev coefficients, called
the colleague matrix [1, chapter 18]. The library keeps the real ones inside the domain. With several inputs you fix all
but one first.

**Smallest and largest values.** These lie at an end of the domain or where the derivative is zero, so the library
finds the roots of the derivative and compares.

A spline does this on each piece and combines the results. See [Integrals, roots and extremes](calculus.md).

## Inside the tensor train { #tensor-train }

**Cores and ranks.** A [`ChebyshevTT`](tensor-train.md) replaces the grid by a chain of small blocks, one per input,
called cores [4]. Each core holds one matrix per node. To read a grid value, pick one matrix from each core and multiply
them. The [quick start](tensor-train.md#quick-start) stores 4,785 numbers instead of 161,051.

**Definition 3: rank**

The rank at a cut between two inputs is the size that the matrices on either side share. The rank a function needs is
the fewest terms in a sum that gives the grid values, where each term is a function of the inputs before the cut times a
function of those after it.

So $xy$ needs rank 1 and $x + y$ needs rank 2. The more complicated the link across a cut, the higher the rank. This is
why the [order of the inputs](tensor-train.md#input-order) matters.

**How the build samples.** The method is called TT-Cross [5]. It goes through the inputs from first to last, then back:

1. At each cut, it calls your function on a small table: some choices of the inputs on one side against some choices
   on the other.
2. It finds the rank of that table with a singular value decomposition, and limits it to `max_rank`.
3. It keeps the rows that form a square matrix with a large determinant [6], and swaps rows while that makes the
   determinant larger [7]. Every other row is rebuilt as a weighted sum of these. The large determinant keeps the
   weights small, so they amplify errors less.
4. The kept rows become the choices for the next cut.

Every value is remembered, so no grid point is called twice. Each pass back and forth usually improves the choices.

**Checks and stop reasons.** After each direction the build compares the model with your function at 32 random grid
points. A fit that meets `tolerance` must also pass at 32 others, and on all the values sampled so far. If it does not,
the points that show the error join the first set and the build goes on. Grids of up to 64 points are checked
completely. The best fit so far is always kept.
`cross_diagnostics.stop_reason` is one of:

| Reason | Meaning |
|---|---|
| `tolerance` | The fit passed all checks |
| `stagnation` | The error is below 0.001, and three checks in a row brought no improvement of 10% |
| `verification_failed` | The fit passed the first check but not the others, and no passes were left |
| `sweep_limit` | It used all its passes, 10 by default (`max_sweeps`) |

All reasons but the first give a `RuntimeWarning`. All checks use grid points, so they cannot tell you whether there
are enough nodes.

**From values to coefficients.** At the end, a cosine transform turns the values in each core into Chebyshev
coefficients. To evaluate, each core is combined with the Chebyshev polynomials at your point, and the resulting
matrices are multiplied. For a derivative, the library uses the derivatives of the Chebyshev polynomials instead.

**Changing the order.** `with_auto_order()` moves one input at a time through every position and keeps the best, a
method known as sifting [8]. It works on the finished cores, so it does not call your function.

## References

1. Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice.* SIAM.
2. Berrut, J.-P. & Trefethen, L. N. (2004). "Barycentric Lagrange Interpolation." *SIAM Review* 46(3), 501-517.
3. Waldvogel, J. (2006). "Fast construction of the Fejér and Clenshaw-Curtis quadrature rules." *BIT Numerical
   Mathematics* 46(1), 195-202.
4. Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific Computing* 33(5), 2295-2317.
5. Oseledets, I. V. & Tyrtyshnikov, E. E. (2010). "TT-cross approximation for multidimensional arrays." *Linear Algebra
   and its Applications* 432(1), 70-88.
6. Goreinov, S. A., Tyrtyshnikov, E. E. & Zamarashkin, N. L. (1997). "A theory of pseudoskeleton approximations."
   *Linear Algebra and its Applications* 261, 1-21.
7. Goreinov, S. A., Oseledets, I. V., Savostyanov, D. V., Tyrtyshnikov, E. E. & Zamarashkin, N. L. (2010). "[How to Find
   a Good Submatrix](https://doi.org/10.1142/9789812836021_0015)." In *Matrix Methods: Theory, Algorithms and
   Applications*, World Scientific, 247-256.
8. Rudell, R. (1993). "Dynamic variable ordering for ordered binary decision diagrams." *ICCAD*, 42-47.
