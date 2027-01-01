# Tensor Train Algebra

Built `ChebyshevTT` models support an exact inner product and in-place
orthogonalization. For `+`, `-`, `*` and `/`, see [Tensor Train](tensor-train.md).

## Inner product

```python
tt_a.inner_product(tt_b)    # -> float
```

It is the sum of the products of matching Chebyshev coefficients. Use it to compare two models. It
is not the integral of $f \cdot g$: it ignores the size of the domain and the integral of each
polynomial. For $f = g = x - 1$ on $[0, 2] \times [0, 3]$ it returns 1, while the integral is 2.

Both TTs must share the same `domain`
and `n_nodes`; mismatches raise `ValueError`. Complexity:
O(d · n · r_a² · r_b²) ops, O(r_a · r_b) extra memory.

## Orthogonalization

```python
tt.orth_left(position=k)     # cores [0..k-1] become left-orthogonal
tt.orth_right(position=k)    # cores [k+1..d-1] become right-orthogonal
```

In-place mutation: the represented tensor is unchanged (QR absorbs R/L
into the neighbor core), only core canonical form shifts. This is the
convention in TT-Toolbox, t3f, and MoCaX — it differs from the
PyChebyshev algebra ops (`+`, `-`, `*`, `/`) which return new objects.

Use orthogonalization when you need numerically stable downstream
operations (e.g., before repeated `inner_product` calls, or when
composing with other TT operations manually).

## Caveats

- `+` and `-` drop singular values below 1e-12 of the largest. A term about
  10¹² times smaller than the other can be lost, along with its derivatives.
  Evaluate the two models separately when that matters.
- `error_estimate()` is a heuristic based on the trailing
  Chebyshev coefficients of the tensor in each dimension (the TT-format analog of
  the standard Chebyshev truncation-error proxy, Trefethen 2013 Ch. 8).
  It is deterministic and cheap but conservative on highly-aliased
  functions; for tight tolerances, cross-check against a held-out
  evaluation set.
