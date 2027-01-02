---
title: Benchmarks
description: Build cost, accuracy and speed of a full-grid model and a tensor train, with the script that measures them.
---

# Benchmarks

Two models of a Black-Scholes call, measured with one short script.

- **Full grid:** `ChebyshevApproximation` with three inputs (spot, maturity and volatility) and 11 nodes each.
- **Tensor train:** the [`ChebyshevTT` quick start](user-guide/tensor-train.md#quick-start), with five inputs.

```text
Python 3.13.9, NumPy 2.6.0, SciPy 1.18.1
Tensor train: stopped by tolerance, ranks [1, 11, 13, 13, 8, 1]

               calls     error   value  + Greeks    batch
Full grid      1,331   1.6e-04      10        18      0.5
Tensor train  11,030   3.1e-04      66       266      3.7
```

| Column | Meaning |
|---|---|
| calls | Calls to the pricing function during the build |
| error | Largest price error at 1,000 random points |
| value | Microseconds for one price with `eval()` |
| + Greeks | Microseconds for price, Delta and Gamma with one `eval_multi()` |
| batch | Microseconds per price with `eval_batch()` on 1,000 points |

`stopped by tolerance` means that the tensor-train build met its tolerance of 1e-5, so it gave no warning.

The times come from one thread of an Intel Core i7-12700K. Each is the best of seven repeats. They will differ on your
machine, and a little from run to run.

The two rows are different problems, so they do not show which class is better. A tensor train is slower per value, but a
full grid with five inputs would need 161,051 calls.

To run it yourself, from the root of the repository:

```bash
OPENBLAS_NUM_THREADS=1 python scripts/benchmark.py
```

??? example "The script"

    ```python
    --8<-- "scripts/benchmark.py"
    ```
