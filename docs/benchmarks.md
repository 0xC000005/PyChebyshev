---
title: Benchmarks
description: Build cost, accuracy and speed of a full-grid model and a tensor train, with the script that measures them.
---

# Benchmarks

Two models of a Black-Scholes call, measured with one short script.

- **Full grid:** `ChebyshevApproximation` with three inputs (spot, maturity and volatility) and 11 nodes each.
- **Tensor train:** the [`ChebyshevTT` quick start](user-guide/tensor-train.md#quick-start), with five inputs.

The two models price different problems, so the table does not show which class is better.

| | Calls to build | Largest error | One price, µs | Price, Delta and Gamma, µs | Each price in a batch, µs |
|---|---:|---:|---:|---:|---:|
| Full grid, 3 inputs | 1,331 | 1.6e-4 | 10 | 18 | 0.5 |
| Tensor train, 5 inputs | 11,030 | 3.1e-4 | 66 | 266 | 3.7 |

The error is the largest price error at 1,000 random points. The batch has 1,000 points. The tensor train met its
tolerance of 1e-5, with ranks `[1, 11, 13, 13, 8, 1]`.

The times come from one thread of an Intel Core i7-12700K, with Python 3.13.9, NumPy 2.6.0 and SciPy 1.18.1. Each is the best of seven repeats. They will differ on your
machine, and a little from run to run.

A tensor train is slower per value, but a full grid with five inputs would need 161,051 calls.

To run it yourself, from the root of the repository:

```bash
OPENBLAS_NUM_THREADS=1 python scripts/benchmark.py
```

??? example "The script"

    ```python
    --8<-- "scripts/benchmark.py"
    ```
