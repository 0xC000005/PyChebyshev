# Benchmarks

## Dense 5D Black-Scholes comparison

Both methods used 11 nodes along each of five dimensions (161,051 samples).
The accuracy test sampled 200 points uniformly with NumPy seed 42. Spot ranged from 80 to 120, strike from 90 to 110, maturity from 0.25 to 1 year, volatility from 0.15 to 0.35 and the rate from 0.01 to 0.08. Dividend yield was fixed at 0.02.

### Maximum relative error

For each output, the table gives the maximum absolute difference divided by the absolute reference value at the same point, expressed as a percentage. The reference was `blackscholes` 0.2.2. Theta uses the negative maturity derivative. These are sample maxima, not bounds over the domain.

| Output | PyChebyshev 0.21.1 | MoCaX Standard 4.3.1 |
|---|---:|---:|
| Price | 0.0467% | 0.0315% |
| Delta | 0.8139% | 0.0463% |
| Gamma | 0.2905% | 0.3920% |
| Vega | 0.1034% | 0.0101% |
| Theta | 0.0527% | 0.0101% |
| Rho | 0.0139% | 0.0469% |

### Timing

One run on an Intel Core i7-12700K with Python 3.13, NumPy 2.3.4 and SciPy 1.16.2. Query times are means across 1,000 points (seed 99). PyChebyshev shares work across derivatives with `vectorized_eval_multi`. The MoCaX wrapper makes six calls per point for the combined query.

| Method | Build | Price | Price and five Greeks |
|---|---:|---:|---:|
| PyChebyshev | 0.381 s | 0.0766 ms | 0.4642 ms |
| MoCaX Standard | 1.065 s | 0.4898 ms | 2.9443 ms |

Run from the repository root with the locked dependencies. The comparison requires a local MoCaX installation. Without it the script reports only PyChebyshev.

```bash
OPENBLAS_NUM_THREADS=1 N_SAMPLES=200 uv run --locked python compare_methods_time_accuracy.py
```

### Earlier evaluation method comparison

The following timings are from a separate run.

Within PyChebyshev, multiple evaluation paths exist:

| Method | Price Only | Price + 5 Greeks | Notes |
|--------|-----------|------------------|-------|
| `eval()` | ~45 ms | ~270 ms | Python loops, full validation |
| `fast_eval()` | ~10 ms | ~95 ms | **Deprecated** — JIT scalar loops |
| `vectorized_eval()` | 0.065 ms | 0.39 ms | **Recommended** — BLAS GEMV |
| `vectorized_eval_multi()` | — | 0.29 ms | Shared weights across derivatives |

`vectorized_eval()` is the recommended default. Use `vectorized_eval_multi()` when computing multiple derivatives at the same point.

!!! note "Why BLAS beats JIT"
    `fast_eval()` uses Numba JIT to compile scalar barycentric interpolation loops.
    But `vectorized_eval()` restructures the algorithm into matrix-vector products
    (BLAS GEMV), replacing 16,105 Python loop iterations with 5 BLAS calls for a 5D
    problem. Optimized BLAS (OpenBLAS/MKL) running a single GEMV is fundamentally
    faster than JIT-compiled scalar loops — the data access pattern is more
    cache-friendly and leverages SIMD vectorization at the hardware level.
    `fast_eval()` is deprecated and will be removed in a future version.

## Tensor Train (TT) vs MoCaX Extend

The PyChebyshev column comes from `compare_tensor_train.py` on Python 3.13
with 11 nodes per dimension, rank cap 15, cross seed 42 and dividend yield
0.02. The [quick start](user-guide/tensor-train.md#quick-start) uses zero
dividends and has a different evaluation count. The MoCaX column records
an earlier run with a random subgrid. Its budget and timing environment
differ, so these figures do not establish a speedup at equal cost.

### Build

| Metric | PyChebyshev TT | MoCaX TT |
|--------|----------------|----------|
| Build time | 1.55s | 5.73s |
| Function evaluations | 17,567 | 8,000 |
| TT ranks | [1, 11, 15, 15, 8, 1] | (not exposed) |
| Compression ratio | 27.7x | N/A |

### Price Accuracy (50 random test points)

| Metric | PyChebyshev TT | MoCaX TT |
|--------|----------------|----------|
| Mean error | 0.0003% | 0.093% |
| Max error | 0.0039% | 0.712% |
| Median error | 0.0002% | 0.045% |

### Evaluation Speed (1000 random points)

| Method | PyChebyshev TT | MoCaX TT |
|--------|----------------|----------|
| Single eval | 0.127 ms | -- |
| Batch eval | 0.0092 ms | 0.246 ms |

### Greeks Accuracy (10 scenarios, FD vs analytical)

| Greek | PyChebyshev avg error | MoCaX avg error |
|-------|-----------------------|-----------------|
| Delta | 0.0010% | 0.379% |
| Gamma | 0.0058% | 1.604% |

To reproduce: `uv run --with tqdm --with blackscholes python compare_tensor_train.py`
(requires MoCaX C++ library; PyChebyshev results are shown regardless).
