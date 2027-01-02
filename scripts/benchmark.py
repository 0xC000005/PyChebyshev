"""Time a full-grid model and a tensor train. The numbers on docs/benchmarks.md come from this script.

Use one thread: OPENBLAS_NUM_THREADS=1 python scripts/benchmark.py
"""
import math
import platform
from timeit import repeat

import numpy as np
import scipy
from scipy.special import ndtr

from pychebyshev import ChebyshevApproximation, ChebyshevTT


def call(x):
    spot, strike, maturity, vol, rate = x
    sd = vol * math.sqrt(maturity)
    d = (math.log(spot / strike) + (rate + vol**2 / 2) * maturity) / sd
    return spot * ndtr(d) - strike * math.exp(-rate * maturity) * ndtr(d - sd)


def call3(x):
    spot, maturity, vol = x
    return call([spot, 100, maturity, vol, 0.03])


def microseconds(function, number):
    return min(repeat(function, number=number, repeat=7)) / number * 1e6


def report(name, model, function, calls):
    low, high = np.array(model.domain).T
    points = np.random.default_rng(0).uniform(low, high, (1000, len(low)))
    error = np.max(np.abs(model.eval_batch(points) - [function(p) for p in points]))
    point = points[0].tolist()
    rest = [0] * (len(low) - 1)
    greeks = [[0, *rest], [1, *rest], [2, *rest]]  # value, Delta, Gamma
    one = microseconds(lambda: model.eval(point), 1000)
    three = microseconds(lambda: model.eval_multi(point, greeks), 1000)
    batch = microseconds(lambda: model.eval_batch(points), 20) / len(points)
    print(f"{name:13}{calls:7,}{error:10.1e}{one:8.0f}{three:10.0f}{batch:9.1f}")


print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
domain = [[80, 120], [90, 110], [0.25, 1], [0.15, 0.35], [0.01, 0.08]]
dense = ChebyshevApproximation(call3, [domain[0], domain[2], domain[3]], [11] * 3).build()
tt = ChebyshevTT(call, domain, [11] * 5, max_rank=15, tolerance=1e-5).build(seed=42)
print(f"Tensor train: stopped by {tt.cross_diagnostics.stop_reason}, ranks {tt.tt_ranks}\n")
print("               calls     error   value  + Greeks    batch")
report("Full grid", dense, call3, dense.n_evaluations)
report("Tensor train", tt, call, tt.total_build_evals)
