import math

import numpy as np
from scipy.special import ndtr

from pychebyshev import ChebyshevApproximation

STRIKE, BARRIER, DAYS = 100.0, 85.0, 252
NODES, WEIGHTS = np.polynomial.legendre.leggauss(300)


def knock_out_call(x):
    """One-year call that dies if the spot is at or below 85 at a daily check."""
    spot, vol, rate = x
    sd = vol * math.sqrt(1 / DAYS)
    drift = (rate - vol**2 / 2) / DAYS
    discount = math.exp(-rate / DAYS)
    low, high = math.log(BARRIER), math.log(spot) + 6 * vol
    y = low + (high - low) * (NODES + 1) / 2  # log spot
    w = WEIGHTS * (high - low) / 2

    def one_day(start):
        z = (y - start - drift) / sd
        return discount * w * np.exp(-z * z / 2) / (sd * math.sqrt(2 * math.pi))

    # Start from the Black-Scholes price one day before expiry and step back.
    d = (y - math.log(STRIKE) + drift) / sd
    value = np.exp(y) * ndtr(d + sd) - STRIKE * discount * ndtr(d)
    step = one_day(y[:, None])
    for _ in range(DAYS - 2):
        value = step @ value
    return float(one_day(math.log(spot)) @ value)


# --8<-- [start:model]
model = ChebyshevApproximation(
    knock_out_call,
    domain=[[90, 120], [0.15, 0.40], [0.00, 0.05]],  # spot, volatility, rate
    n_nodes=[11, 9, 5],
).build(verbose=False)  # calls knock_out_call 495 times

market = [100, 0.25, 0.03]
price, delta, gamma = model.eval_multi(market, [[0, 0, 0], [1, 0, 0], [2, 0, 0]])
print(f"{price:.4f}  {delta:.4f}  {gamma:.4f}")
# --8<-- [end:model]
