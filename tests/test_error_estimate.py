"""Error estimates."""
import math

import pytest

from pychebyshev import ChebyshevApproximation, ChebyshevTT


def built(model, **options):
    model.build(verbose=False, **options)
    return model


def test_tt_estimate_follows_the_scale_of_the_function():
    def estimate(scale):
        tt = ChebyshevTT(lambda x: scale * math.sin(x[0] + x[1] * x[2]), [[-1, 1]] * 3, [8] * 3)
        return built(tt, method="svd").error_estimate() / scale

    unit = estimate(1.0)
    assert 1e-8 < unit < 1e-3  # The true error is about 1e-6.
    assert estimate(1e6) == pytest.approx(unit, rel=1e-3)
    assert estimate(1e-6) == pytest.approx(unit, rel=1e-3)


@pytest.mark.parametrize("kind", ["dense", "tt"])
def test_estimate_sees_the_error_of_an_even_function(kind):
    def runge(x):
        return 1 / (1 + 25 * x[0] ** 2)

    if kind == "dense":
        model = built(ChebyshevApproximation(runge, [[-1, 1]], [20]))
    else:
        model = built(ChebyshevTT(runge, [[-1, 1]], [20]), method="svd")
    assert model.error_estimate() > 1e-3  # The true error is 0.038.


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_estimate_ignores_the_constant_term(n):
    model = built(ChebyshevApproximation(lambda *_: 5.0, [[-1, 1]], [n]))
    assert model.error_estimate() == pytest.approx(5.0 if n == 1 else 0.0, abs=1e-14)
