"""Results that used to be wrong without any error."""

import math

import numpy as np
import pytest

from pychebyshev import ChebyshevApproximation, ChebyshevSpline, ChebyshevTT


def built(model, **options):
    model.build(verbose=False, **options)
    return model


def coupled(x, _):
    return math.exp(-(x[0] * x[1] + x[1] * x[2] + x[2] * x[3] + x[0] * x[3]))


@pytest.mark.parametrize("order", [[3, 2, 1, 0], [2, 0, 3, 1], [0, 2, 1, 3]])
def test_reorder_keeps_the_accuracy_of_the_fit(order):
    tt = built(ChebyshevTT(coupled, 4, [[-1, 1]] * 4, [9] * 4, max_rank=12), method="svd")
    points = np.random.default_rng(0).uniform(-1, 1, (200, 4))
    exact = np.array([coupled(p, None) for p in points])
    before = np.abs(tt.eval_batch(points) - exact).max()
    after = np.abs(tt.reorder(order).eval_batch(points) - exact).max()
    assert after < 3 * before


@pytest.mark.parametrize("bounds", [None, [(-0.5, 0.25)]])
def test_automatic_spline_integrates_over_one_axis(bounds):
    def f(x, _):
        return math.exp(x[0]) if x[1] < 0 else math.exp(x[0]) * math.sin(12 * x[0])

    spline = built(
        ChebyshevSpline(f, 2, [[-1, 1]] * 2, knots=[[], [0.0]], error_threshold=1e-8)
    )
    assert len({tuple(p.n_nodes) for p in spline._pieces}) == 2
    below, above = (1, 1) if bounds is None else (0.5, 0.25)
    result = spline.integrate(dims=[1], bounds=bounds)
    for x in (-0.9, 0.1, 0.7):
        exact = math.exp(x) * (below + above * math.sin(12 * x))
        assert result.eval([x], [0]) == pytest.approx(exact, abs=1e-7)


def test_tt_estimate_follows_the_scale_of_the_function():
    def estimate(scale):
        tt = ChebyshevTT(lambda x, _: scale * math.sin(x[0] + x[1] * x[2]), 3, [[-1, 1]] * 3, [8] * 3)
        return built(tt, method="svd").error_estimate() / scale

    unit = estimate(1.0)
    assert 1e-8 < unit < 1e-3  # The true error is about 1e-6.
    assert estimate(1e6) == pytest.approx(unit, rel=1e-3)
    assert estimate(1e-6) == pytest.approx(unit, rel=1e-3)


@pytest.mark.parametrize("kind", ["dense", "tt"])
def test_estimate_sees_the_error_of_an_even_function(kind):
    def runge(x, _):
        return 1 / (1 + 25 * x[0] ** 2)

    if kind == "dense":
        model = built(ChebyshevApproximation(runge, 1, [[-1, 1]], [20]))
    else:
        model = built(ChebyshevTT(runge, 1, [[-1, 1]], [20]), method="svd")
    assert model.error_estimate() > 1e-3  # The true error is 0.038.


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_estimate_ignores_the_constant_term(n):
    model = built(ChebyshevApproximation(lambda *_: 5.0, 1, [[-1, 1]], [n]))
    assert model.error_estimate() == pytest.approx(5.0 if n == 1 else 0.0, abs=1e-14)


def test_builds_repeat_without_a_seed():
    def build():
        return built(ChebyshevTT(coupled, 4, [[-1, 1]] * 4, [9] * 4, max_rank=5))

    first, second = build(), build()
    assert all(np.array_equal(a, b) for a, b in zip(first._coeff_cores, second._coeff_cores, strict=True))


def test_large_grid_count_does_not_overflow():
    model = ChebyshevApproximation(coupled, 4, [[-1, 1]] * 4, [65536] * 4)
    assert model.get_num_evaluation_points() == 2**64


@pytest.mark.parametrize("kind", ["dense", "spline"])
def test_close_roots_on_a_narrow_domain_are_kept(kind):
    roots = [3.0e-10, 3.5e-10]

    def f(x, _):
        return (x[0] - roots[0]) * (x[0] - roots[1]) * 1e20

    if kind == "dense":
        model = ChebyshevApproximation(f, 1, [[0, 1e-9]], [6])
    else:
        model = ChebyshevSpline(f, 1, [[0, 1e-9]], [6], [[6e-10]])
    assert built(model).roots() == pytest.approx(roots, rel=1e-6)


def test_plot_of_a_reordered_model_uses_the_callers_axes():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    tt = built(ChebyshevTT(lambda x, _: x[0] + x[1] + x[2], 3, [[0, 1], [10, 20], [300, 500]], [3] * 3))
    ax = tt.reorder([2, 0, 1]).plot_1d(fixed={0: 0.5, 2: 400.0})
    x, y = ax.lines[0].get_data()
    plt.close(ax.figure)
    assert (x[0], x[-1]) == (10, 20)
    assert y == pytest.approx(400.5 + x)
