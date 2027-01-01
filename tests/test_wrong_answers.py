"""Results that used to be wrong without any error."""

import itertools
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


def test_auto_order_prefers_accuracy_to_size():
    def f(x, _):
        return math.exp(x[0] * x[1] + x[0] * x[2] * x[3])

    tt = ChebyshevTT.with_auto_order(f, 4, [[-1, 1]] * 4, [9] * 4)
    points = np.random.default_rng(3).uniform(-1, 1, (200, 4))
    assert tt.cross_diagnostics.stop_reason == "tolerance"
    assert np.abs(tt.eval_batch(points) - [f(p, None) for p in points]).max() < 1e-4


@pytest.mark.parametrize("chain", [[0, 3, 1, 5, 2, 4], [3, 2, 0, 5, 4, 1], [4, 5, 1, 2, 0, 3]])
def test_auto_order_finds_an_order_that_fits_the_rank_cap(chain):
    calls = 0

    def f(x, _):
        nonlocal calls
        calls += 1
        return math.exp(0.5 * sum(x[a] * x[b] for a, b in itertools.pairwise(chain)))

    given = ChebyshevTT(f, 6, [[-1, 1]] * 6, [9] * 6)
    given.build(verbose=False)
    assert given.cross_diagnostics.stop_reason != "tolerance"
    calls = 0
    tt = ChebyshevTT.with_auto_order(f, 6, [[-1, 1]] * 6, [9] * 6)
    assert tt.cross_diagnostics.stop_reason == "tolerance"
    assert calls < 20_000
    points = np.random.default_rng(3).uniform(-1, 1, (200, 6))
    assert np.abs(tt.eval_batch(points) - [f(p, None) for p in points]).max() < 1e-4


def test_auto_order_keeps_the_better_fit_when_no_order_works():
    def f(x, _):
        return 1 / (1.01 + math.sin(9 * sum(x)))

    given = ChebyshevTT(f, 4, [[-1, 1]] * 4, [9] * 4, max_rank=2)
    given.build(verbose=False)
    tt = ChebyshevTT.with_auto_order(f, 4, [[-1, 1]] * 4, [9] * 4, max_rank=2)
    assert tt.cross_diagnostics.stop_reason != "tolerance"
    assert tt.cross_diagnostics.selection_error <= given.cross_diagnostics.selection_error


@pytest.mark.parametrize(
    "f,domain,knots",
    [
        (lambda x, _: abs(x[0] - 0.3) + math.sin(x[0]), [[-1, 1]], [[0.3]]),
        (lambda x, _: max(x[0] - 103.3, 0) * (1 + x[1]), [[50, 150], [0.1, 0.4]], [[103.3], []]),
        (lambda x, _: abs(x[0] - 0.1) + abs(x[0] - 0.13), [[-1, 1]], [[0.1, 0.13]]),
        (lambda x, _: float(x[0] > 0.37) + x[0], [[0, 1]], [[0.37]]),
        # Invisible on the line through the midpoint.
        (lambda x, _: abs(x[0] - 0.3) * x[1], [[-1, 1]] * 2, [[0.3], []]),
        # A weak kink on a curved background.
        (lambda x, _: 0.1 * abs(x[0] - 0.3) + math.exp(x[0]), [[-1, 1]], [[0.3]]),
    ],
)
def test_auto_knots_land_on_the_kinks(f, domain, knots):
    spline = ChebyshevSpline.auto_knots(f, len(domain), domain)
    assert [len(k) for k in spline.knots] == [len(k) for k in knots]
    for found, expected in zip(spline.knots, knots, strict=True):
        assert found == pytest.approx(expected, rel=1e-11)
    for point in np.random.default_rng(0).uniform(*np.transpose(domain), (200, len(domain))):
        assert spline.eval(list(point), [0] * len(domain)) == pytest.approx(f(point, None), abs=1e-9)


def test_auto_knots_keeps_neighbouring_kinks_apart():
    centres = [-0.1, 0.05, 0.2]
    spline = ChebyshevSpline.auto_knots(
        lambda x, _: sum(math.log(math.cosh(40 * (x[0] - c))) for c in centres), 1, [[-1, 1]]
    )
    assert spline.knots[0] == pytest.approx(centres, abs=1e-3)


def test_auto_knots_ignores_lines_edges_and_moving_kinks():
    rng = np.random.default_rng(0)
    for lo in (0.0, 100.0, -3.0) * 20:
        a, b = rng.normal(size=2)
        line = ChebyshevSpline.auto_knots(
            lambda x, _, a=a, b=b, lo=lo: a * (x[0] - lo) + b, 1, [[lo, lo + 1]]
        )
        assert line.knots == [[]]
    steep = ChebyshevSpline.auto_knots(lambda x, _: math.exp(20 * x[0]), 1, [[0, 1]])
    assert steep.knots == [[]]
    calls = []
    moving = ChebyshevSpline.auto_knots(
        lambda x, _: calls.append(1) or max(x[0] + x[1], 0), 2, [[-1, 1]] * 2
    )
    assert moving.knots == [[], []]
    assert len(calls) < 6_000


def test_evaluation_points_follow_the_dense_layout_after_a_reorder():
    def f(x, _):
        return x[0] + 10 * x[1] + 100 * x[2]

    domain, n_nodes = [[-1, 1], [0, 2], [3, 4]], [2, 3, 4]
    tt = built(ChebyshevTT(f, 3, domain, n_nodes)).reorder([2, 0, 1])
    points = tt.get_evaluation_points()
    values = np.array([f(x, None) for x in points])
    np.testing.assert_allclose(tt.to_dense().ravel(), values, rtol=1e-13)
    copy = ChebyshevTT.from_values(values.reshape(n_nodes), 3, domain, n_nodes)
    assert copy.eval([0.1, 0.2, 3.3]) == pytest.approx(332.1, abs=1e-10)


def test_orthogonalizing_updates_the_ranks():
    tt = built(ChebyshevTT(coupled, 4, [[-1, 1]] * 4, [6, 7, 8, 9]), method="svd")
    tt = tt.slice((0, 0.3))
    before = tt.tt_ranks
    estimate = tt.error_estimate()
    tt.orth_left(2)
    tt.orth_right(0)
    ranks = [1] + [core.shape[2] for core in tt._coeff_cores]
    assert ranks != before
    assert tt.tt_ranks == ranks
    assert tt.error_estimate() == pytest.approx(estimate, rel=1e-10)
