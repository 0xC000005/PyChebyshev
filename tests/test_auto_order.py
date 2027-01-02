"""Automatic order of the dimensions."""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevSpline,
    ChebyshevTT,
)


def test_auto_order_prefers_accuracy_to_size():
    def f(x):
        return math.exp(x[0] * x[1] + x[0] * x[2] * x[3])

    tt = ChebyshevTT.with_auto_order(f, [[-1, 1]] * 4, [9] * 4)
    points = np.random.default_rng(3).uniform(-1, 1, (200, 4))
    assert tt.cross_diagnostics.stop_reason == "tolerance"
    assert np.abs(tt.eval_batch(points) - [f(p) for p in points]).max() < 1e-4


@pytest.mark.parametrize("chain", [[0, 3, 1, 5, 2, 4], [3, 2, 0, 5, 4, 1], [4, 5, 1, 2, 0, 3]])
def test_auto_order_finds_an_order_that_fits_the_rank_cap(chain):
    calls = 0

    def f(x):
        nonlocal calls
        calls += 1
        return math.exp(0.5 * sum(x[a] * x[b] for a, b in itertools.pairwise(chain)))

    given = ChebyshevTT(f, [[-1, 1]] * 6, [9] * 6)
    given.build(verbose=False)
    assert given.cross_diagnostics.stop_reason != "tolerance"
    calls = 0
    tt = ChebyshevTT.with_auto_order(f, [[-1, 1]] * 6, [9] * 6)
    assert tt.cross_diagnostics.stop_reason == "tolerance"
    assert calls < 20_000
    points = np.random.default_rng(3).uniform(-1, 1, (200, 6))
    assert np.abs(tt.eval_batch(points) - [f(p) for p in points]).max() < 1e-4


def test_auto_order_keeps_the_better_fit_when_no_order_works():
    def f(x):
        return 1 / (1.01 + math.sin(9 * sum(x)))

    given = ChebyshevTT(f, [[-1, 1]] * 4, [9] * 4, max_rank=2)
    given.build(verbose=False)
    tt = ChebyshevTT.with_auto_order(f, [[-1, 1]] * 4, [9] * 4, max_rank=2)
    assert tt.cross_diagnostics.stop_reason != "tolerance"
    assert tt.cross_diagnostics.selection_error <= given.cross_diagnostics.selection_error


def mixed(x):
    # Low exact ranks, so a random TT-Cross start cannot change the best order.
    return (1 + x[0] * x[2]) * (1 + x[1] ** 2)


def auto_ordered():
    # Only x0 and x2 interact, so storing them next to each other lowers the rank.
    return ChebyshevTT.with_auto_order(
        mixed, [[-1, 1], [0, 3], [1, 2]], [7, 8, 9]
    )


def test_auto_order_keeps_the_callers_function():
    tt = auto_ordered()
    assert tt.dim_order != [0, 1, 2]
    assert tt.function is mixed


def test_auto_order_warns_only_about_the_model_it_returns():
    def pairs(x):
        return math.exp(x[0] * x[2] + x[1] * x[3])

    def build(max_rank):
        return ChebyshevTT.with_auto_order(pairs, [[-1, 1]] * 4, [6] * 4, max_rank=max_rank)

    given = ChebyshevTT(pairs, [[-1, 1]] * 4, [6] * 4, max_rank=8)
    with pytest.warns(RuntimeWarning):
        given.build(verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert build(8).cross_diagnostics.stop_reason == "tolerance"
    with pytest.warns(RuntimeWarning, match="without meeting tolerance") as caught:
        build(2)
    assert [w.filename for w in caught] == [__file__]


def _t3_f_abs(x):
    return abs(x[0])


def _t4_f_5d(x):
    return math.sin(x[0]) * math.cos(x[2]) + x[1] * x[4]


class TestAutoDimOrder:
    def test_with_auto_order_returns_tt(self):
        tt = ChebyshevTT.with_auto_order(
            _t4_f_5d, [[-1, 1]] * 5, [6] * 5,
            max_rank=8, n_trials=3,
        )
        assert isinstance(tt, ChebyshevTT)
        assert tt.num_dimensions == 5

    def test_dim_order_property_default(self):
        def f(x):
            return x[0]
        tt = ChebyshevTT(f, [[-1, 1]], [4])
        tt.build(verbose=False)
        assert tt.dim_order == [0]

    def test_dim_order_after_with_auto_order(self):
        tt = ChebyshevTT.with_auto_order(
            _t4_f_5d, [[-1, 1]] * 5, [6] * 5,
            max_rank=8, n_trials=3,
        )
        assert sorted(tt.dim_order) == [0, 1, 2, 3, 4]

    def test_eval_accepts_original_order(self):
        tt = ChebyshevTT.with_auto_order(
            _t4_f_5d, [[-1, 1]] * 5, [6] * 5,
            max_rank=8, n_trials=3,
        )
        ref = ChebyshevTT(_t4_f_5d, [[-1, 1]] * 5, [6] * 5, max_rank=8)
        ref.build(verbose=False)
        x_test = [0.3, -0.4, 0.5, 0.1, -0.2]
        np.testing.assert_allclose(
            tt.eval(x_test), ref.eval(x_test), atol=1e-5
        )

    def test_save_load_preserves_dim_order(self, tmp_path):
        tt = ChebyshevTT.with_auto_order(
            _t4_f_5d, [[-1, 1]] * 5, [6] * 5,
            max_rank=8, n_trials=3,
        )
        path = tmp_path / "tt.pkl"
        tt.save(str(path))
        loaded = ChebyshevTT.load(str(path))
        assert loaded.dim_order == tt.dim_order


class TestCrossFeatures:
    def test_auto_knot_spline_supports_sobol(self):
        spl = ChebyshevSpline.auto_knots(
            _t3_f_abs, [[-1, 1]], max_knots_per_dim=3,
        )
        result = spl.sobol_indices()
        assert result["variance"] > 0
        assert result["first_order"][0] == pytest.approx(1.0, abs=1e-3)

    def test_auto_dim_order_tt_supports_integrate(self):
        tt = ChebyshevTT.with_auto_order(
            _t4_f_5d, [[-1, 1]] * 5, [6] * 5,
            max_rank=8, n_trials=2,
        )
        result = tt.integrate()
        assert isinstance(result, float)

    def test_auto_knot_spline_supports_v019_plot_1d(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
        except ImportError:
            pytest.skip("matplotlib not installed")

        spl = ChebyshevSpline.auto_knots(
            _t3_f_abs, [[-1, 1]], max_knots_per_dim=3,
        )
        ax = spl.plot_1d()
        assert ax is not None


@pytest.mark.parametrize("options", [
    {"n_trials": 0},  # one build
    {"max_rank": 12},  # a second build in the new order
    {"max_rank": 3},  # a coarse build as well
])
def test_auto_order_counts_the_calls_of_every_build(options):
    points = []

    def f(x):
        points.append(x)
        return math.exp(x[0] * x[2]) + math.sin(x[1] * x[3])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tt = ChebyshevTT.with_auto_order(f, [[-1, 1]] * 4, [6] * 4, **options)
    assert tt.total_build_evals == len(points)
