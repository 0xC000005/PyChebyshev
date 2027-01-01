"""Automatic knots."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pychebyshev import ChebyshevApproximation, ChebyshevSpline


@pytest.mark.parametrize(
    "f,domain,knots",
    [
        (lambda x: abs(x[0] - 0.3) + math.sin(x[0]), [[-1, 1]], [[0.3]]),
        (lambda x: max(x[0] - 103.3, 0) * (1 + x[1]), [[50, 150], [0.1, 0.4]], [[103.3], []]),
        (lambda x: abs(x[0] - 0.1) + abs(x[0] - 0.13), [[-1, 1]], [[0.1, 0.13]]),
        (lambda x: float(x[0] > 0.37) + x[0], [[0, 1]], [[0.37]]),
        # Invisible on the line through the midpoint.
        (lambda x: abs(x[0] - 0.3) * x[1], [[-1, 1]] * 2, [[0.3], []]),
        # A weak kink on a curved background.
        (lambda x: 0.1 * abs(x[0] - 0.3) + math.exp(x[0]), [[-1, 1]], [[0.3]]),
    ],
)
def test_auto_knots_land_on_the_kinks(f, domain, knots):
    spline = ChebyshevSpline.auto_knots(f, domain)
    assert [len(k) for k in spline.knots] == [len(k) for k in knots]
    for found, expected in zip(spline.knots, knots, strict=True):
        assert found == pytest.approx(expected, rel=1e-11)
    for point in np.random.default_rng(0).uniform(*np.transpose(domain), (200, len(domain))):
        assert spline.eval(list(point), [0] * len(domain)) == pytest.approx(f(point), abs=1e-9)


def test_auto_knots_keeps_neighbouring_kinks_apart():
    centres = [-0.1, 0.05, 0.2]
    spline = ChebyshevSpline.auto_knots(
        lambda x: sum(math.log(math.cosh(40 * (x[0] - c))) for c in centres), [[-1, 1]]
    )
    assert spline.knots[0] == pytest.approx(centres, abs=1e-3)


def test_auto_knots_ignores_lines_edges_and_moving_kinks():
    rng = np.random.default_rng(0)
    for lo in (0.0, 100.0, -3.0) * 20:
        a, b = rng.normal(size=2)
        line = ChebyshevSpline.auto_knots(
            lambda x, a=a, b=b, lo=lo: a * (x[0] - lo) + b, [[lo, lo + 1]]
        )
        assert line.knots == [[]]
    steep = ChebyshevSpline.auto_knots(lambda x: math.exp(20 * x[0]), [[0, 1]])
    assert steep.knots == [[]]
    calls = []
    moving = ChebyshevSpline.auto_knots(
        lambda x: calls.append(1) or max(x[0] + x[1], 0), [[-1, 1]] * 2
    )
    assert moving.knots == [[], []]
    assert len(calls) < 6_000


def _t3_f_abs(x):
    return abs(x[0])


def _t3_f_two_kinks(x):
    return max(0, x[0]) + max(0, x[0] - 0.5)


def _t3_f_smooth(x):
    return math.sin(x[0])


class TestAutoKnots:
    def test_recovers_single_kink(self):
        spl = ChebyshevSpline.auto_knots(
            _t3_f_abs, [[-1, 1]],
            max_knots_per_dim=3,
            n_scan_points=200,
        )
        assert isinstance(spl, ChebyshevSpline)
        knots = spl.get_special_points()
        assert any(abs(k) < 0.1 for k in knots[0])

    def test_recovers_two_kinks(self):
        spl = ChebyshevSpline.auto_knots(
            _t3_f_two_kinks, [[-1, 1]],
            max_knots_per_dim=4,
            n_scan_points=300,
        )
        knots = spl.get_special_points()[0]
        assert any(abs(k) < 0.1 for k in knots)
        assert any(abs(k - 0.5) < 0.1 for k in knots)

    def test_smooth_function_few_knots(self):
        spl = ChebyshevSpline.auto_knots(
            _t3_f_smooth, [[-1, 1]],
            max_knots_per_dim=3,
            threshold_factor=10.0,
        )
        knots = spl.get_special_points()[0]
        assert len(knots) == 0

    def test_max_knots_per_dim_caps(self):
        spl = ChebyshevSpline.auto_knots(
            _t3_f_two_kinks, [[-1, 1]],
            max_knots_per_dim=1,
        )
        knots = spl.get_special_points()[0]
        assert len(knots) <= 1

    def test_auto_knots_rejects_nan_function(self):
        def f(x):
            if x[0] > 0.5:
                return float("nan")
            return abs(x[0])

        with pytest.raises(ValueError, match="non-finite"):
            ChebyshevSpline.auto_knots(f, [[-1, 1]], max_knots_per_dim=3)


class TestNaNGuards:
    def test_build_rejects_nan_function(self):
        def f(x):
            return float("nan") if x[0] > 0 else x[0]

        cheb = ChebyshevApproximation(f, [[-1, 1]], [6])
        with pytest.raises(ValueError, match="non-finite"):
            cheb.build(verbose=False)

    def test_build_rejects_inf_function(self):
        def f(x):
            return float("inf") if x[0] > 0.9 else x[0]

        cheb = ChebyshevApproximation(f, [[-1, 1]], [10])
        with pytest.raises(ValueError, match="non-finite"):
            cheb.build(verbose=False)
