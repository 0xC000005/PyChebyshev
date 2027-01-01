"""Builds that fail, and models made from other models."""
import math

import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)


def make_fit(kind, function):
    args = (function, [[-1, 1], [-1, 1]], [4, 4])
    if kind == "dense":
        return ChebyshevApproximation(*args)
    if kind == "spline":
        return ChebyshevSpline(*args, knots=[[0], []])
    if kind == "slider":
        return ChebyshevSlider(*args, [[0], [1]], [0, 0])
    return ChebyshevTT(*args)


@pytest.mark.parametrize("failure", ["callback", "nonfinite", "coincident"])
def test_failed_first_build_is_unavailable(failure, tmp_path):
    def sample(p):
        if failure == "callback" and p[0] > 0:
            raise ArithmeticError
        return math.nan if failure == "nonfinite" else 5

    lo = 1.7e9
    domain = [lo, math.nextafter(lo, math.inf)] if failure == "coincident" else [-1, 1]
    fit = ChebyshevApproximation(sample, [domain], [4])
    with pytest.raises(ArithmeticError if failure == "callback" else ValueError):
        fit.build(verbose=False)
    assert not fit.built
    with pytest.raises(RuntimeError):
        fit.eval([domain[0]], [0])
    for fmt in ("pickle", "binary"):
        with pytest.raises(RuntimeError):
            fit.save(tmp_path / "bad", format=fmt)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["dense", "spline", "slider", "tt"])
def test_failed_rebuild_preserves_prior_fit(kind):
    fail = False

    def sample(p):
        if fail and p[1 if kind == "slider" else 0] > 0:
            raise ArithmeticError
        return sum(p) + (10 if fail else 0)

    fit = make_fit(kind, sample)
    if kind == "tt":
        fit.build(verbose=False, seed=42)
        report = fit.cross_diagnostics
        assert report is not None
    else:
        fit.build(verbose=False)
    fail = True
    with pytest.raises(ArithmeticError):
        fit.build(verbose=False, **({"method": "svd"} if kind == "tt" else {}))
    point = [-0.25, -0.5]
    if kind == "tt":
        assert fit.method == "cross"
        assert fit.cross_diagnostics is report
        value = fit.eval(point)
    else:
        value = fit.eval(point, [0, 0])
    assert value == pytest.approx(-0.75)


def test_overlapping_calls_use_independent_scratch():
    fit = make_fit("dense", lambda p: sum(p))
    fit.build(verbose=False)

    class Overlap(list):
        # Interleave two evaluations between axis reductions without timing threads.
        def __getitem__(self, index):
            if index == 0:
                fit.eval([0.25, -0.5], [0, 0])
            return super().__getitem__(index)

    assert fit.eval(Overlap([0.25, 0.5]), [0, 0]) == pytest.approx(0.75)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_nonfinite_pivot_cannot_replace_good_slider(invalid):
    bad = True

    def sample(p):
        return invalid if bad and p[0] == p[1] == 0 else 2 + p[0] - 3 * p[1]

    fit = make_fit("slider", sample)
    with pytest.raises(ValueError, match="non-finite"):
        fit.build(verbose=False)
    assert not fit.built
    bad = False
    fit.build(verbose=False)
    bad = True
    with pytest.raises(ValueError, match="non-finite"):
        fit.build(verbose=False)
    assert fit.eval([0.25, -0.5], [0, 0]) == pytest.approx(3.75)


BOX = [[-1, 1], [0, 3]]


def smooth(x):
    return math.exp(0.5 * x[0]) + x[1] ** 2


def built(model, **options):
    model.build(verbose=False, **options)
    return model


def test_derived_models_answer_settings_and_rebuild():
    dense = built(ChebyshevApproximation(smooth, BOX, error_threshold=1e-6))
    spline = built(ChebyshevSpline(smooth, BOX, [8, 8], knots=[[0.0], []]))
    for model in (dense, spline):
        for derived in (model + model, model * 2, model.slice((0, 0.3)), model.integrate(dims=[0])):
            assert derived.error_threshold is None
        combined = model + model
        combined.function = smooth
        combined.build(verbose=False)
        assert combined.eval([0.3, 2.0], [0, 0]) == pytest.approx(
            smooth([0.3, 2.0]), abs=1e-5
        )
