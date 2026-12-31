"""A serialization failure or failed rebuild must never expose a partial approximation."""

import math
import os
import threading

import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)


def make_fit(kind, function):
    args = (function, 2, [[-1, 1], [-1, 1]], [4, 4])
    if kind == "dense":
        return ChebyshevApproximation(*args)
    if kind == "spline":
        return ChebyshevSpline(*args, knots=[[0], []])
    if kind == "slider":
        return ChebyshevSlider(*args, [[0], [1]], [0, 0])
    return ChebyshevTT(*args)


class _SingleUseMetadata:
    def __init__(self):
        self.calls = 0

    def __getstate__(self):
        self.calls += 1
        assert self.calls == 1, "metadata was serialized more than once"
        return {"calls": self.calls}


@pytest.mark.parametrize("kind", ["dense", "spline", "slider", "tt"])
def test_pickle_serializes_metadata_once(kind, tmp_path):
    fit = make_fit(kind, lambda p, _: sum(p))
    fit.build(verbose=False, **({"method": "svd"} if kind == "tt" else {}))
    path = tmp_path / "fit.pkl"
    fit.save(path)
    fit.additional_data = _SingleUseMetadata()
    fit.save(path)
    assert fit.additional_data.calls == 1
    assert type(fit).load(path).additional_data.calls == 1


@pytest.mark.parametrize("kind", ["dense", "spline", "slider", "tt"])
def test_failed_pickle_save_preserves_previous_fit(kind, tmp_path):
    fit = make_fit(kind, lambda p, _: sum(p))
    fit.build(verbose=False, **({"method": "svd"} if kind == "tt" else {}))
    path = tmp_path / "fit.pkl"
    fit.save(path)
    original = path.read_bytes()
    fit.additional_data = threading.Lock()  # Cannot be pickled.
    with pytest.raises(TypeError):
        fit.save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    restored = type(fit).load(path)
    point = [0.25, 0.5]
    value = restored.eval(point) if kind == "tt" else restored.eval(point, [0, 0])
    assert value == pytest.approx(0.75)


@pytest.mark.parametrize("failure", ["callback", "nonfinite", "coincident"])
def test_failed_first_build_is_unavailable(failure, tmp_path):
    def sample(p, _):
        if failure == "callback" and p[0] > 0:
            raise ArithmeticError
        return math.nan if failure == "nonfinite" else 5

    lo = 1.7e9
    domain = [lo, math.nextafter(lo, math.inf)] if failure == "coincident" else [-1, 1]
    fit = ChebyshevApproximation(sample, 1, [domain], [4])
    with pytest.raises(ArithmeticError if failure == "callback" else ValueError):
        fit.build(verbose=False)
    assert not fit.is_construction_finished()
    with pytest.raises(RuntimeError):
        fit.eval([domain[0]], [0])
    for fmt in ("pickle", "binary"):
        with pytest.raises(RuntimeError):
            fit.save(tmp_path / "bad", format=fmt)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["dense", "spline", "slider", "tt"])
def test_failed_rebuild_preserves_prior_fit(kind):
    fail = False

    def sample(p, _):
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


@pytest.mark.parametrize("operation", ["extrude", "slice", "spline_copy"])
def test_scaling_derived_fit_leaves_parent_unchanged(operation):
    kind = "spline" if operation == "spline_copy" else "slider"
    parent = make_fit(kind, lambda p, _: sum(p))
    parent.build(verbose=False)
    if operation == "extrude":
        child = parent.extrude((2, (-1, 1), 4))
        point = [0.25, 0.5, 0.1]
    elif operation == "slice":
        child = parent.slice((1, 0.5))
        point = [0.25]
    else:
        child = parent.slice([])
        point = [0.25, 0.5]
    child *= 2
    assert child.eval(point, [0] * len(point)) == pytest.approx(1.5)
    assert parent.eval([0.25, 0.5], [0, 0]) == pytest.approx(0.75)


def test_fast_eval_overlapping_calls_use_independent_scratch():
    fit = make_fit("dense", lambda p, _: sum(p))
    fit.build(verbose=False)

    class Overlap(list):
        # Interleave two evaluations between axis reductions without timing threads.
        def __getitem__(self, index):
            if index == 0:
                fit.fast_eval([0.25, -0.5], [0, 0])
            return super().__getitem__(index)

    with pytest.warns(DeprecationWarning):
        assert fit.fast_eval(Overlap([0.25, 0.5]), [0, 0]) == pytest.approx(0.75)


def test_scaling_parent_leaves_unsliced_slide_unchanged():
    parent = ChebyshevSlider(
        lambda p, _: sum(p), 3, [[-1, 1]] * 3, [4] * 3, [[0, 1], [2]], [0] * 3
    )
    parent.build(verbose=False)
    child = parent.slice((1, 0.5))
    parent *= 2
    assert child.eval([0.25, 0.125], [0, 0]) == pytest.approx(0.875)


@pytest.mark.skipif(os.name != "posix", reason="Unix path traversal")
@pytest.mark.parametrize("route", ["fit/", "fit/.", "missing/../fit", "plain/../fit", "broken"])
def test_invalid_save_path_preserves_file(tmp_path, route):
    fit = make_fit("dense", lambda p, _: sum(p))
    fit.build(verbose=False)
    target = tmp_path / "fit"
    target.write_bytes(b"keep")
    (tmp_path / "plain").touch()
    (tmp_path / "broken").symlink_to("missing/../fit")
    # Passing a string retains the trailing separator.
    with pytest.raises(OSError):
        fit.save(os.path.join(tmp_path, route))
    assert target.read_bytes() == b"keep"


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_nonfinite_pivot_cannot_replace_good_slider(invalid):
    bad = True

    def sample(p, _):
        return invalid if bad and p[0] == p[1] == 0 else 2 + p[0] - 3 * p[1]

    fit = make_fit("slider", sample)
    with pytest.raises(ValueError, match="pivot"):
        fit.build(verbose=False)
    assert not fit.is_construction_finished()
    bad = False
    fit.build(verbose=False)
    bad = True
    with pytest.raises(ValueError, match="pivot"):
        fit.build(verbose=False)
    assert fit.eval([0.25, -0.5], [0, 0]) == pytest.approx(3.75)
