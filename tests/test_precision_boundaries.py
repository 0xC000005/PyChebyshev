"""Closed-form checks for narrow intervals and tensor algebra."""

import math

import numpy as np
import pytest

from pychebyshev import ChebyshevApproximation, ChebyshevSpline, ChebyshevTT


def test_adaptive_timestamp_probes_stay_inside_domain():
    lo = 1.7e9
    hi = lo + 64 * math.ulp(lo)

    def cubic(p, _):
        assert lo < p[0] < hi
        return (2 * ((p[0] - lo) / (hi - lo)) - 1) ** 3

    a = ChebyshevApproximation(cubic, 1, [[lo, hi]], error_threshold=0.1, max_n=6)
    a.build(verbose=False)
    assert a.n_nodes == [6]
    assert a.eval([lo + (hi - lo) / 4], [0]) == pytest.approx(-0.125, abs=1e-12)


def test_unrepresentable_lookahead_rejected_before_endpoint_call():
    lo = 1.7e9
    hi = lo + 16 * math.ulp(lo)

    def constant(p, _):
        assert lo < p[0] < hi
        return 1.0

    a = ChebyshevApproximation(constant, 1, [[lo, hi]], error_threshold=0.1, max_n=6)
    with pytest.raises(ValueError, match="interior"):
        a.build(verbose=False)


@pytest.mark.parametrize("w", [1e-14, 1e-12])
def test_narrow_interval_resolves_distinct_coordinates(w):
    a = ChebyshevApproximation(lambda p, _: p[0] / w, 1, [[0, w]], [8])
    a.build(verbose=False)
    for u in (0.0, 0.5, 1.0):
        x = [u * w]
        expected = pytest.approx(u, abs=1e-12)
        assert a.eval(x, [0]) == expected
        assert a.vectorized_eval(x, [0]) == expected
        assert a.vectorized_eval_batch(np.array([x]), [0])[0] == expected
        assert a.vectorized_eval_multi(x, [[0]])[0] == expected
    sliced = a.extrude((1, (-1, 1), 3)).slice((0, w / 2))
    assert sliced.eval([0], [0]) == pytest.approx(0.5, abs=1e-12)
    t = ChebyshevTT(lambda p, _: p[0] / w + p[1], 2, [[0, w], [-1, 1]], [8, 3])
    t.build(method="svd", verbose=False)
    assert t.slice((0, w / 2)).eval([0]) == pytest.approx(0.5, abs=1e-12)


def test_narrow_spline_distinguishes_knots_and_partial_intervals():
    w = 1e-14
    s = ChebyshevSpline(lambda p, _: p[0] / w, 1, [[0, w]], [8], knots=[[w / 2]])
    s.build(verbose=False)
    assert w * s.eval([w / 4], [1]) == pytest.approx(1, abs=1e-12)
    assert s.integrate(bounds=[(w / 4, 3 * w / 4)]) / w == pytest.approx(
        0.25, abs=1e-12
    )


@pytest.mark.parametrize("scale", [1e-100, 1e-18, 1e-16, 1.0, 1e160])
def test_tensor_algebra_preserves_scaled_interaction(scale):
    t = ChebyshevTT(lambda p, _: 1 + p[0] * p[1], 2, [[-1, 1]] * 2, [6, 6], max_rank=4)
    t.build(method="svd", verbose=False)
    t = t * scale
    assert (t + t).eval([0.5, -0.5]) / scale == pytest.approx(1.5, abs=1e-12)
    assert t.reorder([1, 0]).eval([0.5, -0.5]) / scale == pytest.approx(0.75, abs=1e-12)


def test_spline_pickle_retains_piece_validation_error(tmp_path):
    s = ChebyshevSpline(
        lambda p, _: 1 / (1 + 400 * p[0] ** 2),
        1,
        [[-1, 1]],
        [None],
        knots=[[]],
        error_threshold=1e-8,
        max_n=16,
    )
    with pytest.warns(RuntimeWarning, match="max_n"):
        s.build(verbose=False)
    observed = abs(1 - s.eval([0], [0]))
    assert observed > 0.7
    s.save(tmp_path / "fit")
    restored = ChebyshevSpline.load(tmp_path / "fit")
    assert restored.error_estimate() == pytest.approx(observed, abs=1e-12)


@pytest.mark.parametrize("scale,n", [(1.0, 5), (1e300, 8)])
def test_near_node_linear_reference(scale, n):
    a = ChebyshevApproximation(lambda p, _: scale * (1 + p[0] / 4), 1, [[-1, 1]], [n])
    a.build(verbose=False)
    root = a.nodes[0][n // 2]
    for x in (root, math.nextafter(root, -1), math.nextafter(root, 1)):
        expected = pytest.approx(1 + x / 4, abs=2e-15)
        assert a.eval([x], [0]) / scale == expected
        assert a.vectorized_eval([x], [0]) / scale == expected
        assert a.vectorized_eval_batch(np.array([[x]]), [0])[0] / scale == expected
        assert a.vectorized_eval_multi([x], [[0]])[0] / scale == expected
        with pytest.warns(DeprecationWarning):
            assert a.fast_eval([x], [0]) / scale == expected


@pytest.mark.parametrize("kind", ["dense", "tt"])
def test_slice_next_to_zero_node(kind):
    def linear(p, _):
        return 1 + p[0] + p[1]

    args = (linear, 2, [[-1, 1]] * 2, [5, 4])
    if kind == "dense":
        a = ChebyshevApproximation(*args)
        a.build(verbose=False)
    else:
        a = ChebyshevTT(*args)
        a.build(method="svd", verbose=False)
    sliced = a.slice((0, 1e-310))
    value = sliced.eval([0.25], [0]) if kind == "dense" else sliced.eval([0.25])
    assert value == pytest.approx(1.25, abs=1e-12)
