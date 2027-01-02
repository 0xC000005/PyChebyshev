"""Tensor-train derivatives against closed forms the grid represents exactly."""

import math

import numpy as np
import pytest

from pychebyshev import ChebyshevTT


def fit(f, domain, nodes):
    tt = ChebyshevTT(f, domain, nodes, max_rank=6, tolerance=1e-12)
    tt.build(verbose=False, method="svd")
    return tt


@pytest.mark.parametrize("point", [(0.3, 0.7, -1.2), (-1, 0, -3), (1, 2, 1)])
def test_mixed_derivatives_of_polynomial_are_exact(point):
    # The last two points are domain endpoints.
    tt = fit(
        lambda p: p[0] ** 3 * p[1] ** 2 * p[2] ** 2 + p[0] * p[1],
        [[-1, 1], [0, 2], [-3, 1]],
        [6, 5, 4],
    )
    x, y, z = point
    expected = {
        (0, 0, 0): x**3 * y**2 * z**2 + x * y,
        (1, 0, 0): 3 * x**2 * y**2 * z**2 + y,
        (0, 1, 0): 2 * x**3 * y * z**2 + x,
        (0, 0, 1): 2 * x**3 * y**2 * z,
        (2, 0, 0): 6 * x * y**2 * z**2,
        (1, 1, 0): 6 * x**2 * y * z**2 + 1,
        (2, 1, 0): 12 * x * y * z**2,
        (1, 1, 1): 12 * x**2 * y * z,
        (2, 2, 2): 24 * x,
    }
    orders = [list(o) for o in expected]
    # With z stored between x and y, the order (1, 1, 0) leaves a gap.
    for model in (tt, tt.reorder([2, 0, 1]), tt.reorder([0, 2, 1])):
        actual = model.eval_multi(list(point), orders)
        assert actual == pytest.approx(list(expected.values()), rel=1e-9, abs=1e-9)
        assert model.eval_batch([point], orders)[0] == pytest.approx(actual, rel=1e-12, abs=1e-12)


def test_high_degree_endpoint_derivatives_are_exact():
    # T24'(1) = 24^2 and T24''(1) = 24^2 (24^2 - 1) / 3.
    tt = fit(
        lambda p: math.cos(24 * math.acos(np.clip(p[0], -1, 1))) * p[1],
        [[-1, 1], [-1, 1]],
        [25, 2],
    )
    actual = tt.eval_multi([1, 1], [[1, 0], [2, 0], [2, 1]])
    assert actual == pytest.approx([576, 110400, 110400], rel=1e-9)


@pytest.mark.parametrize("width", [1e-6, 1e6])
def test_derivatives_follow_domain_scale(width):
    # f = (x/w)^2 (y/w)^2, so the (2, 2) derivative is 4 / w^4.
    tt = fit(lambda p: (p[0] / width) ** 2 * (p[1] / width) ** 2, [[0, width]] * 2, [4, 4])
    actual = tt.eval_multi([0.4 * width, 0.9 * width], [[2, 2]])[0]
    assert actual * width**4 == pytest.approx(4, rel=1e-9)


def test_one_node_dimension_has_zero_derivative():
    tt = fit(lambda p: p[1], [[-1, 1], [-1, 1]], [1, 3])
    assert tt.eval_multi([0.2, 0.5], [[1, 0], [2, 0]]) == [0, 0]


def test_negative_order_is_rejected():
    tt = fit(lambda p: p[0] + p[1], [[-1, 1], [-1, 1]], [3, 3])
    with pytest.raises(ValueError):
        tt.eval_multi([0.2, 0.5], [[-1, 0]])


def test_narrow_domain_derivative_stays_finite():
    # (2 / w)^2 overflows, but f'' = 0.03 / w^2 = 3e306 does not.
    w = 1e-154
    tt = fit(lambda p: 0.015 * (p[0] / w) ** 2 + p[1], [[0, w], [-1, 1]], [4, 3])
    actual = tt.eval_multi([0.4 * w, 0.5], [[2, 0]])[0]
    assert actual / 3e306 == pytest.approx(1, rel=1e-9)


@pytest.mark.parametrize("order", [[0], [0, 0, 0], [0, 0, 1]])
def test_wrong_order_length_is_rejected(order):
    tt = fit(lambda p: p[0] + p[1], [[-1, 1], [-1, 1]], [3, 3])
    with pytest.raises(ValueError, match="num_dimensions=2"):
        tt.eval_multi([0.2, 0.5], [order])


def test_mixed_partials_use_both_domain_scales():
    # For x²y + 3xy² the derivatives are 2x + 6y, 2 and 6.
    fit = ChebyshevTT(
        lambda p: p[0] * p[1] * (p[0] + 3 * p[1]),
        [[-2, 2], [-1, 1]],
        [4, 4],
    )
    fit.build(method="svd", verbose=False)
    dxdy, dxxy, dxyy = fit.eval_multi([0.25, -0.25], [[1, 1], [2, 1], [1, 2]])
    assert [dxdy, dxxy, dxyy] == pytest.approx([-1, 2, 6], abs=1e-12)
