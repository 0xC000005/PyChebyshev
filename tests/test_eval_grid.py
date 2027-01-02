"""Ladders. The expected values are polynomials and their derivatives worked out by hand."""

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)

DOMAIN = [[0, 2], [-1, 1], [1, 3]]
NODES = [4, 5, 3]
AXES = [[2.0, 0.3], [-0.7, 0.0, 1.0, 0.2], [2.5]]  # Unsorted. y = 0 is a node.
MODELS = [
    lambda f: ChebyshevApproximation(f, DOMAIN, NODES),
    lambda f: ChebyshevSpline(f, DOMAIN, NODES, [[1.0], [], []]),
    lambda f: ChebyshevTT(f, DOMAIN, NODES, max_rank=4),
    lambda f: ChebyshevSlider(f, DOMAIN, NODES, [[0, 1], [2]], [1, 0, 2]),
]
KINDS = ["dense", "spline", "train", "slider"]


def f(p):
    x, y, z = p
    return x**2 * y**3 + z**2  # A slider with groups (x, y) and z holds this exactly.


@pytest.mark.parametrize("make", MODELS, ids=KINDS)
def test_every_combination_for_values_and_derivatives(make):
    model = make(f).build()
    x, y, z = np.meshgrid(*AXES, indexing="ij")
    for order, want in [
        (None, x**2 * y**3 + z**2),
        ([1, 0, 0], 2 * x * y**3),
        ([1, 2, 0], 12 * x * y),
        ([0, 0, 1], 2 * z),
    ]:
        got = model.eval_grid(AXES, order)
        assert got.shape == (2, 4, 1)
        np.testing.assert_allclose(got, want, atol=1e-10)
    vega = model.get_derivative_id([0, 1, 0])
    np.testing.assert_allclose(
        model.eval_grid(AXES, derivative_id=vega), 3 * x**2 * y**2, atol=1e-10
    )


def test_several_outputs_come_last():
    model = ChebyshevApproximation(lambda p: [f(p), p[1]], DOMAIN, NODES).build()
    x, y, z = np.meshgrid(*AXES, indexing="ij")
    want = np.stack([x**2 * y**3 + z**2, y], axis=-1)
    np.testing.assert_allclose(model.eval_grid(AXES), want, atol=1e-12)


def test_the_result_is_not_the_stored_values():
    model = ChebyshevApproximation(lambda p: p[0], [[0, 1]], [3]).build()
    model.eval_grid(model.node_arrays)[:] = 9
    assert model.eval([0.25]) == pytest.approx(0.25)


@pytest.mark.parametrize("axes, message", [
    (AXES[:2], "axes has 2 entries"),
    ([[0.5], [1.5], [2]], r"axes\[1\] must be a flat list of numbers in \[-1.0, 1.0\]"),
    ([[0.5], [0.5], 2], r"axes\[2\] must be a flat list"),
    ([[0.5], [np.nan], [2]], r"axes\[1\]"),
])
def test_wrong_axes_are_errors(axes, message):
    model = ChebyshevApproximation(f, DOMAIN, NODES).build()
    with pytest.raises(ValueError, match=message):
        model.eval_grid(axes)
