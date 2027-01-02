"""Dense models of a function that returns several numbers.

The expected values are polynomials that the grids hold exactly, and their derivatives
and integrals worked out by hand.
"""

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)

DOMAIN = [[0, 2], [-1, 1]]
NODES = [4, 5]
POINTS = np.array([[0.3, -0.7], [1.0, 0.0], [2.0, 1.0], [0.0, 0.25]])  # y = 0 is a node.


def three(p):
    x, y = p
    return [x**2 * y, 3 * x - y**3, 7.0]


def expected(x, y):
    return np.stack([x**2 * y, 3 * x - y**3, 7 + 0 * x], axis=-1)


@pytest.fixture
def model():
    return ChebyshevApproximation(three, DOMAIN, NODES).build()


def test_the_function_is_called_once_per_node():
    calls = []

    def counted(p):
        calls.append(p)
        return three(p)

    model = ChebyshevApproximation(counted, DOMAIN, NODES).build()
    assert len(calls) == model.n_evaluations == 20


def test_values_and_derivatives(model):
    x, y = POINTS.T
    zero = 0 * x
    dx = np.stack([2 * x * y, 3 + zero, zero], axis=-1)
    dyy = np.stack([zero, -6 * y, zero], axis=-1)
    for order, want in [(None, expected(x, y)), ([1, 0], dx), ([0, 2], dyy)]:
        np.testing.assert_allclose(model.eval_batch(POINTS, order), want, atol=1e-12)
        for point, row in zip(POINTS, want, strict=True):
            np.testing.assert_allclose(model.eval(point, order), row, atol=1e-12)
    both = model.eval_batch(POINTS, [[1, 0], [0, 2]])  # (points, orders, outputs)
    np.testing.assert_allclose(both, np.stack([dx, dyy], axis=1), atol=1e-12)
    value, slope = model.eval_multi(POINTS[0], [[0, 0], [1, 0]])
    np.testing.assert_allclose(value, expected(*POINTS[0]), atol=1e-12)
    np.testing.assert_allclose(slope, dx[0], atol=1e-12)


def test_output_is_an_ordinary_model(model):
    second = model.output(1)
    assert isinstance(second.eval([0.3, -0.7]), float)
    assert second.eval([0.3, -0.7]) == pytest.approx(0.9 + 0.343)
    assert second.roots(0, {1: 0.9}) == pytest.approx([0.243])
    with pytest.raises(IndexError):
        model.output(3)
    with pytest.raises(ValueError, match="single output"):
        second.output(0)


def test_slice_extrude_and_integrate(model):
    assert model.slice(0, 1.5).eval([0.5]) == pytest.approx([1.125, 4.375, 7])
    wider = model.extrude((2, (0, 1), 3))
    assert wider.eval([1.5, 0.5, 0.2]) == pytest.approx([1.125, 4.375, 7])
    # Over x from 0 to 2: 8y/3, 6 - 2y^3, 14. Then over y from -1 to 1: 0, 12, 28.
    assert model.integrate(0).eval([0.5]) == pytest.approx([4 / 3, 5.75, 14])
    assert model.integrate() == pytest.approx([0, 12, 28], abs=1e-12)


def test_arithmetic(model):
    assert (2 * model - model).eval([1.5, 0.5]) == pytest.approx([1.125, 4.375, 7])
    with pytest.raises(ValueError, match="numbers of outputs"):
        model + model.output(0)
    # Without the check, NumPy would pair the outputs of one with the nodes of the other.
    line = ChebyshevApproximation(lambda p: [p[0], 1.0], [[0, 1]], [2]).build()
    with pytest.raises(ValueError, match="numbers of outputs"):
        line += line.output(0)


def test_values_from_elsewhere(model):
    info = ChebyshevApproximation.nodes(DOMAIN, NODES)
    values = expected(*info["full_grid"].T).reshape(*info["shape"], 3)
    deferred = ChebyshevApproximation(None, DOMAIN, NODES, defer_build=True)
    deferred.set_original_function_values(values)
    for other in (ChebyshevApproximation.from_values(values, DOMAIN), deferred):
        assert other.n_nodes == NODES
        assert other.eval([1.5, 0.5]) == pytest.approx([1.125, 4.375, 7])


def test_save(model, tmp_path):
    model.save(tmp_path / "m.pkl")
    loaded = ChebyshevApproximation.load(tmp_path / "m.pkl")
    assert loaded.eval([1.5, 0.5]) == pytest.approx([1.125, 4.375, 7])
    with pytest.raises(ValueError, match="one output"):
        model.save(tmp_path / "m.pcb", format="binary")


def test_automatic_node_counts_serve_the_hardest_output():
    def easy_and_hard(p):
        return np.array([p[0], 1 / (1 + 4 * p[0] ** 2)])

    model = ChebyshevApproximation(easy_and_hard, [[-1, 1]], error_threshold=1e-8).build()
    x = np.linspace(-1, 1, 201)
    want = np.stack([x, 1 / (1 + 4 * x**2)], axis=-1)
    assert np.abs(model.eval_batch(x) - want).max() < 1e-8


def test_workers():
    model = ChebyshevApproximation(three, DOMAIN, NODES, n_workers=2).build()
    assert model.eval([1.5, 0.5]) == pytest.approx([1.125, 4.375, 7])


def test_the_model_keeps_its_own_values():
    buffer = np.zeros(2)

    def reuses_its_array(p):
        buffer[:] = p[0], 2 * p[0]
        return buffer

    model = ChebyshevApproximation(reuses_its_array, [[-1, 1]], [3]).build()
    model.eval([0.0])[:] = 99  # 0 is a node.
    assert model.eval([0.0]) == pytest.approx([0, 0])
    assert model.eval([0.5]) == pytest.approx([0.5, 1.0])


def test_bad_returns():
    with pytest.raises(ValueError, match="non-finite value"):
        ChebyshevApproximation(lambda p: [1.0, np.nan], [[0, 1]], [3]).build()
    with pytest.raises(ValueError, match="flat array"):
        ChebyshevApproximation(lambda p: np.ones((2, 2)), [[0, 1]], [3]).build()


@pytest.mark.parametrize("method", ["roots", "minimize", "maximize", "sobol_indices",
                                    "plot_2d_surface", "plot_2d_contour"])
def test_methods_that_need_one_output(model, method):
    with pytest.raises(ValueError, match="one output"):
        getattr(model, method)()


def test_splines_refuse_several_outputs():
    with pytest.raises(ValueError, match="one output"):
        ChebyshevSpline(lambda p: [p[0], 1.0], [[-1, 1]], [3], [[0.0]]).build()
    with pytest.raises(ValueError, match="one output"):
        ChebyshevSpline.from_values([np.ones((3, 2))] * 2, [[-1, 1]], [[0.0]])


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize("build", [
    lambda f, v: ChebyshevTT(f, DOMAIN, NODES, vectorized=v).build(),
    lambda f, v: ChebyshevTT(f, DOMAIN, NODES, vectorized=v).build(method="svd"),
    lambda f, v: ChebyshevSlider(f, DOMAIN, NODES, [[0], [1]], [1, 0], vectorized=v).build(),
    lambda f, v: ChebyshevSpline.auto_knots(f, DOMAIN, vectorized=v),
], ids=["cross", "svd", "slider", "auto_knots"])
def test_other_builds_refuse_several_outputs(build, vectorized):
    def two(p):
        return np.stack([p.T[0], p.T[1]], axis=1) if vectorized else [p[0], p[1]]

    with pytest.raises(ValueError, match="one number per point here, got an array of length 2"):
        build(two, vectorized)
