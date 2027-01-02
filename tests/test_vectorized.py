"""Functions that take many points at once. Expected values come from formulas."""
import math
from collections import Counter

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)

# Every axis has another range and another role, so swapped columns give wrong values.
DOMAIN = [[0, 1], [2, 5], [-4, -1]]
POINT = [0.3, 4.1, -2.2]


class Recorder:
    """Keeps every array that the build sent."""

    def __init__(self, function):
        self.function = function
        self.batches = []

    def __call__(self, points):
        assert isinstance(points, np.ndarray) and points.ndim == 2
        self.batches.append(points.copy())
        return self.function(points)

    @property
    def sizes(self):
        return [len(batch) for batch in self.batches]


def cubic(x):
    return x[:, 0] ** 2 * x[:, 1] + 3 * x[:, 1] * x[:, 2] - x[:, 2] ** 3


CUBIC = 0.3**2 * 4.1 + 3 * 4.1 * -2.2 + 2.2**3
CUBIC_D1 = 0.3**2 + 3 * -2.2


def test_dense_grid_is_one_call():
    f = Recorder(cubic)
    model = ChebyshevApproximation(f, DOMAIN, [3, 4, 5], vectorized=True).build()
    assert f.sizes == [60] and model.n_evaluations == 60
    assert model.eval(POINT) == pytest.approx(CUBIC, rel=1e-12)
    assert model.eval(POINT, [0, 1, 0]) == pytest.approx(CUBIC_D1, rel=1e-11)


def test_spline_makes_one_call_per_piece():
    def kinked(x):
        return np.abs(x[:, 1] - 3) * x[:, 0] + x[:, 2]

    for cls, knots in ((ChebyshevSpline, "knots"), (ChebyshevApproximation, "special_points")):
        f = Recorder(kinked)
        model = cls(
            f, DOMAIN, [[3], [3, 4], [3]], **{knots: [[], [3.0], []]}, vectorized=True
        ).build()
        assert isinstance(model, ChebyshevSpline)
        assert f.sizes == [27, 36]
        assert model.eval(POINT) == pytest.approx(1.1 * 0.3 - 2.2, rel=1e-12)


def test_slider_makes_one_call_per_slide():
    def additive(x):
        return x[:, 0] * x[:, 2] ** 2 + 7 * x[:, 1]

    f = Recorder(additive)
    model = ChebyshevSlider(
        f, DOMAIN, [3, 4, 5], [[2, 0], [1]], [0.5, 3, -2], vectorized=True
    ).build()
    assert f.sizes == [1, 15, 4]
    assert model.eval(POINT) == pytest.approx(0.3 * 2.2**2 + 7 * 4.1, rel=1e-12)


@pytest.mark.parametrize("method", ["cross", "svd"])
def test_tensor_train(method):
    f = Recorder(cubic)
    model = ChebyshevTT(f, DOMAIN, [5, 6, 7], vectorized=True).build(method=method)
    assert model.eval(POINT) == pytest.approx(CUBIC, rel=1e-10)
    seen = Counter(map(tuple, np.vstack(f.batches).tolist()))
    assert set(seen.values()) == {1}, "a point was sent twice"
    assert model.total_build_evals == len(seen)
    assert len(f.batches) == 1 if method == "svd" else len(f.batches) < len(seen) / 5


def test_auto_order_sends_columns_in_the_callers_order():
    def paired(x):
        return np.exp(x[:, 0] * x[:, 2]) + np.exp(x[:, 1] * x[:, 3] / 10)

    domain = [[0, 1], [2, 5], [-1, 0], [5, 7]]
    f = Recorder(paired)
    model = ChebyshevTT.with_auto_order(f, domain, [9] * 4, vectorized=True)
    assert model.dim_order != [0, 1, 2, 3]
    sent = np.vstack(f.batches)
    assert all((lo < column).all() and (column < hi).all()
               for column, (lo, hi) in zip(sent.T, domain, strict=True))
    expected = math.exp(0.3 * -0.6) + math.exp(4.1 * 5.5 / 10)
    assert model.eval([0.3, 4.1, -0.6, 5.5]) == pytest.approx(expected, rel=1e-6)


def test_function_may_change_its_input():
    def overwrites(x):
        x[:, 0] = np.exp(x[:, 0])
        return x[:, 0] + x[:, 1]

    domain, named = [[-1, 1]] * 2, np.array([[0.9, 0.5]])
    dense = ChebyshevApproximation(overwrites, domain, error_threshold=1e-6, vectorized=True)
    tt = ChebyshevTT(overwrites, domain, [12, 3], vectorized=True)
    for model in (dense, tt):
        model.build(check_points=named)
        assert model.eval([0.9, 0.5]) == pytest.approx(math.exp(0.9) + 0.5, abs=1e-6)
    assert max(dense.n_nodes) < 64  # A wrong check would grow the grid to its limit.
    assert named.tolist() == [[0.9, 0.5]]


def test_automatic_sizes():
    def smooth(x):
        return np.exp(x[:, 0]) * np.sin(x[:, 1]) + x[:, 2]

    f = Recorder(smooth)
    model = ChebyshevApproximation(f, DOMAIN, error_threshold=1e-8, vectorized=True).build()
    assert sum(f.sizes) == model.n_evaluations
    assert len(f.batches) < model.n_evaluations / 5
    expected = math.exp(0.3) * math.sin(4.1) - 2.2
    assert model.eval(POINT) == pytest.approx(expected, abs=1e-7)


def test_named_points_are_one_call():
    def peak(x):
        return np.exp(-0.3 * x[:, 0]) + 5 * np.exp(-5000 * (x[:, 0] - 0.44) ** 2)

    named = [[0.44], [0.1], [-0.6]]
    f = Recorder(peak)
    model = ChebyshevApproximation(
        f, [[-1, 1]], error_threshold=1e-5, max_n=1024, vectorized=True
    ).build(check_points=named)
    assert sum(f.sizes) == model.n_evaluations
    assert f.batches[-1][-3:].tolist() == named
    assert model.eval([0.44]) == pytest.approx(math.exp(-0.132) + 5, abs=1e-5)


@pytest.mark.parametrize("method", ["cross", "svd"])
def test_tensor_train_named_points_are_one_call(method):
    named = [POINT, [0.9, 2.5, -3.7]]
    f = Recorder(cubic)
    model = ChebyshevTT(f, DOMAIN, [5, 6, 7], vectorized=True).build(
        method=method, check_points=named
    )
    assert [batch.tolist() for batch in f.batches].count(named) == 1
    assert sum(f.sizes) == model.total_build_evals
    assert model.eval(POINT) == pytest.approx(CUBIC, rel=1e-10)
    ordered = ChebyshevTT.with_auto_order(
        cubic, DOMAIN, [5, 6, 7], vectorized=True, check_points=named
    )
    assert ordered.eval(POINT) == pytest.approx(CUBIC, rel=1e-10)


def test_auto_knots():
    model = ChebyshevSpline.auto_knots(
        lambda x: np.abs(x[:, 0] - 0.37) + x[:, 1] ** 2, [[0, 1], [2, 5]], vectorized=True
    )
    assert model.knots[0] == pytest.approx([0.37], abs=1e-6) and model.knots[1] == []
    assert model.eval([0.9, 3]) == pytest.approx(0.53 + 9, abs=1e-6)


@pytest.mark.parametrize("wrong", [
    lambda x: 1.0,                 # one number
    lambda x: np.sin(x[0]),        # written for one point
    lambda x: x[:, :, None],       # too many axes
])
def test_wrong_result_shape(wrong):
    with pytest.raises(ValueError, match="one result per row, 60 for points"):
        ChebyshevApproximation(wrong, DOMAIN, [3, 4, 5], vectorized=True).build()


def test_several_outputs():
    def two(x):
        return np.stack([cubic(x), x[:, 2]], axis=1)

    f = Recorder(two)
    model = ChebyshevApproximation(f, DOMAIN, [3, 4, 5], vectorized=True).build()
    assert f.sizes == [60]
    assert model.eval(POINT) == pytest.approx([CUBIC, -2.2], rel=1e-12)
    automatic = ChebyshevApproximation(two, DOMAIN, error_threshold=1e-8, vectorized=True).build()
    assert automatic.eval(POINT) == pytest.approx([CUBIC, -2.2], rel=1e-9)
    with pytest.raises(ValueError, match=r"non-finite value \(nan\) at \[0\.5, "):
        ChebyshevApproximation(
            lambda x: np.where(x == 0.5, np.nan, x), DOMAIN, [3, 4, 5], vectorized=True
        ).build()


def test_non_finite_value_names_its_point():
    def hole(x):
        return np.where(x[:, 1] > 3.5, np.nan, 1.0)

    with pytest.raises(ValueError, match=r"non-finite value \(nan\) at \[0\.5, 4\.\d+, -2\.0\]"):
        ChebyshevSlider(
            hole, DOMAIN, [3, 2, 3], [[0], [1], [2]], [0.5, 3, -2], vectorized=True
        ).build()


@pytest.mark.parametrize("cls", [ChebyshevApproximation, ChebyshevSpline])
def test_workers_are_refused(cls):
    with pytest.raises(ValueError, match="n_workers"):
        cls(cubic, DOMAIN, [3, 4, 5], n_workers=2, vectorized=True)


def test_function_may_reuse_its_output_array():
    buffer = np.empty(4)

    def absolute(x):
        return np.abs(x[:, 0], out=buffer)

    model = ChebyshevSpline(absolute, [[-1, 3]], [4], [[0.0]], vectorized=True).build()
    assert model.eval([-0.5]) == pytest.approx(0.5) and model.eval([2]) == pytest.approx(2)
