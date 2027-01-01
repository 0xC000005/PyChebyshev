"""Closed-form checks independent of the other implementation."""

import math

import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)


@pytest.mark.parametrize(
    "kind", [ChebyshevApproximation, ChebyshevSpline, ChebyshevSlider, ChebyshevTT]
)
def test_bounds_follow_the_dimension_permutation(kind):
    options = {
        ChebyshevSpline: {"knots": [[0.3], [0.4]]},
        ChebyshevSlider: {"partition": [[0], [1]], "pivot_point": [0.5, 0.5]},
    }
    model = kind(lambda x, _: x[0], 2, [[0, 1]] * 2, [5, 5], **options.get(kind, {}))
    model.build(verbose=False, **({"method": "svd"} if kind is ChebyshevTT else {}))
    # Integral of x over [0,1] x [0,1/2] = (1/2)(1/2).
    for dims, bounds in [([0, 1], [(0, 1), (0, 0.5)]), ([1, 0], [(0, 0.5), (0, 1)])]:
        assert model.integrate(dims, bounds) == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize("offset", [0.0, 1e8])
def test_symmetric_product_has_only_interaction_energy(offset):
    s = ChebyshevSpline(
        lambda x, _: offset + x[0] * x[1], 2, [[-1, 1]] * 2, [5, 5], [[0], [0]]
    )
    s.build(verbose=False)
    result = s.sobol_indices()
    assert result["first_order"] == pytest.approx({0: 0, 1: 0}, abs=1e-10)
    assert result["total_order"] == pytest.approx({0: 1, 1: 1}, abs=1e-10)
    # On either half E[X²] = (1/2)² + (1/2)²/2.
    assert result["variance"] == pytest.approx((3 / 8) ** 2, rel=1e-6)


def test_piecewise_step_has_between_piece_variance():
    # P(X > 0.5) = 1/4. Every individual piece has zero variance.
    s = ChebyshevSpline(lambda x, _: float(x[0] > 0.5), 1, [[-1, 1]], [4], [[0.5]])
    s.build(verbose=False)
    result = s.sobol_indices()
    assert result["variance"] == pytest.approx(3 / 16)
    assert result["first_order"][0] == pytest.approx(1)
    assert result["total_order"][0] == pytest.approx(1)


@pytest.mark.parametrize("weight", [1e-7, 1e-9])
@pytest.mark.parametrize(("knots", "variance"), [([], 1 / 8), ([0.5], 3 / 32)])
def test_weak_input_keeps_its_total_sensitivity(weight, knots, variance):
    # Var(Y) = 1/8 on [0, 1]. With a knot at 1/2 it is 1/32 within and 1/16 between the halves.
    s = ChebyshevSpline(
        lambda x, _: math.sin(x[0]) + weight * x[1], 2, [[0, 1]] * 2, [8, 8], [[], knots]
    )
    s.build(verbose=False)
    result = s.sobol_indices()
    expected = weight**2 * variance / result["variance"]
    assert result["total_order"][1] == pytest.approx(expected, rel=1e-6, abs=0)
    assert all(result["first_order"][d] <= result["total_order"][d] <= 1 for d in (0, 1))


def test_cross_build_survives_unfolding_larger_than_int64():
    # 8^21 columns on the first bond. All unfoldings are rank one.
    tt = ChebyshevTT(lambda x, _: 1 + x[0], 22, [[-1, 1]] * 22, [8] * 22, max_rank=1)
    tt.build(verbose=False, seed=42)
    assert tt.eval([0.25] * 22) == pytest.approx(1.25, abs=1e-10)
    assert tt.get_num_evaluation_points() == 8**22


def test_spline_gate_with_unequal_pieces_and_node_counts():
    # f = X * I(Y > 1/2), E[X]=0. The gate is open with probability p=1/4.
    # Var(E[f|X])/Var(f) = p²/p, Var(E[f|Y]) = 0.
    s = ChebyshevSpline(
        lambda x, _: x[0] if x[1] > 0.5 else 0.0,
        2,
        [[-1, 1]] * 2,
        [[5], [3, 6]],
        [[], [0.5]],
    )
    s.build(verbose=False)
    result = s.sobol_indices()
    assert result["first_order"] == pytest.approx({0: 0.25, 1: 0}, abs=1e-12)
    assert result["total_order"] == pytest.approx({0: 1, 1: 0.75}, abs=1e-12)


@pytest.mark.parametrize(
    "constant", [lambda x, _: 1e8, lambda x, _: math.sin(3 * x[0]) ** 2 + math.cos(3 * x[0]) ** 2]
)
def test_constant_spline_has_zero_variance(constant):
    s = ChebyshevSpline(constant, 1, [[-1, 1]], [12], [[0.25]])
    s.build(verbose=False)
    assert s.sobol_indices() == {
        "variance": 0,
        "first_order": {0: 0},
        "total_order": {0: 0},
    }


def test_partial_integral_keeps_the_middle_coordinate():
    tt = ChebyshevTT(lambda x, _: x[0] + x[1], 3, [[0, 1]] * 3, [4] * 3)
    tt.build(verbose=False, method="svd")
    result = tt.integrate([2, 0], [(0, 0.5), None])
    assert result.eval([0.3]) == pytest.approx((0.5 + 0.3) / 2, abs=1e-12)


def test_univariate_absolute_value_energy():
    # On both half-intervals |X| has mean 1/2 and variance 1/8.
    spline = ChebyshevSpline(lambda x, _: abs(x[0]), 1, [[-1, 1]], [[8, 8]], [[0]])
    spline.build(verbose=False)
    result = spline.sobol_indices()
    assert result["variance"] == pytest.approx(1 / 8)
    assert result["first_order"] == result["total_order"] == {0: 1}


def test_issue_24_sparse_build_and_dense_limits(monkeypatch):
    tt = ChebyshevTT(
        lambda x, _: sum(x),
        35,
        [[-1, 1]] * 35,
        [7] * 35,
        max_rank=12,
        tolerance=1e-5,
        max_sweeps=1,
    )
    tt.build(verbose=False, seed=42)
    assert tt.get_num_evaluation_points() == 7**35
    assert tt.compression_ratio > 0
    assert tt.eval([0.25] * 35) == pytest.approx(8.75, abs=1e-9)

    # Never allocate the huge tensor, even if the preflight check regresses.
    def unexpected_allocation(*args, **kwargs):
        pytest.fail("Started materializing an unrepresentable grid")

    monkeypatch.setattr(
        "pychebyshev.tensor_train._coeff_core_to_value_core", unexpected_allocation
    )
    monkeypatch.setattr("pychebyshev.tensor_train.np.meshgrid", unexpected_allocation)
    for materialize in (tt.to_dense, tt.get_evaluation_points):
        with pytest.raises(OverflowError, match="grid"):
            materialize()
    with pytest.raises(OverflowError, match="grid"):
        tt.build(method="svd", verbose=False)


def test_duplicate_axes_with_distinct_domains():
    a = ChebyshevApproximation(lambda p, _: sum(p), 2, [[0, 1], [2, 4]], [4, 4])
    a.build(verbose=False)
    axes = [1, 0, 1]
    bounds = [(2, 3), (0, 0.5)]
    assert a.integrate(axes, bounds) == pytest.approx(1.375, abs=1e-12)
    assert axes == [1, 0, 1]
    assert bounds == [(2, 3), (0, 0.5)]
    with pytest.raises(ValueError, match="bounds length"):
        a.integrate(axes, bounds[:1])


def test_slider_reports_exact_full_grid_without_materializing_it(capsys):
    slider = ChebyshevSlider(
        lambda x, _: sum(x),
        22,
        [[-1, 1]] * 22,
        [8] * 22,
        [[d] for d in range(22)],
        [0.0] * 22,
    )
    slider.build(verbose=True)
    assert slider.total_build_evals == 22 * 8
    assert f"{8**22:,} for full tensor" in capsys.readouterr().out
    assert f"{8**22:,} full tensor" in str(slider)


@pytest.mark.parametrize("kind", [ChebyshevApproximation, ChebyshevSpline, ChebyshevTT])
def test_probability_variance_on_rectangular_domain(kind):
    # X=3+2cos(U), Y=1+3cos(V), U,V independent uniform angles on [0, pi].
    # Var(X+2Y) = 4/2 + 36/2, regardless of the rectangle's volume.
    options = {"knots": [[], []]} if kind is ChebyshevSpline else {}
    model = kind(lambda x, _: x[0] + 2 * x[1], 2, [[1, 5], [-2, 4]], [6, 6], **options)
    model.build(verbose=False, **({"method": "svd"} if kind is ChebyshevTT else {}))
    result = model.sobol_indices()
    assert result["variance"] == pytest.approx(20, abs=1e-10)
    assert result["first_order"] == pytest.approx({0: 0.1, 1: 0.9})


def test_tt_variance_survives_constant_shift():
    model = ChebyshevTT(lambda x, _: 1e8 + x[0], 2, [[-1, 1]] * 2, [6, 6])
    model.build(method="svd", verbose=False)
    result = model.sobol_indices()
    assert result["variance"] == pytest.approx(0.5, abs=1e-6)
    assert result["total_order"][0] == pytest.approx(1)


@pytest.mark.parametrize("seed", [0, 1, 96])
def test_cross_preserves_four_independent_polynomial_modes(seed):
    # Any four distinct columns give an invertible Vandermonde system.
    def polynomial(x, _):
        z = x[0] * x[1]
        return 1 + z + z**2 + z**3

    model = ChebyshevTT(polynomial, 2, [[-1, 1]] * 2, [6, 6], max_rank=4)
    model.build(seed=seed, verbose=False)
    for point in [[0.3, -0.4], [-1, 1], [1, 1]]:
        assert model.eval(point) == pytest.approx(polynomial(point, None), abs=1e-11)


@pytest.mark.parametrize("seed", [7, 42, 88])
def test_cross_recovers_missing_direction_in_additive_tensor(seed):
    model = ChebyshevTT(lambda x, _: sum(x), 7, [[-1, 1]] * 7, [3] * 7, max_rank=3)
    model.build(seed=seed, verbose=False)
    point = [0.5, -0.3, 0.1, 0.7, -0.9, 0.2, -0.4]
    assert model.eval(point) == pytest.approx(sum(point), abs=1e-11)


@pytest.mark.parametrize("width", [1e6, 1e-6])
def test_affine_rescaling_preserves_quadratic_and_slope(width):
    a = ChebyshevApproximation(lambda x, _: (x[0] / width)**2, 1, [[0, width]], [64])
    a.build(verbose=False)
    point = [0.3 * width]
    assert a.eval(point, [0]) == pytest.approx(0.09, abs=1e-12)
    assert width * a.eval(point, [1]) == pytest.approx(0.6, abs=1e-9)
