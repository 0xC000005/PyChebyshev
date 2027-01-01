"""Sobol indices."""
from __future__ import annotations

import math

import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSpline,
    ChebyshevTT,
)


@pytest.mark.parametrize("offset", [0.0, 1e8])
def test_symmetric_product_has_only_interaction_energy(offset):
    s = ChebyshevSpline(
        lambda x: offset + x[0] * x[1], [[-1, 1]] * 2, [5, 5], [[0], [0]]
    )
    s.build(verbose=False)
    result = s.sobol_indices()
    assert result["first_order"] == pytest.approx({0: 0, 1: 0}, abs=1e-10)
    assert result["total_order"] == pytest.approx({0: 1, 1: 1}, abs=1e-10)
    # On either half E[X²] = (1/2)² + (1/2)²/2.
    assert result["variance"] == pytest.approx((3 / 8) ** 2, rel=1e-6)


def test_piecewise_step_has_between_piece_variance():
    # P(X > 0.5) = 1/4. Every individual piece has zero variance.
    s = ChebyshevSpline(lambda x: float(x[0] > 0.5), [[-1, 1]], [4], [[0.5]])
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
        lambda x: math.sin(x[0]) + weight * x[1], [[0, 1]] * 2, [8, 8], [[], knots]
    )
    s.build(verbose=False)
    result = s.sobol_indices()
    expected = weight**2 * variance / result["variance"]
    assert result["total_order"][1] == pytest.approx(expected, rel=1e-6, abs=0)
    assert all(result["first_order"][d] <= result["total_order"][d] <= 1 for d in (0, 1))


@pytest.mark.parametrize(
    "constant", [lambda x: 1e8, lambda x: math.sin(3 * x[0]) ** 2 + math.cos(3 * x[0]) ** 2]
)
def test_constant_spline_has_zero_variance(constant):
    s = ChebyshevSpline(constant, [[-1, 1]], [12], [[0.25]])
    s.build(verbose=False)
    assert s.sobol_indices() == {
        "variance": 0,
        "first_order": {0: 0},
        "total_order": {0: 0},
    }


def test_univariate_absolute_value_energy():
    # On both half-intervals |X| has mean 1/2 and variance 1/8.
    spline = ChebyshevSpline(lambda x: abs(x[0]), [[-1, 1]], [[8, 8]], [[0]])
    spline.build(verbose=False)
    result = spline.sobol_indices()
    assert result["variance"] == pytest.approx(1 / 8)
    assert result["first_order"] == result["total_order"] == {0: 1}


@pytest.mark.parametrize("kind", [ChebyshevApproximation, ChebyshevSpline, ChebyshevTT])
def test_probability_variance_on_rectangular_domain(kind):
    # X=3+2cos(U), Y=1+3cos(V), U,V independent uniform angles on [0, pi].
    # Var(X+2Y) = 4/2 + 36/2, regardless of the rectangle's volume.
    options = {"knots": [[], []]} if kind is ChebyshevSpline else {}
    model = kind(lambda x: x[0] + 2 * x[1], [[1, 5], [-2, 4]], [6, 6], **options)
    model.build(verbose=False, **({"method": "svd"} if kind is ChebyshevTT else {}))
    result = model.sobol_indices()
    assert result["variance"] == pytest.approx(20, abs=1e-10)
    assert result["first_order"] == pytest.approx({0: 0.1, 1: 0.9})


def test_tt_variance_survives_constant_shift():
    model = ChebyshevTT(lambda x: 1e8 + x[0], [[-1, 1]] * 2, [6, 6])
    model.build(method="svd", verbose=False)
    result = model.sobol_indices()
    assert result["variance"] == pytest.approx(0.5, abs=1e-6)
    assert result["total_order"][0] == pytest.approx(1)


BOX = [[-1, 1], [0, 3]]


def built(model, **options):
    model.build(verbose=False, **options)
    return model


@pytest.mark.parametrize("value", [0.1, 123.456, 1e6])
@pytest.mark.parametrize("dim", [1, 2])
def test_constant_has_no_sobol_sensitivity(value, dim):
    model = built(ChebyshevApproximation(lambda *_: value, BOX[:dim], [7, 6][:dim]))
    result = model.sobol_indices()
    zeros = dict.fromkeys(range(dim), 0.0)
    assert result == {"first_order": zeros, "total_order": zeros, "variance": 0.0}


@pytest.mark.parametrize("constant", [0.0, 1e4, 1e6, 1e7])
def test_tt_sensitivity_does_not_depend_on_a_large_constant(constant):
    model = ChebyshevTT(
        lambda x: constant + 1e-3 * x[0] + 2e-3 * x[1] * x[2],
        [[-1, 1]] * 3, [7, 7, 7],
    )
    model.build(verbose=False, seed=1)
    result = model.sobol_indices()
    first = [result["first_order"][d] for d in range(3)]
    total = [result["total_order"][d] for d in range(3)]
    assert first == pytest.approx([1 / 3, 0, 0], abs=1e-4)
    assert total == pytest.approx([1 / 3, 2 / 3, 2 / 3], abs=1e-4)
    assert result["variance"] == pytest.approx(1.5e-6, rel=1e-3)


def test_small_signal_on_an_offset_keeps_its_sensitivity():
    model = built(ChebyshevApproximation(lambda x: 1 + 1e-9 * x[0], BOX, [5, 5]))
    assert model.sobol_indices()["first_order"][0] == pytest.approx(1, abs=1e-6)


def _t2_f_x(x):
    return x[0]


def _t2_f_xy(x):
    return x[0] + x[1]


def _t2_f_xy_product(x):
    return x[0] * x[1]


class TestSobolIndicesInstance:
    def test_approximation_univariate_linear(self):
        cheb = ChebyshevApproximation(_t2_f_x, [[-1, 1]], [8])
        cheb.build(verbose=False)
        result = cheb.sobol_indices()
        assert result["first_order"][0] == pytest.approx(1.0, abs=1e-6)
        assert result["total_order"][0] == pytest.approx(1.0, abs=1e-6)
        assert result["variance"] > 0

    def test_approximation_2d_additive(self):
        cheb = ChebyshevApproximation(_t2_f_xy, [[-1, 1], [-1, 1]], [8, 8])
        cheb.build(verbose=False)
        result = cheb.sobol_indices()
        assert result["first_order"][0] == pytest.approx(0.5, abs=1e-3)
        assert result["first_order"][1] == pytest.approx(0.5, abs=1e-3)

    def test_approximation_2d_product(self):
        cheb = ChebyshevApproximation(_t2_f_xy_product, [[-1, 1], [-1, 1]], [8, 8])
        cheb.build(verbose=False)
        result = cheb.sobol_indices()
        # f(x,y) = x*y → only c[1,1] is nonzero; pure interaction
        assert result["first_order"][0] == pytest.approx(0.0, abs=1e-3)
        assert result["total_order"][0] == pytest.approx(1.0, abs=1e-3)

    def test_returns_dict_with_keys(self):
        cheb = ChebyshevApproximation(_t2_f_x, [[-1, 1]], [4])
        cheb.build(verbose=False)
        result = cheb.sobol_indices()
        assert {"first_order", "total_order", "variance"} <= result.keys()

    def test_total_order_geq_first_order(self):
        cheb = ChebyshevApproximation(
            lambda x: math.sin(x[0]) + x[0] * x[1] + math.cos(x[1]),
            [[-1, 1], [-1, 1]], [10, 10],
        )
        cheb.build(verbose=False)
        result = cheb.sobol_indices()
        for d in range(2):
            assert result["total_order"][d] >= result["first_order"][d] - 1e-10

    def test_spline_sobol_returns_dict(self):
        spl = ChebyshevSpline(
            lambda x: abs(x[0]), [[-1, 1]], knots=[[0.0]], n_nodes=[8],
        )
        spl.build(verbose=False)
        result = spl.sobol_indices()
        assert "first_order" in result
        assert result["first_order"][0] == pytest.approx(1.0, abs=1e-3)

    def test_sobol_with_constant_and_linear_modes(self):
        """f(x,y) = x + y + xy should give first ≈ (0.4, 0.4), total ≈ (0.6, 0.6).

        Regression test for the v0.20 DCT convention bug — fails with
        norm='ortho' + post-hoc c_0 halving (returns ~0.333 and ~0.667).
        """
        def f(x):
            return x[0] + x[1] + x[0] * x[1]

        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [10, 10])
        cheb.build(verbose=False)
        result = cheb.sobol_indices()
        assert result["first_order"][0] == pytest.approx(0.4, abs=1e-3)
        assert result["first_order"][1] == pytest.approx(0.4, abs=1e-3)
        assert result["total_order"][0] == pytest.approx(0.6, abs=1e-3)
        assert result["total_order"][1] == pytest.approx(0.6, abs=1e-3)

    def test_sobol_with_three_term_function(self):
        """f(x,y) = sin(x) + cos(y) + x*y — non-trivial mix of all three modes.

        Verifies first_order[0] ≈ 0.584 (the bug returned 0.424).
        """
        def f(x):
            return math.sin(x[0]) + math.cos(x[1]) + x[0] * x[1]

        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [12, 12])
        cheb.build(verbose=False)
        result = cheb.sobol_indices()
        # first_order[0] should be ~0.584 under canonical convention;
        # the buggy norm='ortho' path returns ~0.424 (27% error)
        assert result["first_order"][0] == pytest.approx(0.584, abs=0.05)


class TestTTSobolParity:
    """v0.21.1: ChebyshevTT.sobol_indices must match
    ChebyshevApproximation.sobol_indices on the same function."""

    def test_separable_2d(self):
        def f(x):
            return x[0] + x[1]

        cheb = ChebyshevApproximation(f, [(-1, 1), (-1, 1)], [7, 7])
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[7, 7])
        cheb.build(verbose=False)
        tt.build(verbose=False)
        cheb_idx = cheb.sobol_indices()
        tt_idx = tt.sobol_indices()
        for key in ["first_order", "total_order"]:
            for d in cheb_idx[key]:
                assert abs(cheb_idx[key][d] - tt_idx[key][d]) < 1e-9

    def test_quadratic_3d(self):
        def f(x):
            return x[0] ** 2 + 0.5 * x[1] ** 2 + 0.25 * x[2] ** 2

        cheb = ChebyshevApproximation(f, [(-1, 1)] * 3, [10, 10, 10])
        tt = ChebyshevTT(f, domain=[(-1, 1)] * 3, n_nodes=[10, 10, 10])
        cheb.build(verbose=False)
        tt.build(verbose=False)
        cheb_idx = cheb.sobol_indices()
        tt_idx = tt.sobol_indices()
        for key in ["first_order", "total_order"]:
            for d in cheb_idx[key]:
                assert abs(cheb_idx[key][d] - tt_idx[key][d]) < 1e-7

    def test_user_frame_after_reorder(self):
        """sobol_indices keys must be user-frame, even after reorder."""
        def f(x):
            return x[0] + 0.01 * x[1] + 0.01 * x[2]

        tt = ChebyshevTT(f, domain=[(-1, 1)] * 3, n_nodes=[8, 8, 8])
        tt.build(verbose=False)
        tt_reordered = tt.reorder([2, 0, 1])
        idx = tt_reordered.sobol_indices()
        # Dim 0 (user-frame) should still dominate
        assert idx["first_order"][0] > 0.99
        assert idx["first_order"][1] < 0.01
        assert idx["first_order"][2] < 0.01

    def test_before_build_raises(self):
        def f(x):
            return x[0]

        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[5])
        with pytest.raises(RuntimeError, match="build"):
            tt.sobol_indices()

    def test_non_uniform_domain_after_reorder(self):
        """Cross-validate TT sobol against Approximation under non-uniform
        per-dim domains AND non-identity _dim_order — the configuration that
        v0.21.0 cluster bugs hid behind uniform-domain test coverage."""
        def f(x): return (x[0] - 0.2) ** 2 + 0.5 * (x[1] / 2.0) ** 2 + 0.25 * (x[2] / 3.0) ** 2
        cheb = ChebyshevApproximation(f, [(-1, 1), (-2, 2), (-3, 3)], [10, 10, 10])
        tt = ChebyshevTT(
            f, domain=[(-1, 1), (-2, 2), (-3, 3)], n_nodes=[10, 10, 10],
        )
        cheb.build(verbose=False)
        tt.build(verbose=False)
        tt_reordered = tt.reorder([2, 0, 1])
        # Reference (canonical Approximation)
        ref = cheb.sobol_indices()
        # Reordered TT — keys must still be in user frame
        idx = tt_reordered.sobol_indices()
        for key in ["first_order", "total_order"]:
            for d in ref[key]:
                assert abs(ref[key][d] - idx[key][d]) < 1e-7, (
                    f"{key}[{d}]: cheb={ref[key][d]}, tt_reordered={idx[key][d]}"
                )
