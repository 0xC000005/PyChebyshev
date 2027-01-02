"""Tests for ChebyshevSlider (Sliding Technique)."""

import math
import pathlib

import numpy as np
import pytest
from conftest import _bs_call_price, sin_sum_3d

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevTT,
)

# ---------------------------------------------------------------------------
# Test functions
# ---------------------------------------------------------------------------

def coupled_2d_plus_1d(x):
    """x0^3 * x1^2 + x2  —  coupling only within (x0, x1)."""
    return x[0] ** 3 * x[1] ** 2 + x[2]


def polynomial_5d(x):
    """Sum of squares: x0^2 + x1^2 + x2^2 + x3^2 + x4^2."""
    return sum(xi ** 2 for xi in x)


# ---------------------------------------------------------------------------
# Additively separable function (should be near-exact)
# ---------------------------------------------------------------------------

class TestAdditivelySeparable:
    """sin(x0) + sin(x1) + sin(x2) with partition [[0],[1],[2]]."""

    @pytest.fixture
    def slider_sin_3d(self):
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1], [-1, 1], [1, 3]],
            [12, 10, 10],
            partition=[[0], [1], [2]],
            pivot_point=[0.0, 0.0, 2.0],
        )
        slider.build(verbose=False)
        return slider

    def test_function_value(self, slider_sin_3d):
        pt = [0.5, -0.3, 1.7]
        expected = math.sin(0.5) + math.sin(-0.3) + math.sin(1.7)
        result = slider_sin_3d.eval(pt, [0, 0, 0])
        assert abs(result - expected) < 1e-9

    def test_first_derivative_dim0(self, slider_sin_3d):
        pt = [0.5, -0.3, 1.7]
        expected = math.cos(0.5)  # d/dx0 of sin(x0)
        result = slider_sin_3d.eval(pt, [1, 0, 0])
        assert abs(result - expected) < 1e-8

    def test_first_derivative_dim2(self, slider_sin_3d):
        pt = [0.5, -0.3, 1.7]
        expected = math.cos(1.7)  # d/dx2 of sin(x2)
        result = slider_sin_3d.eval(pt, [0, 0, 1])
        assert abs(result - expected) < 1e-6

    def test_second_derivative(self, slider_sin_3d):
        pt = [0.5, -0.3, 1.7]
        expected = -math.sin(0.5)  # d^2/dx0^2 of sin(x0)
        result = slider_sin_3d.eval(pt, [2, 0, 0])
        assert abs(result - expected) < 1e-6

    def test_build_evals_is_sum(self, slider_sin_3d):
        # For partition [[0],[1],[2]] with n_nodes [12,10,10]:
        # total = 12 + 10 + 10 = 32, NOT 12*10*10 = 1200
        assert slider_sin_3d.total_build_evals == 12 + 10 + 10


# ---------------------------------------------------------------------------
# Partially coupled function (exact when coupling is within one slide)
# ---------------------------------------------------------------------------

class TestPartiallyCoupled:
    """x0^3 * x1^2 + x2 with partition [[0,1],[2]]."""

    @pytest.fixture
    def slider_coupled(self):
        slider = ChebyshevSlider(
            coupled_2d_plus_1d, [[-2, 2], [-2, 2], [-2, 2]],
            [12, 12, 8],
            partition=[[0, 1], [2]],
            pivot_point=[0.0, 0.0, 0.0],
        )
        slider.build(verbose=False)
        return slider

    def test_function_value(self, slider_coupled):
        pt = [1.0, 0.5, -1.0]
        expected = 1.0 ** 3 * 0.5 ** 2 + (-1.0)  # 0.25 - 1.0 = -0.75
        result = slider_coupled.eval(pt, [0, 0, 0])
        assert abs(result - expected) < 1e-8

    def test_derivative_x0(self, slider_coupled):
        """d/dx0 of x0^3*x1^2 + x2 = 3*x0^2*x1^2."""
        pt = [1.0, 0.5, -1.0]
        expected = 3.0 * 1.0 ** 2 * 0.5 ** 2  # 0.75
        result = slider_coupled.eval(pt, [1, 0, 0])
        assert abs(result - expected) < 1e-6

    def test_derivative_x2(self, slider_coupled):
        """d/dx2 of x0^3*x1^2 + x2 = 1."""
        pt = [1.0, 0.5, -1.0]
        result = slider_coupled.eval(pt, [0, 0, 1])
        assert abs(result - 1.0) < 1e-8

    def test_build_evals(self, slider_coupled):
        # partition [[0,1],[2]] with n_nodes [12,12,8]: total = 12*12 + 8 = 152
        assert slider_coupled.total_build_evals == 12 * 12 + 8


# ---------------------------------------------------------------------------
# 5D additively separable polynomial
# ---------------------------------------------------------------------------

class TestHighDimensional:
    """5D sum-of-squares with partition [[0],[1],[2],[3],[4]]."""

    @pytest.fixture
    def slider_5d(self):
        slider = ChebyshevSlider(
            polynomial_5d, [[-1, 1]] * 5,
            [6] * 5,
            partition=[[0], [1], [2], [3], [4]],
            pivot_point=[0.0] * 5,
        )
        slider.build(verbose=False)
        return slider

    def test_function_value(self, slider_5d):
        pt = [0.5, -0.3, 0.7, -0.1, 0.9]
        expected = sum(xi ** 2 for xi in pt)
        result = slider_5d.eval(pt, [0, 0, 0, 0, 0])
        assert abs(result - expected) < 1e-10

    def test_derivative(self, slider_5d):
        pt = [0.5, -0.3, 0.7, -0.1, 0.9]
        # d/dx3 of (x3^2) = 2*x3 = -0.2
        result = slider_5d.eval(pt, [0, 0, 0, 1, 0])
        assert abs(result - (-0.2)) < 1e-8

    def test_build_evals(self, slider_5d):
        # 5 slides of 6 nodes each: 5 * 6 = 30, NOT 6^5 = 7776
        assert slider_5d.total_build_evals == 30

    def test_eval_multi(self, slider_5d):
        pt = [0.5, -0.3, 0.7, -0.1, 0.9]
        derivs = [
            [0, 0, 0, 0, 0],  # value
            [1, 0, 0, 0, 0],  # d/dx0
            [0, 0, 0, 0, 1],  # d/dx4
        ]
        results = slider_5d.eval_multi(pt, derivs)
        expected_val = sum(xi ** 2 for xi in pt)
        assert abs(results[0] - expected_val) < 1e-10
        assert abs(results[1] - 2 * 0.5) < 1e-8  # 2*x0 = 1.0
        assert abs(results[2] - 2 * 0.9) < 1e-8  # 2*x4 = 1.8


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestCrossGroupDerivatives:
    """Cross-group mixed partials should return 0."""

    @pytest.fixture
    def slider_3d(self):
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1], [-1, 1], [1, 3]],
            [10, 10, 10],
            partition=[[0], [1], [2]],
            pivot_point=[0.0, 0.0, 2.0],
        )
        slider.build(verbose=False)
        return slider

    def test_cross_group_mixed_partial_is_zero(self, slider_3d):
        """d^2f/dx0*dx1 = 0 when x0 and x1 are in different slides."""
        pt = [0.5, -0.3, 1.7]
        result = slider_3d.eval(pt, [1, 1, 0])
        assert result == 0.0

    def test_cross_group_three_way_is_zero(self, slider_3d):
        """d^3f/dx0*dx1*dx2 = 0 when all dims in separate slides."""
        pt = [0.5, -0.3, 1.7]
        result = slider_3d.eval(pt, [1, 1, 1])
        assert result == 0.0


class TestMultiDimSlideDerivative:
    """Derivatives within a multi-dimensional slide group."""

    @pytest.fixture
    def slider_grouped(self):
        slider = ChebyshevSlider(
            coupled_2d_plus_1d, [[-2, 2], [-2, 2], [-2, 2]],
            [12, 12, 8],
            partition=[[0, 1], [2]],
            pivot_point=[0.0, 0.0, 0.0],
        )
        slider.build(verbose=False)
        return slider

    def test_mixed_partial_within_group(self, slider_grouped):
        """d^2f/dx0*dx1 of x0^3*x1^2 = 6*x0^2*x1, within slide [0,1]."""
        pt = [1.0, 0.5, -1.0]
        expected = 6.0 * 1.0 ** 2 * 0.5  # 3.0
        result = slider_grouped.eval(pt, [1, 1, 0])
        assert abs(result - expected) < 1e-4

    def test_cross_group_mixed_partial_grouped(self, slider_grouped):
        """d^2f/dx0*dx2 = 0 when x0 in [0,1] and x2 in [2]."""
        pt = [1.0, 0.5, -1.0]
        result = slider_grouped.eval(pt, [1, 0, 1])
        assert result == 0.0


class TestValidation:
    def test_invalid_partition_missing_dim(self):
        with pytest.raises(ValueError, match="Partition must cover"):
            ChebyshevSlider(
                sin_sum_3d, [[-1, 1]] * 3,
                [5] * 3,
                partition=[[0], [1]],  # missing dim 2
                pivot_point=[0.0] * 3,
            )

    def test_invalid_partition_duplicate_dim(self):
        with pytest.raises(ValueError, match="Partition must cover"):
            ChebyshevSlider(
                sin_sum_3d, [[-1, 1]] * 3,
                [5] * 3,
                partition=[[0, 1], [1, 2]],  # dim 1 appears twice
                pivot_point=[0.0] * 3,
            )

    def test_eval_before_build(self):
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1]] * 3,
            [5] * 3,
            partition=[[0], [1], [2]],
            pivot_point=[0.0] * 3,
        )
        with pytest.raises(RuntimeError, match="build"):
            slider.eval([0.5, 0.5, 0.5], [0, 0, 0])


# ---------------------------------------------------------------------------
# Black-Scholes sliding (demonstrates limitation for coupled functions)
# ---------------------------------------------------------------------------

class TestBlackScholesSliding:
    """BS 3D with partition [[0],[1],[2]] — shows cross-coupling error."""

    @pytest.fixture
    def slider_bs_3d(self):
        K, r, q = 100.0, 0.05, 0.02

        def bs(x):
            return _bs_call_price(S=x[0], K=K, T=x[1], r=r, sigma=x[2], q=q)

        slider = ChebyshevSlider(
            bs, [[50, 150], [0.1, 2.0], [0.1, 0.5]],
            [15, 12, 10],
            partition=[[0], [1], [2]],
            pivot_point=[100.0, 1.0, 0.3],
        )
        slider.build(verbose=False)
        return slider

    def test_at_pivot_near_exact(self, slider_bs_3d):
        """At the pivot point, the slider should be very close to exact.

        Small residual comes from Chebyshev interpolation error of each
        slide at the pivot coordinates (pivot may not be a Chebyshev node).
        """
        pivot = [100.0, 1.0, 0.3]
        expected = _bs_call_price(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.3, q=0.02)
        result = slider_bs_3d.eval(pivot, [0, 0, 0])
        assert abs(result - expected) < 1e-3

    def test_away_from_pivot_has_error(self, slider_bs_3d):
        """Away from pivot, sliding has error due to cross-coupling."""
        pt = [110.0, 0.5, 0.2]
        expected = _bs_call_price(S=110.0, K=100.0, T=0.5, r=0.05, sigma=0.2, q=0.02)
        result = slider_bs_3d.eval(pt, [0, 0, 0])
        # Error exists but should be within ~50% for this separable approximation
        rel_error = abs(result - expected) / abs(expected)
        assert rel_error < 1.0  # loose bound; sliding isn't great for BS


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

class TestSliderSerialization:
    """Tests for save/load round-trip on ChebyshevSlider."""

    TEST_POINTS = (
        [0.5, -0.3, 1.7],
        [-0.8, 0.6, 2.5],
        [0.0, 0.0, 2.0],
        [0.9, -0.9, 1.1],
        [-0.3, 0.7, 2.9],
    )

    @pytest.fixture
    def slider_sin_3d(self):
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1], [-1, 1], [1, 3]],
            [12, 10, 10],
            partition=[[0], [1], [2]],
            pivot_point=[0.0, 0.0, 2.0],
        )
        slider.build(verbose=False)
        return slider

    def test_save_load_roundtrip(self, slider_sin_3d, tmp_path):
        path = tmp_path / "slider.pkl"
        slider_sin_3d.save(path)
        loaded = ChebyshevSlider.load(path)

        for pt in self.TEST_POINTS:
            orig = slider_sin_3d.eval(pt, [0, 0, 0])
            rest = loaded.eval(pt, [0, 0, 0])
            np.testing.assert_allclose(rest, orig, atol=0, rtol=0)

    def test_derivative_after_load(self, slider_sin_3d, tmp_path):
        path = tmp_path / "slider.pkl"
        slider_sin_3d.save(path)
        loaded = ChebyshevSlider.load(path)

        for pt in self.TEST_POINTS:
            # Test first derivative w.r.t. dim 0
            orig = slider_sin_3d.eval(pt, [1, 0, 0])
            rest = loaded.eval(pt, [1, 0, 0])
            np.testing.assert_allclose(rest, orig, atol=0, rtol=0)

    def test_function_is_none_after_load(self, slider_sin_3d, tmp_path):
        path = tmp_path / "slider.pkl"
        slider_sin_3d.save(path)
        loaded = ChebyshevSlider.load(path)

        assert loaded.function is None
        for slide in loaded.slides:
            assert slide.function is None

    def test_slider_internal_state(self, slider_sin_3d, tmp_path):
        path = tmp_path / "slider.pkl"
        slider_sin_3d.save(path)
        loaded = ChebyshevSlider.load(path)

        assert loaded._dim_to_slide == slider_sin_3d._dim_to_slide
        assert loaded.pivot_value == slider_sin_3d.pivot_value
        assert loaded.partition == slider_sin_3d.partition
        assert loaded.pivot_point == slider_sin_3d.pivot_point
        assert loaded.built is True

    def test_save_before_build_raises(self, tmp_path):
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1]] * 3,
            [5] * 3,
            partition=[[0], [1], [2]],
            pivot_point=[0.0] * 3,
        )
        with pytest.raises(RuntimeError, match="unbuilt"):
            slider.save(tmp_path / "fail.pkl")

    def test_pathlib_path(self, slider_sin_3d, tmp_path):
        path = pathlib.Path(tmp_path) / "slider.pkl"
        slider_sin_3d.save(path)
        loaded = ChebyshevSlider.load(path)
        pt = [0.5, -0.3, 1.7]
        orig = slider_sin_3d.eval(pt, [0, 0, 0])
        rest = loaded.eval(pt, [0, 0, 0])
        np.testing.assert_allclose(rest, orig, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Repr / Str
# ---------------------------------------------------------------------------

class TestSliderRepr:
    @pytest.fixture
    def slider_built(self):
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1], [-1, 1], [1, 3]],
            [12, 10, 10],
            partition=[[0], [1], [2]],
            pivot_point=[0.0, 0.0, 2.0],
        )
        slider.build(verbose=False)
        return slider

    def test_repr_unbuilt(self):
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1]] * 3,
            [11, 11, 11],
            partition=[[0], [1], [2]],
            pivot_point=[0.0] * 3,
        )
        r = repr(slider)
        assert "built=False" in r
        assert "dims=3" in r
        assert "slides=3" in r
        assert "partition=" in r

    def test_repr_built(self, slider_built):
        r = repr(slider_built)
        assert "built=True" in r
        assert "dims=3" in r

    def test_str_unbuilt(self):
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1], [-1, 1], [1, 3]],
            [11, 11, 11],
            partition=[[0], [1], [2]],
            pivot_point=[0.0, 0.0, 2.0],
        )
        s = str(slider)
        assert "not built" in s
        assert "Partition:" in s
        assert "Pivot:" in s
        assert "Nodes:" in s
        assert "Domain:" in s
        assert "Slides:" not in s  # no slide details when unbuilt

    def test_str_built(self, slider_built):
        s = str(slider_built)
        assert "built" in s
        assert "Partition:" in s
        assert "Pivot:" in s
        assert "Slides:" in s
        assert "[0] dims" in s


# ---------------------------------------------------------------------------
# Error estimation
# ---------------------------------------------------------------------------

class TestSliderErrorEstimation:
    def test_slider_error_estimate_separable(self):
        """Separable sin sum with partition [[0],[1],[2]] should have tiny error."""
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1], [-1, 1], [-1, 1]],
            [12, 12, 12],
            partition=[[0], [1], [2]],
            pivot_point=[0.0, 0.0, 0.0],
        )
        slider.build(verbose=False)
        est = slider.error_estimate()
        assert est > 0
        assert est < 1e-7

    def test_slider_error_estimate_coupled(self):
        """Coupled polynomial with appropriate partition should have small error."""
        slider = ChebyshevSlider(
            coupled_2d_plus_1d, [[-1, 1], [-1, 1], [-1, 1]],
            [12, 12, 6],
            partition=[[0, 1], [2]],
            pivot_point=[0.0, 0.0, 0.0],
        )
        slider.build(verbose=False)
        est = slider.error_estimate()
        assert est > 0
        assert est < 1e-3

    def test_slider_error_estimate_equals_slide_sum(self):
        """Slider error_estimate() should equal sum of individual slide estimates."""
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1], [-1, 1], [-1, 1]],
            [12, 12, 12],
            partition=[[0], [1], [2]],
            pivot_point=[0.0, 0.0, 0.0],
        )
        slider.build(verbose=False)

        manual_sum = sum(slide.error_estimate() for slide in slider.slides)
        assert slider.error_estimate() == manual_sum

    def test_slider_error_estimate_not_built(self):
        """error_estimate() should raise RuntimeError if not built."""
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1]] * 3,
            [5] * 3,
            partition=[[0], [1], [2]],
            pivot_point=[0.0] * 3,
        )
        with pytest.raises(RuntimeError, match="build"):
            slider.error_estimate()


# ---------------------------------------------------------------------------
# Additional coverage tests
# ---------------------------------------------------------------------------


class TestCoverageGaps:
    def test_verbose_build(self, capsys):
        """Build with verbose=True should print progress messages."""
        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1]] * 3,
            [5] * 3,
            partition=[[0], [1], [2]],
            pivot_point=[0.0] * 3,
        )
        slider.build(verbose=True)
        captured = capsys.readouterr()
        assert "Building" in captured.out
        assert "Slide" in captured.out
        assert "Build complete" in captured.out

    def test_load_wrong_type_raises(self, tmp_path):
        """Loading a non-ChebyshevSlider object should raise TypeError."""
        import pickle

        path = tmp_path / "not_slider.pkl"
        with open(path, "wb") as fh:
            pickle.dump({"not": "a slider"}, fh)
        with pytest.raises(TypeError, match="ChebyshevSlider"):
            ChebyshevSlider.load(path)

    def test_version_mismatch_warning(self):
        """Loading with version mismatch should emit a warning."""
        import warnings

        slider = ChebyshevSlider(
            sin_sum_3d, [[-1, 1]] * 3,
            [5] * 3,
            partition=[[0], [1], [2]],
            pivot_point=[0.0] * 3,
        )
        slider.build(verbose=False)

        state = slider.__getstate__()
        state["_pychebyshev_version"] = "0.0.0-fake"

        obj = object.__new__(ChebyshevSlider)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            obj.__setstate__(state)
            assert len(w) == 1
            assert "0.0.0-fake" in str(w[0].message)

    def test_high_dim_str_truncation(self):
        """__str__() for 7D+ should truncate nodes, domain, pivot, partition."""
        def f(x):
            return sum(x)

        slider = ChebyshevSlider(
            f, [[-1, 1]] * 8,
            [3] * 8,
            partition=[[0], [1], [2], [3], [4], [5], [6], [7]],
            pivot_point=[0.0] * 8,
        )
        s = str(slider)
        assert "...]" in s
        assert "..." in s


def test_issue_24_sparse_build_and_dense_limits(monkeypatch):
    tt = ChebyshevTT(
        lambda x: sum(x),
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


def test_slider_reports_exact_full_grid_without_materializing_it(capsys):
    slider = ChebyshevSlider(
        lambda x: sum(x),
        [[-1, 1]] * 22,
        [8] * 22,
        [[d] for d in range(22)],
        [0.0] * 22,
    )
    slider.build(verbose=True)
    assert slider.total_build_evals == 22 * 8
    assert f"{8**22:,} for full tensor" in capsys.readouterr().out
    assert f"{8**22:,} full tensor" in str(slider)


def coupled(x):
    return math.exp(-(x[0] * x[1] + x[1] * x[2] + x[2] * x[3] + x[0] * x[3]))


def test_large_grid_count_does_not_overflow():
    model = ChebyshevApproximation(coupled, [[-1, 1]] * 4, [65536] * 4)
    assert model.get_num_evaluation_points() == 2**64


@pytest.mark.parametrize("pivot", [5, math.nan])
def test_slider_pivot_must_be_inside_the_domain(pivot):
    with pytest.raises(ValueError, match="pivot_point"):
        ChebyshevSlider(sum, [[0, 1]] * 2, [4, 4], [[0], [1]], [0.5, pivot])


def test_one_group_keeps_small_values_next_to_a_large_pivot():
    # The middle node is 0, where the function is 1. At the pivot it is 1e16.
    def f(x):
        return 1 + 1e16 * x[0] ** 2

    slider = ChebyshevSlider(f, [[-1, 1]], [3], [[0]], [1.0]).build()
    assert slider.eval([0.0]) == 1
    assert slider.eval_batch([[0.0]]) == [1]
