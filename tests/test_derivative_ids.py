"""Derivative IDs."""
from __future__ import annotations

import math

import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
)


def _f3d(point):
    """3-D smooth function for unit tests; ignores data unless asked."""
    x, y, z = point
    return math.sin(x) + math.cos(y) * z


def _f2d(point):
    x, y = point
    return math.sin(x) + math.cos(y)


def _build_approx_3d():
    cheb = ChebyshevApproximation(_f3d, [(-1, 1)] * 3, [9, 9, 9])
    cheb.build(verbose=False)
    return cheb


def _build_spline_2d():
    spl = ChebyshevSpline(_f2d, [(-1, 1), (-1, 1)], [7, 7], [[0.0], []])
    spl.build(verbose=False)
    return spl


def _build_slider_3d():
    sld = ChebyshevSlider(
        _f3d, [(-1, 1)] * 3, [7, 7, 7],
        partition=[[0], [1, 2]], pivot_point=[0.0, 0.0, 0.0],
    )
    sld.build(verbose=False)
    return sld


class TestDerivativeIdApprox:
    """get_derivative_id() registry + eval(derivative_id=...) on ChebyshevApproximation."""

    def test_first_call_returns_zero(self):
        cheb = _build_approx_3d()
        assert cheb.get_derivative_id([0, 0, 0]) == 0

    def test_sequential_ids(self):
        cheb = _build_approx_3d()
        a = cheb.get_derivative_id([0, 0, 0])
        b = cheb.get_derivative_id([1, 0, 0])
        c = cheb.get_derivative_id([0, 1, 0])
        assert (a, b, c) == (0, 1, 2)

    def test_same_orders_returns_same_id(self):
        cheb = _build_approx_3d()
        first = cheb.get_derivative_id([1, 0, 0])
        second = cheb.get_derivative_id([1, 0, 0])
        assert first == second

    def test_eval_via_id_matches_eval_via_orders(self):
        cheb = _build_approx_3d()
        orders = [1, 0, 0]
        d_id = cheb.get_derivative_id(orders)
        point = [0.3, -0.2, 0.5]
        a = cheb.eval(point, derivative_order=orders)
        b = cheb.eval(point, derivative_id=d_id)
        assert a == b

    def test_eval_both_kwargs_raises(self):
        cheb = _build_approx_3d()
        d_id = cheb.get_derivative_id([0, 0, 0])
        with pytest.raises(ValueError, match="not both"):
            cheb.eval([0.0, 0.0, 0.0], derivative_order=[0, 0, 0], derivative_id=d_id)

    def test_eval_unknown_id_raises(self):
        cheb = _build_approx_3d()
        with pytest.raises(KeyError, match="unknown derivative_id"):
            cheb.eval([0.0, 0.0, 0.0], derivative_id=999)

    def test_pickle_preserves_registry(self, tmp_path):
        cheb = _build_approx_3d()
        d_id = cheb.get_derivative_id([1, 0, 0])
        path = tmp_path / "cheb.pkl"
        cheb.save(str(path))
        restored = ChebyshevApproximation.load(str(path))
        assert restored.get_derivative_id([1, 0, 0]) == d_id
        a = restored.eval([0.1, 0.2, 0.3], derivative_id=d_id)
        b = restored.eval([0.1, 0.2, 0.3], derivative_order=[1, 0, 0])
        assert a == b


class TestDerivativeIdSpline:
    """derivative_id registry on ChebyshevSpline."""

    def test_basic_registry(self):
        spl = _build_spline_2d()
        a = spl.get_derivative_id([0, 0])
        b = spl.get_derivative_id([1, 0])
        assert (a, b) == (0, 1)
        assert spl.get_derivative_id([0, 0]) == 0  # stable

    def test_eval_via_id_matches_eval_via_orders(self):
        spl = _build_spline_2d()
        orders = [1, 0]
        d_id = spl.get_derivative_id(orders)
        point = [0.3, -0.2]
        a = spl.eval(point, derivative_order=orders)
        b = spl.eval(point, derivative_id=d_id)
        assert a == b

    def test_eval_unknown_id_raises(self):
        spl = _build_spline_2d()
        with pytest.raises(KeyError, match="unknown derivative_id"):
            spl.eval([0.1, 0.2], derivative_id=999)

    def test_eval_both_kwargs_raises(self):
        spl = _build_spline_2d()
        d_id = spl.get_derivative_id([0, 0])
        with pytest.raises(ValueError, match="not both"):
            spl.eval([0.1, 0.2], derivative_order=[0, 0], derivative_id=d_id)

    def test_pickle_preserves_registry(self, tmp_path):
        spl = _build_spline_2d()
        d_id = spl.get_derivative_id([1, 0])
        path = tmp_path / "spl.pkl"
        spl.save(str(path))
        restored = ChebyshevSpline.load(str(path))
        # Same orders should still map to same id
        assert restored.get_derivative_id([1, 0]) == d_id
        # Eval via id matches eval via orders
        a = restored.eval([0.1, 0.2], derivative_id=d_id)
        b = restored.eval([0.1, 0.2], derivative_order=[1, 0])
        assert a == b


class TestDerivativeIdSlider:
    """derivative_id registry on ChebyshevSlider."""

    def test_basic_registry(self):
        sld = _build_slider_3d()
        a = sld.get_derivative_id([0, 0, 0])
        b = sld.get_derivative_id([1, 0, 0])
        assert (a, b) == (0, 1)
        assert sld.get_derivative_id([0, 0, 0]) == 0

    def test_eval_via_id_matches_eval_via_orders(self):
        sld = _build_slider_3d()
        orders = [1, 0, 0]
        d_id = sld.get_derivative_id(orders)
        point = [0.3, -0.2, 0.5]
        a = sld.eval(point, derivative_order=orders)
        b = sld.eval(point, derivative_id=d_id)
        assert a == b

    def test_eval_unknown_id_raises(self):
        sld = _build_slider_3d()
        with pytest.raises(KeyError, match="unknown derivative_id"):
            sld.eval([0.1, 0.2, 0.3], derivative_id=999)

    def test_eval_both_kwargs_raises(self):
        sld = _build_slider_3d()
        d_id = sld.get_derivative_id([0, 0, 0])
        with pytest.raises(ValueError, match="not both"):
            sld.eval([0.1, 0.2, 0.3], derivative_order=[0, 0, 0], derivative_id=d_id)

    def test_pickle_preserves_registry(self, tmp_path):
        sld = _build_slider_3d()
        d_id = sld.get_derivative_id([1, 0, 0])
        path = tmp_path / "sld.pkl"
        sld.save(str(path))
        restored = ChebyshevSlider.load(str(path))
        assert restored.get_derivative_id([1, 0, 0]) == d_id
        a = restored.eval([0.1, 0.2, 0.3], derivative_id=d_id)
        b = restored.eval([0.1, 0.2, 0.3], derivative_order=[1, 0, 0])
        assert a == b


class TestDerivativeIdValidation:
    """Coverage for get_derivative_id validation paths and the eval xor guard.

    These paths are byte-identical across ChebyshevApproximation, ChebyshevSpline,
    and ChebyshevSlider, so the test parametrizes over the three builders.
    """

    @pytest.mark.parametrize("builder,wrong_length", [
        (_build_approx_3d, [1, 0]),       # 3-D needs len 3, this is len 2
        (_build_spline_2d, [1]),          # 2-D needs len 2, this is len 1
        (_build_slider_3d, [1, 0]),       # 3-D needs len 3, this is len 2
    ])
    def test_get_derivative_id_wrong_length_raises(self, builder, wrong_length):
        obj = builder()
        with pytest.raises(ValueError, match="num_dimensions="):
            obj.get_derivative_id(wrong_length)

    @pytest.mark.parametrize("builder,bad_orders", [
        (_build_approx_3d, [1.0, 0, 0]),
        (_build_spline_2d, ["1", 0]),
        (_build_slider_3d, [1, 0, None]),
    ])
    def test_get_derivative_id_non_int_raises(self, builder, bad_orders):
        obj = builder()
        with pytest.raises(ValueError, match="must be int"):
            obj.get_derivative_id(bad_orders)

    @pytest.mark.parametrize("builder,out_of_range", [
        (_build_approx_3d, [-1, 0, 0]),
        (_build_approx_3d, [99, 0, 0]),     # exceeds max_derivative_order=2
        (_build_spline_2d, [-5, 0]),
        (_build_spline_2d, [0, 99]),
        (_build_slider_3d, [-1, 0, 0]),
        (_build_slider_3d, [99, 0, 0]),
    ])
    def test_get_derivative_id_out_of_range_raises(self, builder, out_of_range):
        obj = builder()
        with pytest.raises(ValueError, match="out of range"):
            obj.get_derivative_id(out_of_range)

    @pytest.mark.parametrize("builder,point", [
        (_build_approx_3d, [0.1, 0.2, 0.3]),
        (_build_spline_2d, [0.1, 0.2]),
        (_build_slider_3d, [0.1, 0.2, 0.3]),
    ])
    def test_eval_negative_derivative_id_raises(self, builder, point):
        """Negative IDs should hit the upper-bound check and raise KeyError."""
        obj = builder()
        with pytest.raises(KeyError, match="unknown derivative_id"):
            obj.eval(point, derivative_id=-1)
