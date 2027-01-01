"""Descriptors, limits and other properties."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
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


def _build_tt_3d():
    tt = ChebyshevTT(_f3d, [(-1, 1)] * 3, [7, 7, 7], tolerance=1e-6, max_rank=8)
    tt.build(verbose=False)
    return tt


class TestDescriptor:
    """descriptor across all four classes."""

    @pytest.mark.parametrize("builder", [
        _build_approx_3d, _build_spline_2d, _build_slider_3d, _build_tt_3d,
    ])
    def test_default_is_empty_string(self, builder):
        obj = builder()
        assert obj.descriptor == ""

    @pytest.mark.parametrize("builder", [
        _build_approx_3d, _build_spline_2d, _build_slider_3d, _build_tt_3d,
    ])
    def test_set_get_round_trip(self, builder):
        obj = builder()
        obj.descriptor = "vega-rates-curve-A"
        assert obj.descriptor == "vega-rates-curve-A"

    @pytest.mark.parametrize("builder", [
        _build_approx_3d, _build_spline_2d, _build_slider_3d, _build_tt_3d,
    ])
    def test_pickle_round_trip_preserves(self, builder, tmp_path):
        obj = builder()
        obj.descriptor = "label-X"
        path = tmp_path / "obj.pkl"
        obj.save(str(path))
        restored = type(obj).load(str(path))
        assert restored.descriptor == "label-X"

    @pytest.mark.parametrize("builder", [_build_approx_3d, _build_spline_2d])
    def test_binary_save_load_resets_descriptor(self, builder, tmp_path):
        obj = builder()
        obj.descriptor = "label-X"
        path = tmp_path / "obj.pcb"
        obj.save(str(path), format="binary")
        restored = type(obj).load(str(path))
        assert restored.descriptor == ""

    @pytest.mark.parametrize("builder", [
        _build_approx_3d, _build_spline_2d, _build_slider_3d, _build_tt_3d,
    ])
    def test_descriptor_mutable_after_build(self, builder):
        obj = builder()
        obj.descriptor = "first"
        obj.descriptor = "second"
        assert obj.descriptor == "second"


class TestIsConstructionFinished:
    """built across classes and construction paths."""

    def test_false_after_bare_init_approx(self):
        cheb = ChebyshevApproximation(_f3d, [(-1, 1)] * 3, [9, 9, 9])
        assert cheb.built is False

    def test_true_after_build_all_classes(self):
        for builder in (_build_approx_3d, _build_spline_2d,
                        _build_slider_3d, _build_tt_3d):
            obj = builder()
            assert obj.built is True

    def test_true_after_from_values_approx(self):
        nodes = ChebyshevApproximation.nodes([(-1, 1)] * 3, [9, 9, 9])
        nodes_per_dim = nodes["nodes_per_dim"]
        values = np.zeros((9, 9, 9))
        for idx in np.ndindex(9, 9, 9):
            point = [nodes_per_dim[d][idx[d]] for d in range(3)]
            values[idx] = _f3d(point)
        cheb2 = ChebyshevApproximation.from_values(
            values, [(-1, 1)] * 3
        )
        assert cheb2.built is True

    def test_true_after_algebra(self):
        a = _build_approx_3d()
        b = _build_approx_3d()
        c = a + b
        assert c.built is True


class TestGetConstructorType:
    """get_constructor_type() returns the class name string."""

    def test_approx(self):
        assert _build_approx_3d().get_constructor_type() == "ChebyshevApproximation"

    def test_spline(self):
        assert _build_spline_2d().get_constructor_type() == "ChebyshevSpline"

    def test_slider(self):
        assert _build_slider_3d().get_constructor_type() == "ChebyshevSlider"

    def test_tt(self):
        assert _build_tt_3d().get_constructor_type() == "ChebyshevTT"


class TestGetUsedNs:
    """n_nodes and get_used_ns() hold the resolved per-dim node count."""

    def test_approx_flat(self):
        cheb = _build_approx_3d()
        assert cheb.n_nodes == [9, 9, 9]

    def test_approx_auto_n_resolved_post_build(self):
        cheb = ChebyshevApproximation(
            _f3d, [(-1, 1)] * 3, error_threshold=1e-6, max_n=64,
        )
        assert any(n is None for n in cheb.n_nodes)  # pre-build
        cheb.build(verbose=False)
        used = cheb.n_nodes
        assert all(isinstance(n, int) for n in used)

    def test_spline_preserves_nested(self):
        # Use nested n_nodes (one piece per dim) to exercise the nested path.
        spl = ChebyshevSpline(_f2d, [(-1, 1), (-1, 1)], [[7], [7]], [[], []])
        spl.build(verbose=False)
        used = spl.get_used_ns()
        assert used[0] == [7]  # nested for dim 0 (one piece)
        assert used[1] == [7]  # also nested

    @pytest.mark.parametrize("n_nodes", [None, [None, 3], [[None, None], [3]]])
    def test_automatic_spline_reports_every_piece(self, n_nodes):
        spl = ChebyshevSpline(
            lambda x: (x[0] if x[0] < 0 else math.sin(9 * x[0])) + x[1],
            [[-1, 1]] * 2, n_nodes, [[0.0], []], error_threshold=1e-8,
        )
        before = spl.get_used_ns()
        assert None in before or [None, None] in before
        spl.build(verbose=False)
        assert spl.get_used_ns() == [[3, 3], [24, 3]]
        assert "Nodes:       [3-24, 3] per piece" in str(spl)

    def test_slider_flat(self):
        sld = _build_slider_3d()
        assert sld.n_nodes == [7, 7, 7]

    def test_tt_flat(self):
        tt = _build_tt_3d()
        assert tt.n_nodes == [7, 7, 7]


class TestFactoryPathResets:
    """Factory-path operations (extrude, slice, algebra) reset v0.15 metadata.

    Derived interpolants start fresh — they don't inherit descriptor
    or the derivative_id registry from the source. This is by design: derived objects
    are mathematically a new function (algebra) or new domain (extrude/slice), and
    inheriting metadata could mislead users about provenance.
    """

    def test_algebra_resets_descriptor(self):
        a = _build_approx_3d()
        a.descriptor = "source"
        b = _build_approx_3d()
        result = a + b
        assert result.descriptor == ""

    def test_algebra_resets_derivative_id_registry(self):
        a = _build_approx_3d()
        a.get_derivative_id([1, 0, 0])  # register an id
        a.get_derivative_id([0, 1, 0])
        b = _build_approx_3d()
        result = a + b
        # Result starts fresh — first call should return 0, not inherit
        assert result.get_derivative_id([1, 0, 0]) == 0

    def test_extrude_resets_metadata_approx(self):
        cheb = _build_approx_3d()
        cheb.descriptor = "source"
        cheb.get_derivative_id([1, 0, 0])
        ext = cheb.extrude((3, (-1.0, 1.0), 5))
        assert ext.descriptor == ""
        assert ext.get_derivative_id([1, 0, 0, 0]) == 0  # fresh registry

    def test_slice_resets_metadata_approx(self):
        cheb = _build_approx_3d()
        cheb.descriptor = "source"
        cheb.get_derivative_id([1, 0, 0])
        sl = cheb.slice((0, 0.3))
        assert sl.descriptor == ""
        assert sl.get_derivative_id([1, 0]) == 0  # fresh registry, lower dim


class TestGetMaxDerivativeOrder:
    def test_approximation_returns_default(self, cheb_sin_3d):
        assert cheb_sin_3d.max_derivative_order == 2

    def test_approximation_returns_custom(self):
        def f(x):
            return x[0] ** 4

        cheb = ChebyshevApproximation(f, [[-1, 1]], [8], max_derivative_order=4)
        cheb.build(verbose=False)
        assert cheb.max_derivative_order == 4

    def test_spline_returns_value(self, spline_abs_1d):
        assert spline_abs_1d.max_derivative_order == 2

    def test_slider_returns_value(self):
        def f(x):
            return math.sin(x[0]) + math.sin(x[1])

        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [8, 8], partition=[[0], [1]],
            pivot_point=[0.0, 0.0], max_derivative_order=3,
        )
        slider.build(verbose=False)
        assert slider.max_derivative_order == 3

    def test_tt_returns_value(self, tt_sin_3d):
        assert tt_sin_3d.max_derivative_order == 2

    def test_tt_returns_custom(self):
        def f(x):
            return math.sin(x[0]) + math.cos(x[1])

        tt = ChebyshevTT(
            f, [[-1, 1], [-1, 1]], [8, 8], max_derivative_order=4,
        )
        tt.build(verbose=False)
        assert tt.max_derivative_order == 4

    def test_tt_max_derivative_order_survives_pickle(self, tmp_path):
        def f(x):
            return math.sin(x[0])

        tt = ChebyshevTT(
            f, [[-1, 1]], [8], max_derivative_order=3,
        )
        tt.build(verbose=False)
        path = tmp_path / "tt.pkl"
        tt.save(str(path))
        loaded = ChebyshevTT.load(str(path))
        assert loaded.max_derivative_order == 3


class TestGetErrorThreshold:
    def test_approximation_with_threshold(self):
        def f(x):
            return math.sin(x[0])

        cheb = ChebyshevApproximation(f, [[-1, 1]], error_threshold=1e-6)
        cheb.build(verbose=False)
        assert cheb.error_threshold == 1e-6

    def test_approximation_without_threshold(self, cheb_sin_3d):
        assert cheb_sin_3d.error_threshold is None

    def test_spline_with_threshold(self):
        def f(x):
            return abs(x[0])

        spl = ChebyshevSpline(
            f, [[-1, 1]], knots=[[0.0]], error_threshold=1e-5,
        )
        spl.build(verbose=False)
        assert spl.error_threshold == 1e-5

    def test_spline_without_threshold(self, spline_abs_1d):
        assert spline_abs_1d.error_threshold is None


class TestGetSpecialPoints:
    def test_approximation_no_special_points(self, cheb_sin_3d):
        assert cheb_sin_3d.get_special_points() is None

    def test_approximation_all_empty_special_points(self):
        def f(x):
            return math.sin(x[0]) + math.sin(x[1])

        cheb = ChebyshevApproximation(
            f, [[-1, 1], [-1, 1]], [8, 8], special_points=[[], []],
        )
        cheb.build(verbose=False)
        # All-empty: __new__ does NOT dispatch to Spline; we keep an Approximation
        assert isinstance(cheb, ChebyshevApproximation)
        assert cheb.get_special_points() == [[], []]

    def test_spline_returns_knots_per_dim(self, spline_abs_1d):
        # spline_abs_1d is built with knots=[[0.0]]
        sp = spline_abs_1d.get_special_points()
        assert sp == [[0.0]]

    def test_approximation_dispatches_to_spline_when_kink_declared(self):
        def f(x):
            return abs(x[0])

        # __new__ dispatch route: special_points with any non-empty list →
        # returns a ChebyshevSpline.
        # n_nodes must be nested when special_points is non-empty (per v0.12 API).
        obj = ChebyshevApproximation(
            f, [[-1, 1]], [[8, 8]], special_points=[[0.0]],
        )
        assert isinstance(obj, ChebyshevSpline)
        assert obj.get_special_points() == [[0.0]]

    def test_round_trip_pickle(self, spline_abs_1d, tmp_path):
        path = tmp_path / "spl.pkl"
        spline_abs_1d.save(str(path))
        loaded = ChebyshevSpline.load(str(path))
        assert loaded.get_special_points() == spline_abs_1d.get_special_points()

    def test_round_trip_pcb(self, spline_abs_1d, tmp_path):
        path = tmp_path / "spl.pcb"
        spline_abs_1d.save(str(path), format="binary")
        loaded = ChebyshevSpline.load(str(path))
        assert loaded.get_special_points() == spline_abs_1d.get_special_points()


class TestIsDimensionalityAllowed:
    @pytest.mark.parametrize("cls", [
        ChebyshevApproximation, ChebyshevSpline, ChebyshevSlider, ChebyshevTT,
    ])
    def test_positive_dim_allowed(self, cls):
        assert cls.is_dimensionality_allowed(1) is True
        assert cls.is_dimensionality_allowed(2) is True
        assert cls.is_dimensionality_allowed(10) is True

    @pytest.mark.parametrize("cls", [
        ChebyshevApproximation, ChebyshevSpline, ChebyshevSlider, ChebyshevTT,
    ])
    def test_zero_or_negative_disallowed(self, cls):
        assert cls.is_dimensionality_allowed(0) is False
        assert cls.is_dimensionality_allowed(-1) is False

    @pytest.mark.parametrize("cls", [
        ChebyshevApproximation, ChebyshevSpline, ChebyshevSlider, ChebyshevTT,
    ])
    def test_callable_without_instance(self, cls):
        # Static method: callable on the class itself
        assert callable(cls.is_dimensionality_allowed)
        # Type signature
        result = cls.is_dimensionality_allowed(3)
        assert isinstance(result, bool)
