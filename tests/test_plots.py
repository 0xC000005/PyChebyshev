"""Plots."""
from __future__ import annotations

import math

import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)


def _t6_f_sin(x):
    return math.sin(x[0])


def _t6_f_x(x):
    return x[0]


class TestPlotConvergence:
    @pytest.fixture
    def matplotlib_or_skip(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            return matplotlib
        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_returns_axes(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t6_f_sin, [[-1, 1]], [8])
        cheb.build(verbose=False)
        ax = cheb.plot_convergence(target_error=1e-6, max_n=20)
        assert list(ax.lines[0].get_xdata()) == [4, 8, 16]
        assert ax is not None

    def test_requires_function(self, matplotlib_or_skip):
        ref = ChebyshevApproximation(_t6_f_x, [[-1, 1]], [4])
        ref.build(verbose=False)
        function_less = ChebyshevApproximation.from_values(
            ref.tensor_values, [[-1, 1]]
        )
        with pytest.raises(RuntimeError, match="function"):
            function_less.plot_convergence()

    def test_target_error_line_drawn(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t6_f_sin, [[-1, 1]], [8])
        cheb.build(verbose=False)
        ax = cheb.plot_convergence(target_error=1e-6, max_n=12)
        # Verify horizontal line was drawn (axhline adds a Line2D to ax.lines)
        assert any(
            line.get_linestyle() == "--" for line in ax.lines
        )

    def test_max_n_caps_iterations(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t6_f_sin, [[-1, 1]], [4])
        cheb.build(verbose=False)
        ax = cheb.plot_convergence(max_n=8)
        # Plot should have a single line; xdata should not exceed max_n
        line = ax.lines[0]
        assert max(line.get_xdata()) <= 8


def _t7_f_1d(x):
    return math.sin(x[0])


def _t7_f_2d(x):
    return math.sin(x[0]) + math.cos(x[1])


def _t7_f_3d(x):
    return x[0] + x[1] + x[2]


class TestPlot1D:
    @pytest.fixture
    def matplotlib_or_skip(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            return matplotlib
        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_plot_1d_approximation(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t7_f_1d, [[-1, 1]], [8])
        cheb.build(verbose=False)
        ax = cheb.plot_1d()
        assert ax is not None

    def test_plot_1d_spline(self, matplotlib_or_skip):
        spl = ChebyshevSpline(_t7_f_1d, [[-1, 1]], knots=[[0.0]], n_nodes=[6])
        spl.build(verbose=False)
        ax = spl.plot_1d()
        assert ax is not None

    def test_plot_1d_slider_with_fixed(self, matplotlib_or_skip):
        slider = ChebyshevSlider(
            _t7_f_2d, [[-1, 1], [-1, 1]], [6, 6],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        ax = slider.plot_1d(fixed={1: 0.5})
        assert ax is not None

    def test_plot_1d_tt_with_fixed(self, matplotlib_or_skip):
        tt = ChebyshevTT(_t7_f_2d, [[-1, 1], [-1, 1]], [6, 6])
        tt.build(verbose=False)
        ax = tt.plot_1d(fixed={1: 0.5})
        assert ax is not None

    def test_plot_1d_too_many_free_dims_raises(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t7_f_2d, [[-1, 1], [-1, 1]], [4, 4])
        cheb.build(verbose=False)
        with pytest.raises(ValueError, match="1 free"):
            cheb.plot_1d()

    def test_plot_1d_n_points_kwarg(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t7_f_1d, [[-1, 1]], [8])
        cheb.build(verbose=False)
        ax = cheb.plot_1d(n_points=50)
        # Verify the line has 50 points
        assert len(ax.lines[0].get_xdata()) == 50


class TestPlot2DSurface:
    @pytest.fixture
    def matplotlib_or_skip(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            return matplotlib
        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_plot_2d_surface_approximation(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t7_f_2d, [[-1, 1], [-1, 1]], [8, 8])
        cheb.build(verbose=False)
        ax = cheb.plot_2d_surface(n_points=20)
        assert ax is not None

    def test_plot_2d_surface_requires_2_free_dims(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t7_f_1d, [[-1, 1]], [4])
        cheb.build(verbose=False)
        with pytest.raises(ValueError, match="2 free"):
            cheb.plot_2d_surface()

    def test_plot_2d_surface_with_fixed(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t7_f_3d, [[-1, 1]] * 3, [4, 4, 4])
        cheb.build(verbose=False)
        ax = cheb.plot_2d_surface(fixed={2: 0.5}, n_points=10)
        assert ax is not None

    def test_plot_2d_surface_spline(self, matplotlib_or_skip):
        def f(x):
            return abs(x[0]) + abs(x[1])
        spl = ChebyshevSpline(
            f, [[-1, 1], [-1, 1]],
            knots=[[0.0], [0.0]], n_nodes=[6, 6],
        )
        spl.build(verbose=False)
        ax = spl.plot_2d_surface(n_points=15)
        assert ax is not None

    def test_plot_2d_surface_slider(self, matplotlib_or_skip):
        def f(x):
            return math.sin(x[0]) + math.cos(x[1])
        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [6, 6],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        ax = slider.plot_2d_surface(n_points=15)
        assert ax is not None

    def test_plot_2d_surface_tt(self, matplotlib_or_skip):
        def f(x):
            return x[0] * x[1]
        tt = ChebyshevTT(f, [[-1, 1], [-1, 1]], [6, 6])
        tt.build(verbose=False)
        ax = tt.plot_2d_surface(n_points=15)
        assert ax is not None


class TestPlot2DContour:
    @pytest.fixture
    def matplotlib_or_skip(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            return matplotlib
        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_plot_2d_contour_approximation(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t7_f_2d, [[-1, 1], [-1, 1]], [8, 8])
        cheb.build(verbose=False)
        ax = cheb.plot_2d_contour(n_points=20, n_levels=10)
        assert ax is not None

    def test_plot_2d_contour_opens_no_extra_figure(self, matplotlib_or_skip):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        cheb = ChebyshevApproximation(_t7_f_2d, [[-1, 1], [-1, 1]], [4, 4])
        cheb.build(verbose=False)
        before = plt.get_fignums()
        figure = Figure()
        cheb.plot_2d_contour(ax=figure.subplots(), n_points=5)
        assert plt.get_fignums() == before
        assert len(figure.axes) == 2  # the plot and its colour bar

    def test_plot_2d_contour_n_levels_kwarg(self, matplotlib_or_skip):
        cheb = ChebyshevApproximation(_t7_f_2d, [[-1, 1], [-1, 1]], [8, 8])
        cheb.build(verbose=False)
        ax = cheb.plot_2d_contour(n_points=15, n_levels=5)
        assert ax is not None

    def test_plot_2d_contour_spline(self, matplotlib_or_skip):
        def f(x):
            return abs(x[0]) + abs(x[1])
        spl = ChebyshevSpline(
            f, [[-1, 1], [-1, 1]],
            knots=[[0.0], [0.0]], n_nodes=[6, 6],
        )
        spl.build(verbose=False)
        ax = spl.plot_2d_contour(n_points=15, n_levels=10)
        assert ax is not None

    def test_plot_2d_contour_slider(self, matplotlib_or_skip):
        def f(x):
            return math.sin(x[0]) + math.cos(x[1])
        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [6, 6],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        ax = slider.plot_2d_contour(n_points=15, n_levels=10)
        assert ax is not None

    def test_plot_2d_contour_tt(self, matplotlib_or_skip):
        def f(x):
            return x[0] * x[1]
        tt = ChebyshevTT(f, [[-1, 1], [-1, 1]], [6, 6])
        tt.build(verbose=False)
        ax = tt.plot_2d_contour(n_points=15, n_levels=10)
        assert ax is not None


@pytest.mark.parametrize("max_n, nodes", [(2, 2), (0, 1)])
def test_plot_convergence_stays_below_a_small_max_n(max_n, nodes):
    pytest.importorskip("matplotlib.pyplot").switch_backend("Agg")
    calls = []
    model = ChebyshevApproximation(lambda p: calls.append(1) or p[0], [[0, 1]], [3])
    ax = model.plot_convergence(max_n=max_n)
    assert len(calls) == nodes
    assert list(ax.lines[0].get_xdata()) == [nodes]
