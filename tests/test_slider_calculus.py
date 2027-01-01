"""Integrals, roots and extrema of sliders."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevSlider,
)
from pychebyshev._calculus import _slider_partition_intersect


class TestSliderPartitionIntersect:
    def test_full_intersection_returns_full(self):
        # group [0, 1], integrating dims [0, 1] → "full"
        kind, kept = _slider_partition_intersect(group_dims=[0, 1], integrate_dims=[0, 1])
        assert kind == "full"
        assert kept == []

    def test_no_intersection_returns_none(self):
        # group [2], integrating dims [0, 1] → "none"
        kind, kept = _slider_partition_intersect(group_dims=[2], integrate_dims=[0, 1])
        assert kind == "none"
        assert kept == [2]

    def test_partial_intersection_returns_partial(self):
        # group [0, 1, 2], integrating dims [1] → "partial", kept [0, 2]
        kind, kept = _slider_partition_intersect(group_dims=[0, 1, 2], integrate_dims=[1])
        assert kind == "partial"
        assert kept == [0, 2]

    def test_empty_integrate_dims_returns_none(self):
        kind, kept = _slider_partition_intersect(group_dims=[0, 1], integrate_dims=[])
        assert kind == "none"
        assert kept == [0, 1]

    def test_subset_group_full(self):
        # integrate_dims is a superset; group fully contained → "full"
        kind, kept = _slider_partition_intersect(group_dims=[1], integrate_dims=[0, 1, 2])
        assert kind == "full"
        assert kept == []


class TestSliderFullIntegrate:
    def test_pivot_only_function(self):
        """f(x, y) = constant; integral = constant * vol(D)."""
        def f(x):
            return 5.0

        slider = ChebyshevSlider(
            f, [[0, 2], [0, 3]], [4, 4], partition=[[0], [1]],
            pivot_point=[1.0, 1.5],
        )
        slider.build(verbose=False)
        result = slider.integrate()
        # f = 5 everywhere, so integrate = 5 * 2 * 3 = 30
        assert result == pytest.approx(30.0, abs=1e-10)

    def test_additive_function_sum_of_x(self):
        """f(x, y) = x + y over [-1, 1]^2 → ∫ = 0."""
        def f(x):
            return x[0] + x[1]

        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [8, 8], partition=[[0], [1]],
            pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        result = slider.integrate()
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_separable_function_against_analytical(self):
        """f(x, y) = sin(x) + cos(y) over [-1, 1]^2.
        ∫∫ sin(x) dx dy = 0; ∫∫ cos(y) dx dy = 4 sin(1)."""
        def f(x):
            return math.sin(x[0]) + math.cos(x[1])

        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [10, 10], partition=[[0], [1]],
            pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        result = slider.integrate()
        expected = 4.0 * math.sin(1.0)
        assert result == pytest.approx(expected, abs=1e-6)

    def test_5d_against_nquad(self):
        """5-D additive function vs scipy nquad."""
        from scipy.integrate import nquad

        def f_scalar(x):
            return sum(math.sin(xi) for xi in x)

        domain = [[-1, 1]] * 5
        slider = ChebyshevSlider(
            f_scalar, domain, [8] * 5,
            partition=[[i] for i in range(5)],
            pivot_point=[0.0] * 5,
        )
        slider.build(verbose=False)
        cheb_result = slider.integrate()

        def f_nquad(*args):
            return sum(math.sin(a) for a in args)

        scipy_result, _ = nquad(f_nquad, domain)
        assert cheb_result == pytest.approx(scipy_result, abs=1e-6)


class TestSliderPartialIntegrate:
    def test_returns_slider(self):
        def f(x):
            return math.sin(x[0]) + math.cos(x[1]) + x[2]

        slider = ChebyshevSlider(
            f, [[-1, 1]] * 3, [8, 8, 8],
            partition=[[0], [1], [2]], pivot_point=[0.0] * 3,
        )
        slider.build(verbose=False)
        result = slider.integrate(dims=[1])
        assert isinstance(result, ChebyshevSlider)
        assert result.num_dimensions == 2

    def test_partial_disjoint_slide_passes_through(self):
        """A slide whose group is disjoint from integrate dims must pass through."""
        def f(x):
            return math.sin(x[0]) + x[1] ** 2

        slider = ChebyshevSlider(
            f, [[-1, 1]] * 2, [8, 8],
            partition=[[0], [1]], pivot_point=[0.0] * 2,
        )
        slider.build(verbose=False)
        # Integrate over dim 1; slide 0 (group [0]) is disjoint
        result = slider.integrate(dims=[1])
        # Result should reflect ∫(sin(x) + y^2 - pv) dy + pv*vol(y) for slide 1
        # Specifically: at x=0, ∫_{-1}^{1} (sin(0) + y^2) dy = 0 + 2/3 = 2/3
        np.testing.assert_allclose(result.eval([0.0], [0]), 2.0 / 3.0, atol=1e-3)

    def test_full_partial_consistency(self):
        """integrate() == integrate(dims=[0,1]).integrate()."""
        def f(x):
            return math.sin(x[0]) + math.cos(x[1]) + x[2] ** 2

        slider = ChebyshevSlider(
            f, [[-1, 1]] * 3, [10, 10, 10],
            partition=[[0], [1], [2]], pivot_point=[0.0] * 3,
        )
        slider.build(verbose=False)
        joint = slider.integrate()
        # build a fresh one for chaining
        slider2 = ChebyshevSlider(
            f, [[-1, 1]] * 3, [10, 10, 10],
            partition=[[0], [1], [2]], pivot_point=[0.0] * 3,
        )
        slider2.build(verbose=False)
        step1 = slider2.integrate(dims=[0, 1])  # Slider over original dim 2 only
        step2 = step1.integrate()  # scalar
        assert step2 == pytest.approx(joint, abs=1e-6)

    def test_partial_with_multi_dim_group(self):
        """Multi-dim slide group, partially integrated → exercises the 'partial' classification.

        partition=[[0, 1]] is one 2D slide; integrating dim 0 leaves a 1D slide over dim 1.
        """
        def f(x):
            return math.sin(x[0]) * math.cos(x[1])

        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [10, 10],
            partition=[[0, 1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        result = slider.integrate(dims=[0])
        assert isinstance(result, ChebyshevSlider)
        assert result.num_dimensions == 1

        # ∫_{-1}^{1} sin(x) cos(y) dx = cos(y) * [-cos(x)]_{-1}^{1} = 0
        # So the integrated function should be ≈ 0 for all y
        assert result.eval([0.5], [0]) == pytest.approx(0.0, abs=1e-6)

    def test_partial_with_3d_group_partial_integration(self):
        """3D slide group with one dim integrated → 2D reduced slide.

        partition=[[0, 1, 2]] is a 3D slide; integrate=[1] reduces it to 2D over (0, 2).
        """
        def f(x):
            return math.sin(x[0]) + math.cos(x[1]) + x[2] ** 2

        slider = ChebyshevSlider(
            f, [[-1, 1]] * 3, [8, 8, 8],
            partition=[[0, 1, 2]], pivot_point=[0.0, 0.0, 0.0],
        )
        slider.build(verbose=False)
        result = slider.integrate(dims=[1])
        assert isinstance(result, ChebyshevSlider)
        assert result.num_dimensions == 2

        # ∫_{-1}^{1} (sin(x) + cos(y) + z^2) dy = 2*sin(x) + 2*sin(1) + 2*z^2
        # At x=0, z=0: 0 + 2*sin(1) + 0 ≈ 1.683
        expected = 2.0 * math.sin(1.0)
        assert result.eval([0.0, 0.0], [0, 0]) == pytest.approx(expected, abs=1e-3)

    def test_partial_mixed_classifications(self):
        """Two slides where one undergoes 'partial' and another 'none'.

        partition=[[0, 1], [2]]; integrate=[0] →
        - slide 0 (group [0,1]): "partial" — reduces to 1D over dim 1
        - slide 1 (group [2]): "none" — passes through unchanged
        """
        def f(x):
            return math.sin(x[0]) * math.cos(x[1]) + x[2]

        slider = ChebyshevSlider(
            f, [[-1, 1]] * 3, [8, 8, 8],
            partition=[[0, 1], [2]], pivot_point=[0.0, 0.0, 0.0],
        )
        slider.build(verbose=False)
        result = slider.integrate(dims=[0])
        assert isinstance(result, ChebyshevSlider)
        assert result.num_dimensions == 2

        # ∫_{-1}^{1} (sin(x) cos(y) + z) dx = 0 + 2z = 2z
        # So result(y, z) ≈ 2z for any y
        assert result.eval([0.0, 0.5], [0, 0]) == pytest.approx(1.0, abs=1e-6)
        assert result.eval([0.5, 0.5], [0, 0]) == pytest.approx(1.0, abs=1e-6)


class TestSliderIntegrateValidation:
    def test_integrate_on_unbuilt_slider_raises(self):
        def f(x):
            return x[0]
        slider = ChebyshevSlider(
            f, [[-1, 1]], [4],
            partition=[[0]], pivot_point=[0.0],
        )
        # Don't build
        with pytest.raises(RuntimeError, match="not.*built|build"):
            slider.integrate()

    def test_integrate_dims_oob(self):
        def f(x):
            return x[0]
        slider = ChebyshevSlider(
            f, [[-1, 1]], [4],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        with pytest.raises(ValueError, match="out-of-range|negative"):
            slider.integrate(dims=[5])

    def test_integrate_negative_dim(self):
        def f(x):
            return x[0]
        slider = ChebyshevSlider(
            f, [[-1, 1]], [4],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        with pytest.raises(ValueError):
            slider.integrate(dims=[-1])

    def test_integrate_bounds_outside_domain(self):
        def f(x):
            return x[0]
        slider = ChebyshevSlider(
            f, [[-1, 1]], [4],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        with pytest.raises(ValueError):
            slider.integrate(dims=[0], bounds=[(-2.0, 2.0)])


class TestSliderTo1DChebyshev:
    """Slider._to_1d_chebyshev: build a 1-D ChebyshevApproximation from
    a 1-D Slider via eval at Chebyshev nodes."""

    def test_to_1d_chebyshev_recovers_function(self):
        """1-D Slider built from f(x) = x^3, _to_1d_chebyshev returns
        a 1-D Approximation with the same values."""
        def f(x): return x[0] ** 3
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[7],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        cheb_1d = slider._to_1d_chebyshev(slider)
        # Compare on a fine grid
        for x in np.linspace(-0.9, 0.9, 11):
            expected = x ** 3
            got = float(cheb_1d.eval([float(x)], derivative_order=[0]))
            assert abs(got - expected) < 1e-10, f"x={x}: got {got}, expected {expected}"

    def test_to_1d_chebyshev_preserves_domain_and_n_nodes(self):
        """The 1-D Approximation has the same domain and n_nodes as input."""
        def f(x): return x[0]
        slider = ChebyshevSlider(
            f, domain=[(-2.5, 3.5)], n_nodes=[9],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        cheb_1d = slider._to_1d_chebyshev(slider)
        assert cheb_1d.num_dimensions == 1
        assert cheb_1d.domain[0][0] == -2.5
        assert cheb_1d.domain[0][1] == 3.5
        assert cheb_1d.n_nodes[0] == 9


class TestSliderRoots:
    """Tests for ChebyshevSlider.roots() — mirrors test_calculus.py::TestRootsApprox."""

    def test_roots_quadratic_1d(self):
        """1-D Slider: roots of x^2 - 0.25 on [-1,1] are {-0.5, 0.5}."""
        def f(x): return x[0] ** 2 - 0.25
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[10],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        roots = slider.roots()
        assert len(roots) == 2, f"Expected 2 roots, got {len(roots)}: {roots}"
        for r, e in zip(roots, [-0.5, 0.5]):
            assert abs(r - e) < 1e-10, f"Root {r} != {e}"

    def test_roots_no_roots_1d(self):
        """1-D Slider: exp(x) on [0,1] has no roots."""
        def f(x): return math.exp(x[0])
        slider = ChebyshevSlider(
            f, domain=[(0, 1)], n_nodes=[10],
            partition=[[0]], pivot_point=[0.5],
        )
        slider.build(verbose=False)
        roots = slider.roots()
        assert len(roots) == 0, f"Expected no roots, got {roots}"

    def test_roots_2d_fixed(self):
        """2-D Slider: f(x,y) = x - y, with y fixed at 0.3, root at x=0.3."""
        def f(x): return x[0] - x[1]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        roots = slider.roots(dim=0, fixed={1: 0.3})
        assert len(roots) == 1, f"Expected 1 root, got {len(roots)}: {roots}"
        assert abs(roots[0] - 0.3) < 1e-10, f"Root {roots[0]} != 0.3"

    def test_roots_3d_fixed(self):
        """3-D Slider: f(x,y,z) = x*y - z, with y=2, z=0.5, root at x=0.25."""
        def f(x): return x[0] * x[1] - x[2]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (1, 3), (-1, 1)], n_nodes=[7, 7, 7],
            partition=[[0], [1], [2]], pivot_point=[0.0, 2.0, 0.0],
        )
        slider.build(verbose=False)
        roots = slider.roots(dim=0, fixed={1: 2.0, 2: 0.5})
        assert len(roots) == 1, f"Expected 1 root, got {len(roots)}: {roots}"
        assert abs(roots[0] - 0.25) < 1e-8

    def test_roots_missing_fixed_raises(self):
        """Multi-D without full fixed dict raises ValueError."""
        def f(x): return x[0] + x[1]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        with pytest.raises(ValueError):
            slider.roots(dim=0)

    def test_roots_fixed_out_of_domain_raises(self):
        """Fixed value outside domain raises ValueError."""
        def f(x): return x[0] + x[1]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        with pytest.raises(ValueError):
            slider.roots(dim=0, fixed={1: 5.0})

    def test_roots_before_build_raises(self):
        """roots() before build() raises RuntimeError."""
        def f(x): return x[0]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[5],
            partition=[[0]], pivot_point=[0.0],
        )
        with pytest.raises(RuntimeError, match="build"):
            slider.roots()


class TestSliderMinimize:
    """Tests for ChebyshevSlider.minimize() — mirrors test_calculus.py::TestMinMaxApprox."""

    def test_minimize_quadratic_1d(self):
        """1-D Slider: min of (x-0.3)^2 + 1 is 1.0 at x=0.3."""
        def f(x): return (x[0] - 0.3) ** 2 + 1.0
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[10],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        val, loc = slider.minimize()
        assert abs(val - 1.0) < 1e-10, f"min value {val} != 1.0"
        assert abs(loc - 0.3) < 1e-10, f"min loc {loc} != 0.3"

    def test_minimize_constant(self):
        """Constant 5 — min is 5, location is at left endpoint."""
        def f(x): return 5.0
        slider = ChebyshevSlider(
            f, domain=[(-2, 4)], n_nodes=[5],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        val, _ = slider.minimize()
        assert abs(val - 5.0) < 1e-12

    def test_minimize_2d_fixed(self):
        """2-D Slider: min of (x-0.5)^2 + y at y=0 is 0 at x=0.5."""
        def f(x): return (x[0] - 0.5) ** 2 + x[1]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (-1, 1)], n_nodes=[8, 8],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        val, loc = slider.minimize(dim=0, fixed={1: 0.0})
        assert abs(val - 0.0) < 1e-9
        assert abs(loc - 0.5) < 1e-9

    def test_minimize_endpoint(self):
        """Linear x on [0,1] — min is 0 at x=0."""
        def f(x): return x[0]
        slider = ChebyshevSlider(
            f, domain=[(0, 1)], n_nodes=[5],
            partition=[[0]], pivot_point=[0.5],
        )
        slider.build(verbose=False)
        val, loc = slider.minimize()
        assert abs(val - 0.0) < 1e-10
        assert abs(loc - 0.0) < 1e-10

    def test_minimize_missing_fixed_raises(self):
        def f(x): return x[0] + x[1]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        with pytest.raises(ValueError):
            slider.minimize(dim=0)

    def test_minimize_before_build_raises(self):
        def f(x): return x[0]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[5],
            partition=[[0]], pivot_point=[0.0],
        )
        with pytest.raises(RuntimeError, match="build"):
            slider.minimize()


class TestSliderMaximize:
    """Tests for ChebyshevSlider.maximize()."""

    def test_maximize_quadratic_1d(self):
        """1-D Slider: max of -(x-0.3)^2 + 5 is 5 at x=0.3."""
        def f(x): return -(x[0] - 0.3) ** 2 + 5.0
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[10],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        val, loc = slider.maximize()
        assert abs(val - 5.0) < 1e-10
        assert abs(loc - 0.3) < 1e-10

    def test_maximize_constant(self):
        """Constant 7 — max is 7."""
        def f(x): return 7.0
        slider = ChebyshevSlider(
            f, domain=[(-2, 4)], n_nodes=[5],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        val, _ = slider.maximize()
        assert abs(val - 7.0) < 1e-12

    def test_maximize_2d_fixed(self):
        """2-D Slider: max of -(x-0.5)^2 + y at y=1 is 1 at x=0.5."""
        def f(x): return -(x[0] - 0.5) ** 2 + x[1]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (-1, 1)], n_nodes=[8, 8],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        val, loc = slider.maximize(dim=0, fixed={1: 1.0})
        assert abs(val - 1.0) < 1e-9
        assert abs(loc - 0.5) < 1e-9

    def test_maximize_endpoint(self):
        """Linear x on [0,1] — max is 1 at x=1."""
        def f(x): return x[0]
        slider = ChebyshevSlider(
            f, domain=[(0, 1)], n_nodes=[5],
            partition=[[0]], pivot_point=[0.5],
        )
        slider.build(verbose=False)
        val, loc = slider.maximize()
        assert abs(val - 1.0) < 1e-10
        assert abs(loc - 1.0) < 1e-10

    def test_maximize_missing_fixed_raises(self):
        def f(x): return x[0] + x[1]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        with pytest.raises(ValueError):
            slider.maximize(dim=0)

    def test_maximize_before_build_raises(self):
        def f(x): return x[0]
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[5],
            partition=[[0]], pivot_point=[0.0],
        )
        with pytest.raises(RuntimeError, match="build"):
            slider.maximize()


class TestSliderCalculusCrossFeature:
    """Cross-feature integration tests for Slider roots/min/max."""

    def test_roots_after_extrude(self):
        """Extrude a 1-D slider to 2-D, roots along original dim still work."""
        def f(x): return x[0] ** 2 - 0.25
        slider_1d = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[10],
            partition=[[0]], pivot_point=[0.0],
        )
        slider_1d.build(verbose=False)
        slider_2d = slider_1d.extrude((1, (-1.0, 1.0), 5))
        # After extrude, dim 0 still has the quadratic structure.
        roots = slider_2d.roots(dim=0, fixed={1: 0.5})
        assert len(roots) == 2
        for r, e in zip(roots, [-0.5, 0.5]):
            assert abs(r - e) < 1e-9

    def test_minimize_after_slice(self):
        """Slice a 3-D slider down to 2-D, then minimize along surviving dim."""
        def f(x): return (x[0] - 0.2) ** 2 + x[1] ** 2 + x[2]
        slider_3d = ChebyshevSlider(
            f, domain=[(-1, 1)] * 3, n_nodes=[7, 7, 7],
            partition=[[0], [1], [2]], pivot_point=[0.0, 0.0, 0.0],
        )
        slider_3d.build(verbose=False)
        slider_2d = slider_3d.slice([(2, 0.5)])
        val, loc = slider_2d.minimize(dim=0, fixed={1: 0.0})
        # f(0.2, 0, 0.5) = 0 + 0 + 0.5 = 0.5
        assert abs(val - 0.5) < 1e-9
        assert abs(loc - 0.2) < 1e-9

    def test_maximize_after_algebra(self):
        """Slider built via algebra (no .function) — maximize still works."""
        def f(x): return x[0]
        def g(x): return -x[0]
        s_f = ChebyshevSlider(
            f, domain=[[-1, 1]], n_nodes=[5],
            partition=[[0]], pivot_point=[0.0],
        )
        s_g = ChebyshevSlider(
            g, domain=[[-1, 1]], n_nodes=[5],
            partition=[[0]], pivot_point=[0.0],
        )
        s_f.build(verbose=False)
        s_g.build(verbose=False)
        # h(x) = f(x) + 2*g(x) = x - 2x = -x; max on [-1,1] is 1 at x=-1
        h = s_f + 2.0 * s_g
        val, loc = h.maximize()
        assert abs(val - 1.0) < 1e-10
        assert abs(loc - (-1.0)) < 1e-10

    def test_roots_2d_coupled_partition(self):
        """Slider with 2-D coupled group [[0,1]] — roots in dim 0 with dim 1 fixed."""
        def f(x): return x[0] * x[1] - 0.1
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (0.5, 1.5)], n_nodes=[6, 6],
            partition=[[0, 1]], pivot_point=[0.0, 1.0],
        )
        slider.build(verbose=False)
        # f(x, 0.5) = 0.5*x - 0.1 = 0 at x = 0.2
        roots = slider.roots(dim=0, fixed={1: 0.5})
        assert len(roots) == 1
        assert abs(roots[0] - 0.2) < 1e-9

    def test_save_load_round_trip_preserves_roots(self):
        """Pickle round-trip preserves roots()."""
        import pickle
        def f(x): return x[0] ** 2 - 0.25
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[10],
            partition=[[0]], pivot_point=[0.0],
        )
        slider.build(verbose=False)
        roots_before = slider.roots()
        data = pickle.dumps(slider)
        slider_loaded = pickle.loads(data)
        roots_after = slider_loaded.roots()
        np.testing.assert_array_almost_equal(roots_before, roots_after, decimal=12)
