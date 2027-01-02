"""Tests for Chebyshev calculus operations: integrate, roots, minimize, maximize."""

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

# ======================================================================
# TestIntegrateApprox
# ======================================================================

class TestIntegrateApprox:
    """Tests for ChebyshevApproximation.integrate()."""

    def test_integrate_constant(self):
        """Integral of constant 5 on [2, 5] = 15."""
        def f(x): return 5.0
        cheb = ChebyshevApproximation(f, [[2, 5]], [4])
        cheb.build(verbose=False)
        result = cheb.integrate()
        assert abs(result - 15.0) < 1e-10, f"Expected 15.0, got {result}"

    def test_integrate_x_squared(self):
        """Integral of x^2 on [-1, 1] = 2/3 (exact for polynomial)."""
        def f(x): return x[0] ** 2
        cheb = ChebyshevApproximation(f, [[-1, 1]], [10])
        cheb.build(verbose=False)
        result = cheb.integrate()
        expected = 2.0 / 3.0
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"

    def test_integrate_x_cubed(self):
        """Integral of x^3 on [-1, 1] = 0 (odd function, exact)."""
        def f(x): return x[0] ** 3
        cheb = ChebyshevApproximation(f, [[-1, 1]], [10])
        cheb.build(verbose=False)
        result = cheb.integrate()
        assert abs(result) < 1e-10, f"Expected 0.0, got {result}"

    def test_integrate_sin(self, calculus_cheb_sin_1d):
        """Integral of sin(x) on [0, pi] = 2 (spectral accuracy)."""
        result = calculus_cheb_sin_1d.integrate()
        assert abs(result - 2.0) < 1e-10, f"Expected 2.0, got {result}"

    def test_integrate_cos(self):
        """Integral of cos(x) on [-1, 1] = 2*sin(1)."""
        def f(x): return math.cos(x[0])
        cheb = ChebyshevApproximation(f, [[-1, 1]], [15])
        cheb.build(verbose=False)
        result = cheb.integrate()
        expected = 2.0 * math.sin(1.0)
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"

    def test_integrate_exp(self):
        """Integral of exp(x) on [-1, 1] = e - 1/e, cross-validate with scipy."""
        from scipy.integrate import quad

        def f(x): return math.exp(x[0])
        cheb = ChebyshevApproximation(f, [[-1, 1]], [15])
        cheb.build(verbose=False)
        result = cheb.integrate()
        expected = math.e - 1.0 / math.e
        scipy_val, _ = quad(math.exp, -1, 1)
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"
        assert abs(result - scipy_val) < 1e-10, f"Scipy mismatch: {result} vs {scipy_val}"

    def test_integrate_2d_full(self, calculus_cheb_2d):
        """Integral of sin(x)+cos(y) on [-1,1]^2 = 4*sin(1).

        int sin(x) dx from -1 to 1 = 0 (odd function).
        int cos(y) dy from -1 to 1 = 2*sin(1).
        Double integral = 0*2 + 2*2*sin(1) = 4*sin(1).
        """
        result = calculus_cheb_2d.integrate()
        expected = 4.0 * math.sin(1.0)
        assert abs(result - expected) < 1e-8, f"Expected {expected}, got {result}"

    def test_integrate_2d_partial_dim0(self, calculus_cheb_2d):
        """Integrate out dim 0 from sin(x)+cos(y): result is 2*cos(y).

        int_{-1}^{1} sin(x) dx = 0, int_{-1}^{1} cos(y) dx = 2*cos(y).
        So int_{-1}^{1} [sin(x)+cos(y)] dx = 2*cos(y).
        """
        result = calculus_cheb_2d.integrate(dims=0)
        assert isinstance(result, ChebyshevApproximation)
        assert result.num_dimensions == 1
        for y in [-0.7, 0.0, 0.3, 0.9]:
            val = result.eval([y], [0])
            expected = 2.0 * math.cos(y)
            assert abs(val - expected) < 1e-8, f"At y={y}: {val} vs {expected}"

    def test_integrate_2d_partial_dim1(self, calculus_cheb_2d):
        """Integrate out dim 1 from sin(x)+cos(y): result is 2*sin(x) + 2*sin(1).

        int_{-1}^{1} sin(x) dy = 2*sin(x).
        int_{-1}^{1} cos(y) dy = 2*sin(1).
        So result = 2*sin(x) + 2*sin(1).
        """
        result = calculus_cheb_2d.integrate(dims=1)
        assert isinstance(result, ChebyshevApproximation)
        assert result.num_dimensions == 1
        for x in [-0.7, 0.0, 0.3, 0.9]:
            val = result.eval([x], [0])
            expected = 2.0 * math.sin(x) + 2.0 * math.sin(1.0)
            assert abs(val - expected) < 1e-8, f"At x={x}: {val} vs {expected}"

    def test_integrate_scaled_domain(self):
        """Integral of x on [2, 5] = (25-4)/2 = 10.5."""
        def f(x): return x[0]
        cheb = ChebyshevApproximation(f, [[2, 5]], [4])
        cheb.build(verbose=False)
        result = cheb.integrate()
        expected = 10.5
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"

    def test_integrate_before_build_raises(self):
        """integrate() raises RuntimeError if build() has not been called."""
        def f(x): return x[0]
        cheb = ChebyshevApproximation(f, [[-1, 1]], [5])
        with pytest.raises(RuntimeError):
            cheb.integrate()

    def test_integrate_cross_validate_scipy(self):
        """Cross-validate integral of exp(x) on [0, 2] with scipy.integrate.quad."""
        from scipy.integrate import quad

        def f(x): return math.exp(x[0])
        cheb = ChebyshevApproximation(f, [[0, 2]], [15])
        cheb.build(verbose=False)
        result = cheb.integrate()
        scipy_val, _ = quad(math.exp, 0, 2)
        assert abs(result - scipy_val) < 1e-10, f"Cheb {result} vs scipy {scipy_val}"


# ======================================================================
# TestIntegrateSpline
# ======================================================================

class TestIntegrateSpline:
    """Tests for ChebyshevSpline.integrate()."""

    def test_spline_integrate_abs(self, calculus_spline_abs):
        """Integral of |x| on [-1, 1] = 1 (exact with knot at 0)."""
        result = calculus_spline_abs.integrate()
        assert abs(result - 1.0) < 1e-10, f"Expected 1.0, got {result}"

    def test_spline_integrate_vs_scipy(self, calculus_spline_abs):
        """Compare spline integral of |x| with scipy.integrate.quad."""
        from scipy.integrate import quad

        result = calculus_spline_abs.integrate()
        scipy_val, _ = quad(abs, -1, 1)
        assert abs(result - scipy_val) < 1e-10, f"Cheb {result} vs scipy {scipy_val}"

    def test_spline_integrate_2d_full(self):
        """2D spline integral of |x| + y^2 on [-1,1]^2 with knot at x=0.

        int_{-1}^{1} int_{-1}^{1} (|x| + y^2) dx dy
          = int_{-1}^{1} [1 + 2*y^2/3... no, let's compute step by step.
          = int_{-1}^{1} y^2 dy * int_{-1}^{1} 1 dx  -- NO, it's a sum not product.
          = int_{-1}^{1} int_{-1}^{1} |x| dx dy + int_{-1}^{1} int_{-1}^{1} y^2 dx dy
          = 2 * 1 + 2 * 2/3
          Actually: int |x| dx on [-1,1] = 1. int 1 dy on [-1,1] = 2.
          int y^2 dy on [-1,1] = 2/3. int 1 dx on [-1,1] = 2.
          Total = 1*2 + 2/3*2 = 2 + 4/3 = 10/3.
        """
        def f(x): return abs(x[0]) + x[1] ** 2
        sp = ChebyshevSpline(f, [[-1, 1], [-1, 1]], [11, 11], [[0.0], []])
        sp.build(verbose=False)
        result = sp.integrate()
        expected = 10.0 / 3.0
        assert abs(result - expected) < 1e-8, f"Expected {expected}, got {result}"

    def test_spline_integrate_pieces_sum(self):
        """Sum of piece integrals equals total integral for 1D |x|."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        total = sp.integrate()
        piece_sum = sum(p.integrate() for p in sp._pieces)
        assert abs(total - piece_sum) < 1e-12, f"Total {total} vs pieces {piece_sum}"

    def test_spline_integrate_no_knots(self):
        """Spline with no knots should match ChebyshevApproximation.integrate()."""
        def f(x): return math.sin(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [15], [[]])
        sp.build(verbose=False)
        ca = ChebyshevApproximation(f, [[-1, 1]], [15])
        ca.build(verbose=False)
        sp_val = sp.integrate()
        ca_val = ca.integrate()
        assert abs(sp_val - ca_val) < 1e-12, f"Spline {sp_val} vs CA {ca_val}"

    def test_spline_integrate_before_build_raises(self):
        """integrate() raises RuntimeError before build()."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        with pytest.raises(RuntimeError):
            sp.integrate()

    def test_spline_integrate_partial(self):
        """Partial integration of 2D spline |x| + y^2 over dim 0.

        int_{-1}^{1} (|x| + y^2) dx = 1 + 2*y^2.
        """
        def f(x): return abs(x[0]) + x[1] ** 2
        sp = ChebyshevSpline(f, [[-1, 1], [-1, 1]], [11, 11], [[0.0], []])
        sp.build(verbose=False)
        result = sp.integrate(dims=0)
        assert isinstance(result, ChebyshevSpline)
        assert result.num_dimensions == 1
        for y in [-0.5, 0.0, 0.3, 0.8]:
            val = result.eval([y], [0])
            expected = 1.0 + 2.0 * y ** 2
            assert abs(val - expected) < 1e-8, f"At y={y}: {val} vs {expected}"


# ======================================================================
# TestRootsApprox
# ======================================================================

class TestRootsApprox:
    """Tests for ChebyshevApproximation.roots()."""

    def test_roots_sin(self):
        """Roots of sin(x) on [-4, 4] should include {-pi, 0, pi}."""
        def f(x): return math.sin(x[0])
        cheb = ChebyshevApproximation(f, [[-4, 4]], [25])
        cheb.build(verbose=False)
        roots = cheb.roots()
        expected = sorted([-math.pi, 0.0, math.pi])
        assert len(roots) == 3, f"Expected 3 roots, got {len(roots)}: {roots}"
        for r, e in zip(roots, expected):
            assert abs(r - e) < 1e-8, f"Root {r} != expected {e}"

    def test_roots_quadratic(self):
        """Roots of x^2 - 0.25 on [-1, 1] should be {-0.5, 0.5}."""
        def f(x): return x[0] ** 2 - 0.25
        cheb = ChebyshevApproximation(f, [[-1, 1]], [10])
        cheb.build(verbose=False)
        roots = cheb.roots()
        expected = [-0.5, 0.5]
        assert len(roots) == 2, f"Expected 2 roots, got {len(roots)}: {roots}"
        for r, e in zip(roots, expected):
            assert abs(r - e) < 1e-10, f"Root {r} != expected {e}"

    def test_roots_no_roots(self):
        """exp(x) on [0, 1] has no roots."""
        def f(x): return math.exp(x[0])
        cheb = ChebyshevApproximation(f, [[0, 1]], [10])
        cheb.build(verbose=False)
        roots = cheb.roots()
        assert len(roots) == 0, f"Expected no roots, got {roots}"

    def test_roots_constant_nonzero(self):
        """Constant 5.0 has no roots."""
        def f(x): return 5.0
        cheb = ChebyshevApproximation(f, [[-1, 1]], [5])
        cheb.build(verbose=False)
        roots = cheb.roots()
        assert len(roots) == 0, f"Expected no roots, got {roots}"

    def test_roots_boundary(self):
        """Function x on [0, 1] has root at 0."""
        def f(x): return x[0]
        cheb = ChebyshevApproximation(f, [[0, 1]], [10])
        cheb.build(verbose=False)
        roots = cheb.roots()
        assert len(roots) >= 1, f"Expected root near 0, got {roots}"
        assert any(abs(r) < 1e-8 for r in roots), f"No root near 0 in {roots}"

    def test_roots_2d_fixed(self):
        """2D roots: f(x,y) = x - y, with y fixed at 0.3, root at x=0.3."""
        def f(x): return x[0] - x[1]
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [5, 5])
        cheb.build(verbose=False)
        roots = cheb.roots(dim=0, fixed={1: 0.3})
        assert len(roots) == 1, f"Expected 1 root, got {len(roots)}: {roots}"
        assert abs(roots[0] - 0.3) < 1e-8, f"Root {roots[0]} != 0.3"

    def test_roots_missing_fixed_raises(self):
        """Multi-D without full fixed dict raises ValueError."""
        def f(x): return x[0] + x[1]
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [5, 5])
        cheb.build(verbose=False)
        with pytest.raises(ValueError):
            cheb.roots(dim=0)

    def test_roots_fixed_out_of_domain_raises(self):
        """Fixed value outside domain raises ValueError."""
        def f(x): return x[0] + x[1]
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [5, 5])
        cheb.build(verbose=False)
        with pytest.raises(ValueError):
            cheb.roots(dim=0, fixed={1: 5.0})

    def test_roots_before_build_raises(self):
        """roots() raises RuntimeError before build()."""
        def f(x): return x[0]
        cheb = ChebyshevApproximation(f, [[-1, 1]], [5])
        with pytest.raises(RuntimeError):
            cheb.roots()

    def test_roots_linear_n2(self):
        """Linear function x - 0.3 on [-1,1] with n=2 nodes, root at 0.3."""
        def f(x): return x[0] - 0.3
        cheb = ChebyshevApproximation(f, [[-1, 1]], [2])
        cheb.build(verbose=False)
        roots = cheb.roots()
        assert len(roots) == 1, f"Expected 1 root, got {len(roots)}: {roots}"
        assert abs(roots[0] - 0.3) < 1e-10, f"Root {roots[0]} != 0.3"


# ======================================================================
# TestRootsSpline
# ======================================================================

class TestRootsSpline:
    """Tests for ChebyshevSpline.roots()."""

    def test_spline_roots_abs_shifted(self):
        """Roots of |x| - 0.5 on [-1,1] with knot at 0: {-0.5, 0.5}."""
        def f(x): return abs(x[0]) - 0.5
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        roots = sp.roots()
        expected = [-0.5, 0.5]
        assert len(roots) == 2, f"Expected 2 roots, got {len(roots)}: {roots}"
        for r, e in zip(roots, expected):
            assert abs(r - e) < 1e-8, f"Root {r} != expected {e}"

    def test_spline_roots_at_knot(self):
        """Function x with knot at 0: root at x=0 (the knot). Verify dedup."""
        def f(x): return x[0]
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        roots = sp.roots()
        # Both pieces have x=0 as endpoint root; after dedup, expect exactly 1
        assert len(roots) == 1, f"Expected 1 root after dedup, got {len(roots)}: {roots}"
        assert abs(roots[0]) < 1e-8, f"Root {roots[0]} != 0"

    def test_spline_roots_multi_piece(self):
        """Roots spanning multiple pieces: sin(x) on [-4,4] with knots at -2 and 2."""
        def f(x): return math.sin(x[0])
        sp = ChebyshevSpline(f, [[-4, 4]], [15], [[-2.0, 2.0]])
        sp.build(verbose=False)
        roots = sp.roots()
        expected = sorted([-math.pi, 0.0, math.pi])
        assert len(roots) == 3, f"Expected 3 roots, got {len(roots)}: {roots}"
        for r, e in zip(roots, expected):
            assert abs(r - e) < 1e-8, f"Root {r} != expected {e}"

    def test_spline_roots_2d(self):
        """2D spline roots: f(x,y) = |x| - 0.3 with knot at x=0, fix y=0.5."""
        def f(x): return abs(x[0]) - 0.3
        sp = ChebyshevSpline(f, [[-1, 1], [-1, 1]], [11, 5], [[0.0], []])
        sp.build(verbose=False)
        roots = sp.roots(dim=0, fixed={1: 0.5})
        expected = [-0.3, 0.3]
        assert len(roots) == 2, f"Expected 2 roots, got {len(roots)}: {roots}"
        for r, e in zip(roots, expected):
            assert abs(r - e) < 1e-8, f"Root {r} != expected {e}"

    def test_spline_roots_no_knots_matches_ca(self):
        """Spline with no knots matches ChebyshevApproximation.roots()."""
        def f(x): return math.sin(x[0])
        sp = ChebyshevSpline(f, [[-4, 4]], [25], [[]])
        sp.build(verbose=False)
        ca = ChebyshevApproximation(f, [[-4, 4]], [25])
        ca.build(verbose=False)
        sp_roots = sp.roots()
        ca_roots = ca.roots()
        assert len(sp_roots) == len(ca_roots), f"Count mismatch: {len(sp_roots)} vs {len(ca_roots)}"
        for r1, r2 in zip(sp_roots, ca_roots):
            assert abs(r1 - r2) < 1e-10, f"Root mismatch: {r1} vs {r2}"

    def test_spline_roots_before_build_raises(self):
        """roots() raises RuntimeError before build()."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        with pytest.raises(RuntimeError):
            sp.roots()


# ======================================================================
# TestMinMaxApprox
# ======================================================================

class TestMinMaxApprox:
    """Tests for ChebyshevApproximation.minimize() and maximize()."""

    def test_minimize_x_squared(self):
        """Min of x^2 on [-1, 1] -> (0, 0)."""
        def f(x): return x[0] ** 2
        cheb = ChebyshevApproximation(f, [[-1, 1]], [11])
        cheb.build(verbose=False)
        val, loc = cheb.minimize()
        assert abs(val - 0.0) < 1e-8, f"Min value {val} != 0"
        assert abs(loc - 0.0) < 1e-8, f"Min location {loc} != 0"

    def test_maximize_x_squared(self):
        """Max of x^2 on [-1, 1] -> (1, -1 or 1) (at boundary)."""
        def f(x): return x[0] ** 2
        cheb = ChebyshevApproximation(f, [[-1, 1]], [11])
        cheb.build(verbose=False)
        val, loc = cheb.maximize()
        assert abs(val - 1.0) < 1e-8, f"Max value {val} != 1"
        assert abs(abs(loc) - 1.0) < 1e-8, f"Max location {loc} not at +/-1"

    def test_maximize_sin(self):
        """Max of sin(x) on [0, pi] -> (1, pi/2)."""
        def f(x): return math.sin(x[0])
        cheb = ChebyshevApproximation(f, [[0, math.pi]], [15])
        cheb.build(verbose=False)
        val, loc = cheb.maximize()
        assert abs(val - 1.0) < 1e-8, f"Max value {val} != 1"
        assert abs(loc - math.pi / 2) < 1e-8, f"Max location {loc} != pi/2"

    def test_minimize_sin_wide(self):
        """Min of sin(x) on [0, 3*pi] -> (-1, 3*pi/2)."""
        def f(x): return math.sin(x[0])
        cheb = ChebyshevApproximation(f, [[0, 3 * math.pi]], [25])
        cheb.build(verbose=False)
        val, loc = cheb.minimize()
        assert abs(val - (-1.0)) < 1e-6, f"Min value {val} != -1"
        assert abs(loc - 3 * math.pi / 2) < 1e-6, f"Min location {loc} != 3*pi/2"

    def test_minimize_2d_fixed(self):
        """2D min: f(x,y) = x^2 + y, fix y=0.5, min at x=0, value=0.5."""
        def f(x): return x[0] ** 2 + x[1]
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [11, 11])
        cheb.build(verbose=False)
        val, loc = cheb.minimize(dim=0, fixed={1: 0.5})
        assert abs(val - 0.5) < 1e-8, f"Min value {val} != 0.5"
        assert abs(loc - 0.0) < 1e-8, f"Min location {loc} != 0"

    def test_maximize_2d_fixed(self):
        """2D max: f(x,y) = -x^2 + y, fix y=0.5, max at x=0, value=0.5."""
        def f(x): return -x[0] ** 2 + x[1]
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [11, 11])
        cheb.build(verbose=False)
        val, loc = cheb.maximize(dim=0, fixed={1: 0.5})
        assert abs(val - 0.5) < 1e-8, f"Max value {val} != 0.5"
        assert abs(loc - 0.0) < 1e-8, f"Max location {loc} != 0"

    def test_minimize_constant(self):
        """Constant function: min = max = constant."""
        def f(x): return 3.14
        cheb = ChebyshevApproximation(f, [[-1, 1]], [5])
        cheb.build(verbose=False)
        min_val, _ = cheb.minimize()
        max_val, _ = cheb.maximize()
        assert abs(min_val - 3.14) < 1e-8, f"Min {min_val} != 3.14"
        assert abs(max_val - 3.14) < 1e-8, f"Max {max_val} != 3.14"

    def test_minimize_before_build_raises(self):
        """minimize() raises RuntimeError before build()."""
        def f(x): return x[0]
        cheb = ChebyshevApproximation(f, [[-1, 1]], [5])
        with pytest.raises(RuntimeError):
            cheb.minimize()

    def test_maximize_missing_fixed_raises(self):
        """Multi-D maximize without full fixed dict raises ValueError."""
        def f(x): return x[0] + x[1]
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [5, 5])
        cheb.build(verbose=False)
        with pytest.raises(ValueError):
            cheb.maximize(dim=0)

    def test_minimize_returns_tuple(self):
        """Verify minimize() return type is a tuple of two floats."""
        def f(x): return x[0] ** 2
        cheb = ChebyshevApproximation(f, [[-1, 1]], [11])
        cheb.build(verbose=False)
        result = cheb.minimize()
        assert isinstance(result, tuple), f"Expected tuple, got {type(result)}"
        assert len(result) == 2, f"Expected 2 elements, got {len(result)}"
        assert isinstance(result[0], float), f"Value not float: {type(result[0])}"
        assert isinstance(result[1], float), f"Location not float: {type(result[1])}"


# ======================================================================
# TestMinMaxSpline
# ======================================================================

class TestMinMaxSpline:
    """Tests for ChebyshevSpline.minimize() and maximize()."""

    def test_spline_minimize_abs(self):
        """Min of |x| on [-1, 1] with knot at 0 -> (0, 0)."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        val, loc = sp.minimize()
        assert abs(val) < 1e-8, f"Min value {val} != 0"
        assert abs(loc) < 1e-8, f"Min location {loc} != 0"

    def test_spline_maximize_abs(self):
        """Max of |x| on [-1, 1] -> (1, -1 or 1)."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        val, loc = sp.maximize()
        assert abs(val - 1.0) < 1e-8, f"Max value {val} != 1"
        assert abs(abs(loc) - 1.0) < 1e-8, f"Max location {loc} not at +/-1"

    def test_spline_minimize_multi_piece(self):
        """Global min across pieces: |x| - 0.5 on [-1,1], min at x=0, value=-0.5."""
        def f(x): return abs(x[0]) - 0.5
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        val, loc = sp.minimize()
        assert abs(val - (-0.5)) < 1e-8, f"Min value {val} != -0.5"
        assert abs(loc) < 1e-8, f"Min location {loc} != 0"

    def test_spline_maximize_2d(self):
        """2D spline maximize: f(x,y) = -|x| + cos(y) on [-1,1]^2 with knot at x=0.

        Fix y=0, max along x: -|x| + 1, max at x=0, value=1.
        """
        def f(x): return -abs(x[0]) + math.cos(x[1])
        sp = ChebyshevSpline(f, [[-1, 1], [-1, 1]], [11, 11], [[0.0], []])
        sp.build(verbose=False)
        val, loc = sp.maximize(dim=0, fixed={1: 0.0})
        assert abs(val - 1.0) < 1e-6, f"Max value {val} != 1.0"
        assert abs(loc) < 1e-6, f"Max location {loc} != 0"

    def test_spline_minimize_no_knots_matches_ca(self):
        """Spline with no knots matches CA.minimize()."""
        def f(x): return x[0] ** 2 - 0.5 * x[0]
        sp = ChebyshevSpline(f, [[-1, 1]], [15], [[]])
        sp.build(verbose=False)
        ca = ChebyshevApproximation(f, [[-1, 1]], [15])
        ca.build(verbose=False)
        sp_val, sp_loc = sp.minimize()
        ca_val, ca_loc = ca.minimize()
        assert abs(sp_val - ca_val) < 1e-10, f"Value mismatch: {sp_val} vs {ca_val}"
        assert abs(sp_loc - ca_loc) < 1e-10, f"Location mismatch: {sp_loc} vs {ca_loc}"

    def test_spline_minimize_before_build_raises(self):
        """minimize() raises RuntimeError before build()."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        with pytest.raises(RuntimeError):
            sp.minimize()

    def test_spline_maximize_returns_tuple(self):
        """Verify maximize() return type is a tuple of two floats."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        result = sp.maximize()
        assert isinstance(result, tuple), f"Expected tuple, got {type(result)}"
        assert len(result) == 2, f"Expected 2 elements, got {len(result)}"
        assert isinstance(result[0], float), f"Value not float: {type(result[0])}"
        assert isinstance(result[1], float), f"Location not float: {type(result[1])}"


# ======================================================================
# TestSubIntervalIntegrateApprox
# ======================================================================

class TestSubIntervalIntegrateApprox:
    """Tests for ChebyshevApproximation.integrate() with bounds."""

    def test_constant_half_domain(self):
        """Integral of constant 5 on [0, 1] sub-interval of [-1, 1] = 5."""
        def f(x): return 5.0
        cheb = ChebyshevApproximation(f, [[-1, 1]], [4])
        cheb.build(verbose=False)
        result = cheb.integrate(bounds=(0.0, 1.0))
        assert abs(result - 5.0) < 1e-10, f"Expected 5.0, got {result}"

    def test_x_squared_sub_interval(self):
        """Integral of x^2 on [0, 1] sub-interval of [-1, 1] = 1/3."""
        def f(x): return x[0] ** 2
        cheb = ChebyshevApproximation(f, [[-1, 1]], [10])
        cheb.build(verbose=False)
        result = cheb.integrate(bounds=(0.0, 1.0))
        expected = 1.0 / 3.0
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"

    def test_sin_half_period(self):
        """Integral of sin(x) on [0, pi] sub-interval of [0, 2*pi] = 2."""
        def f(x): return math.sin(x[0])
        cheb = ChebyshevApproximation(f, [[0, 2 * math.pi]], [25])
        cheb.build(verbose=False)
        result = cheb.integrate(bounds=(0.0, math.pi))
        assert abs(result - 2.0) < 1e-8, f"Expected 2.0, got {result}"

    def test_exp_sub_interval(self):
        """Integral of exp(x) on [0, 1] sub-interval of [-1, 1] = e - 1."""
        def f(x): return math.exp(x[0])
        cheb = ChebyshevApproximation(f, [[-1, 1]], [15])
        cheb.build(verbose=False)
        result = cheb.integrate(bounds=(0.0, 1.0))
        expected = math.e - 1.0
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"

    def test_bounds_equal_domain(self):
        """bounds == domain should match integrate() with no bounds."""
        def f(x): return math.sin(x[0])
        cheb = ChebyshevApproximation(f, [[-1, 1]], [15])
        cheb.build(verbose=False)
        no_bounds = cheb.integrate()
        with_bounds = cheb.integrate(bounds=(-1.0, 1.0))
        assert abs(no_bounds - with_bounds) < 1e-12, \
            f"No bounds {no_bounds} vs with bounds {with_bounds}"

    def test_degenerate_lo_eq_hi(self):
        """bounds lo == hi should give integral = 0."""
        def f(x): return math.exp(x[0])
        cheb = ChebyshevApproximation(f, [[-1, 1]], [10])
        cheb.build(verbose=False)
        result = cheb.integrate(bounds=(0.5, 0.5))
        assert abs(result) < 1e-14, f"Expected 0.0, got {result}"

    def test_scipy_cross_validation(self):
        """Cross-validate with scipy.integrate.quad."""
        from scipy.integrate import quad

        def f_py(x):
            return math.sin(x) ** 2

        def f(x):
            return math.sin(x[0]) ** 2

        cheb = ChebyshevApproximation(f, [[-2, 3]], [25])
        cheb.build(verbose=False)
        result = cheb.integrate(bounds=(0.5, 2.0))
        expected, _ = quad(f_py, 0.5, 2.0)
        assert abs(result - expected) < 1e-8, f"Cheb {result} vs scipy {expected}"

    def test_polynomial_exactness(self):
        """Integral of x^4 on [-0.5, 0.5] sub-interval of [-1, 1] = 1/80."""
        def f(x): return x[0] ** 4
        cheb = ChebyshevApproximation(f, [[-1, 1]], [10])
        cheb.build(verbose=False)
        result = cheb.integrate(bounds=(-0.5, 0.5))
        expected = 1.0 / 80.0  # 2 * (0.5^5 / 5) = 0.0125
        assert abs(result - expected) < 1e-12, f"Expected {expected}, got {result}"

    def test_adjacent_sub_intervals_sum(self):
        """Adjacent sub-intervals sum to full integral: ∫_a^c + ∫_c^b = ∫_a^b."""
        def f(x): return math.sin(x[0]) * math.exp(x[0] / 3.0)
        cheb = ChebyshevApproximation(f, [[-2, 2]], [20])
        cheb.build(verbose=False)
        full = cheb.integrate()
        left = cheb.integrate(bounds=(-2.0, 0.5))
        right = cheb.integrate(bounds=(0.5, 2.0))
        assert abs(left + right - full) < 1e-10, \
            f"Sum {left + right} != full {full}"

    def test_2d_partial_sub_interval(self):
        """2D: integrate dim 0 on sub-interval, dim 1 full."""
        def f(x): return x[0] ** 2 + math.cos(x[1])
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [11, 11])
        cheb.build(verbose=False)
        # Integrate dim 0 on [0, 1]: int_0^1 x^2 dx = 1/3
        # Result should be 1/3 + cos(y)
        result = cheb.integrate(dims=[0], bounds=[(0.0, 1.0)])
        assert isinstance(result, ChebyshevApproximation)
        assert result.num_dimensions == 1
        for y in [-0.5, 0.0, 0.7]:
            val = result.eval([y], [0])
            expected = 1.0 / 3.0 + math.cos(y)
            assert abs(val - expected) < 1e-8, f"At y={y}: {val} vs {expected}"

    def test_2d_mixed_bounds(self):
        """2D: bounds=[tuple, None] for per-dim control."""
        def f(x): return x[0] ** 2 + x[1] ** 2
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [10, 10])
        cheb.build(verbose=False)
        # Integrate both dims: dim 0 on [0, 1], dim 1 full
        result = cheb.integrate(bounds=[(0.0, 1.0), None])
        # int_0^1 x^2 dx * int_{-1}^1 1 dy + int_0^1 1 dx * int_{-1}^1 y^2 dy
        # = (1/3)*2 + 1*(2/3) = 2/3 + 2/3 = 4/3
        expected = 4.0 / 3.0
        assert abs(result - expected) < 1e-8, f"Expected {expected}, got {result}"

    def test_bounds_out_of_domain_raises(self):
        """bounds outside domain raises ValueError."""
        def f(x): return x[0]
        cheb = ChebyshevApproximation(f, [[-1, 1]], [5])
        cheb.build(verbose=False)
        with pytest.raises(ValueError, match="outside domain"):
            cheb.integrate(bounds=(-2.0, 0.5))

    def test_bounds_lo_gt_hi_raises(self):
        """bounds lo > hi raises ValueError."""
        def f(x): return x[0]
        cheb = ChebyshevApproximation(f, [[-1, 1]], [5])
        cheb.build(verbose=False)
        with pytest.raises(ValueError, match="lo <= hi"):
            cheb.integrate(bounds=(0.5, -0.5))

    def test_bounds_length_mismatch_raises(self):
        """bounds list length != dims length raises ValueError."""
        def f(x): return x[0] + x[1]
        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [5, 5])
        cheb.build(verbose=False)
        with pytest.raises(ValueError, match="bounds length"):
            cheb.integrate(dims=[0], bounds=[(0.0, 0.5), (0.0, 0.5)])


# ======================================================================
# TestSubIntervalIntegrateSpline
# ======================================================================

class TestSubIntervalIntegrateSpline:
    """Tests for ChebyshevSpline.integrate() with bounds."""

    def test_within_one_piece(self):
        """Integral of |x| on [0.2, 0.8] (within right piece) = 0.3."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        result = sp.integrate(bounds=(0.2, 0.8))
        expected = 0.3  # (0.8^2 - 0.2^2)/2 = (0.64 - 0.04)/2 = 0.3
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"

    def test_spanning_knot(self):
        """Integral of |x| on [-0.3, 0.5] spans knot at 0: = 0.17."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        result = sp.integrate(bounds=(-0.3, 0.5))
        # int_{-0.3}^{0} |x| dx + int_{0}^{0.5} |x| dx
        # = 0.3^2/2 + 0.5^2/2 = 0.045 + 0.125 = 0.17
        expected = 0.17
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"

    def test_scipy_cross_validation(self):
        """Cross-validate spline sub-interval with scipy."""
        from scipy.integrate import quad

        def f(x): return abs(x[0]) ** 1.5
        sp = ChebyshevSpline(f, [[-2, 2]], [15], [[0.0]])
        sp.build(verbose=False)
        result = sp.integrate(bounds=(-0.5, 1.5))
        expected, _ = quad(lambda x: abs(x) ** 1.5, -0.5, 1.5)
        assert abs(result - expected) < 1e-5, f"Cheb {result} vs scipy {expected}"

    def test_full_domain_matches_no_bounds(self):
        """bounds == full domain matches integrate() with no bounds."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        no_bounds = sp.integrate()
        with_bounds = sp.integrate(bounds=(-1.0, 1.0))
        assert abs(no_bounds - with_bounds) < 1e-12, \
            f"No bounds {no_bounds} vs with bounds {with_bounds}"

    def test_non_overlapping_pieces_excluded(self):
        """Sub-interval entirely within one piece ignores others."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        # Only integrates right piece [0, 1], left piece [-1, 0] excluded
        result = sp.integrate(bounds=(0.0, 1.0))
        expected = 0.5  # int_0^1 x dx = 0.5
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"

    def test_2d_partial_zero_width(self):
        """Equal bounds over one axis give a spline that is zero everywhere."""
        spline = ChebyshevSpline(
            lambda x: abs(x[0]) + x[1] + 2, [[-1, 1]] * 2, [4, 4], knots=[[0.0], []]
        )
        spline.build(verbose=False)
        result = spline.integrate(dims=[0], bounds=[(0.5, 0.5)])
        assert result.eval([0.3], [0]) == 0

    def test_2d_partial_sub_interval(self):
        """2D spline: integrate dim 0 on sub-interval with knot."""
        def f(x): return abs(x[0]) + x[1] ** 2
        sp = ChebyshevSpline(f, [[-1, 1], [-1, 1]], [11, 11], [[0.0], []])
        sp.build(verbose=False)
        # int_{-0.5}^{0.5} (|x| + y^2) dx
        #   = int_{-0.5}^{0} (-x) dx + int_{0}^{0.5} x dx + int_{-0.5}^{0.5} y^2 dx
        #   = 0.5^2/2 + 0.5^2/2 + y^2*1.0
        #   = 0.125 + 0.125 + y^2 = 0.25 + y^2
        result = sp.integrate(dims=[0], bounds=[(-0.5, 0.5)])
        assert isinstance(result, ChebyshevSpline)
        assert result.num_dimensions == 1
        for y in [-0.5, 0.0, 0.7]:
            val = result.eval([y], [0])
            expected = 0.25 + y ** 2
            assert abs(val - expected) < 1e-8, f"At y={y}: {val} vs {expected}"

    def test_adjacent_sub_intervals_sum(self):
        """Adjacent sub-intervals on spline sum to full integral."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        full = sp.integrate()
        left = sp.integrate(bounds=(-1.0, 0.3))
        right = sp.integrate(bounds=(0.3, 1.0))
        assert abs(left + right - full) < 1e-10, \
            f"Sum {left + right} != full {full}"

    def test_knot_boundary_precision(self):
        """Sub-interval endpoint exactly at knot is handled correctly."""
        def f(x): return abs(x[0])
        sp = ChebyshevSpline(f, [[-1, 1]], [11], [[0.0]])
        sp.build(verbose=False)
        # [0.0, 0.5] — left boundary is exactly at knot
        result = sp.integrate(bounds=(0.0, 0.5))
        expected = 0.125  # int_0^0.5 x dx = 0.5^2/2
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"


# ======================================================================
# TestOptimize1DVectorization
# ======================================================================

class TestOptimize1DVectorization:
    """v0.21.1: _optimize_1d should produce bit-identical results before
    and after vectorization. Non-regression tests."""

    def test_optimize_1d_quadratic_min_unchanged(self):
        """min of (x-0.3)^2 on [-1,1] is 0 at x=0.3."""
        def f(x): return (x[0] - 0.3) ** 2
        cheb = ChebyshevApproximation(f, [(-1, 1)], [10])
        cheb.build(verbose=False)
        val, loc = cheb.minimize()
        assert abs(val - 0.0) < 1e-10
        assert abs(loc - 0.3) < 1e-10

    def test_optimize_1d_quadratic_max_unchanged(self):
        """max of -(x-0.3)^2 + 5 on [-1,1] is 5 at x=0.3."""
        def f(x): return -(x[0] - 0.3) ** 2 + 5.0
        cheb = ChebyshevApproximation(f, [(-1, 1)], [10])
        cheb.build(verbose=False)
        val, loc = cheb.maximize()
        assert abs(val - 5.0) < 1e-10
        assert abs(loc - 0.3) < 1e-10

    def test_optimize_1d_endpoint_min(self):
        """Linear x on [0,1] — min at x=0 (endpoint, no critical points)."""
        def f(x): return x[0]
        cheb = ChebyshevApproximation(f, [(0, 1)], [5])
        cheb.build(verbose=False)
        val, loc = cheb.minimize()
        assert abs(val - 0.0) < 1e-10
        assert abs(loc - 0.0) < 1e-10


@pytest.mark.parametrize(
    "kind", [ChebyshevApproximation, ChebyshevSpline, ChebyshevSlider, ChebyshevTT]
)
def test_bounds_follow_the_dimension_permutation(kind):
    options = {
        ChebyshevSpline: {"knots": [[0.3], [0.4], []]},
        ChebyshevSlider: {"partition": [[0], [1], [2]], "pivot_point": [0.5] * 3},
    }
    model = kind(lambda x: x[0], [[0, 1]] * 3, [5, 5, 3], **options.get(kind, {}))
    model.build(verbose=False, **({"method": "svd"} if kind is ChebyshevTT else {}))
    # Integral of x over [0,1] x [0,1/2] = (1/2)(1/2).
    for dims, bounds in [([0, 1], [(0, 1), (0, 0.5)]), ([1, 0], [(0, 0.5), (0, 1)])]:
        assert model.integrate(dims, bounds).eval([0.7]) == pytest.approx(0.25, abs=1e-12)


def test_spline_gate_with_unequal_pieces_and_node_counts():
    # f = X * I(Y > 1/2), E[X]=0. The gate is open with probability p=1/4.
    # Var(E[f|X])/Var(f) = p²/p, Var(E[f|Y]) = 0.
    s = ChebyshevSpline(
        lambda x: x[0] if x[1] > 0.5 else 0.0,
        [[-1, 1]] * 2,
        [[5], [3, 6]],
        [[], [0.5]],
    )
    s.build(verbose=False)
    result = s.sobol_indices()
    assert result["first_order"] == pytest.approx({0: 0.25, 1: 0}, abs=1e-12)
    assert result["total_order"] == pytest.approx({0: 1, 1: 0.75}, abs=1e-12)


def test_partial_integral_keeps_the_middle_coordinate():
    tt = ChebyshevTT(lambda x: x[0] + x[1], [[0, 1]] * 3, [4] * 3)
    tt.build(verbose=False, method="svd")
    result = tt.integrate([2, 0], [(0, 0.5), None])
    assert result.eval([0.3]) == pytest.approx((0.5 + 0.3) / 2, abs=1e-12)


def test_bounds_pair_with_dims_as_given():
    a = ChebyshevApproximation(lambda p: p[0] + p[1], [[0, 1], [2, 4], [5, 6]], [4, 4, 3])
    a.build(verbose=False)
    axes = [1, 0]
    bounds = [(2, 3), (0, 0.5)]
    assert a.integrate(axes, bounds).eval([5.5]) == pytest.approx(1.375, abs=1e-12)
    assert axes == [1, 0]
    assert bounds == [(2, 3), (0, 0.5)]
    with pytest.raises(ValueError, match="bounds length"):
        a.integrate(axes, bounds[:1])


def built(model, **options):
    model.build(verbose=False, **options)
    return model


@pytest.mark.parametrize("bounds", [None, [(-0.5, 0.25)]])
def test_automatic_spline_integrates_over_one_axis(bounds):
    def f(x):
        return math.exp(x[0]) if x[1] < 0 else math.exp(x[0]) * math.sin(12 * x[0])

    spline = built(
        ChebyshevSpline(f, [[-1, 1]] * 2, knots=[[], [0.0]], error_threshold=1e-8)
    )
    assert len({tuple(p.n_nodes) for p in spline._pieces}) == 2
    below, above = (1, 1) if bounds is None else (0.5, 0.25)
    result = spline.integrate(dims=[1], bounds=bounds)
    for x in (-0.9, 0.1, 0.7):
        exact = math.exp(x) * (below + above * math.sin(12 * x))
        assert result.eval([x], [0]) == pytest.approx(exact, abs=1e-7)


@pytest.mark.parametrize("kind", ["dense", "spline"])
def test_close_roots_on_a_narrow_domain_are_kept(kind):
    roots = [3.0e-10, 3.5e-10]

    def f(x):
        return (x[0] - roots[0]) * (x[0] - roots[1]) * 1e20

    if kind == "dense":
        model = ChebyshevApproximation(f, [[0, 1e-9]], [6])
    else:
        model = ChebyshevSpline(f, [[0, 1e-9]], [6], [[6e-10]])
    assert built(model).roots() == pytest.approx(roots, rel=1e-6)


class TestCrossClassIntegrateConsistency:
    def test_approx_vs_tt_separable(self):
        """Same separable function fit by Approximation and TT integrate equally."""
        def f(x):
            return math.sin(x[0]) * math.cos(x[1])

        domain = [[-1, 1]] * 2
        cheb = ChebyshevApproximation(f, domain, [12, 12])
        cheb.build(verbose=False)
        tt = ChebyshevTT(f, domain, [12, 12])
        tt.build(verbose=False)
        a = cheb.integrate()
        b = tt.integrate()
        assert a == pytest.approx(b, abs=1e-8)

    def test_approx_vs_slider_additive(self):
        """Additive function: Approximation and Slider integrate equally."""
        def f(x):
            return math.sin(x[0]) + math.cos(x[1])

        domain = [[-1, 1]] * 2
        cheb = ChebyshevApproximation(f, domain, [10, 10])
        cheb.build(verbose=False)
        slider = ChebyshevSlider(
            f, domain, [10, 10], partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        a = cheb.integrate()
        b = slider.integrate()
        assert a == pytest.approx(b, abs=1e-6)

    def test_unit_volume_normalization_all_classes(self):
        """Constant 1 integrates to vol(D) on all four classes."""
        def f(x):
            return 1.0

        domain = [[0, 2], [0, 3]]
        expected = 2.0 * 3.0  # = 6.0

        cheb = ChebyshevApproximation(f, domain, [4, 4])
        cheb.build(verbose=False)
        assert cheb.integrate() == pytest.approx(expected, abs=1e-10)

        spl = ChebyshevSpline(f, domain, [4, 4])
        spl.build(verbose=False)
        assert spl.integrate() == pytest.approx(expected, abs=1e-10)

        slider = ChebyshevSlider(
            f, domain, [4, 4], partition=[[0], [1]], pivot_point=[1.0, 1.5],
        )
        slider.build(verbose=False)
        assert slider.integrate() == pytest.approx(expected, abs=1e-10)

        tt = ChebyshevTT(f, domain, [4, 4])
        tt.build(verbose=False)
        assert tt.integrate() == pytest.approx(expected, abs=1e-10)

    def test_partial_integrate_then_eval(self):
        """Partial integrate result is evaluable."""
        def f(x):
            return x[0] * x[1] + x[0]

        tt = ChebyshevTT(f, [[-1, 1]] * 2, [6, 6])
        tt.build(verbose=False)
        # ∫_{-1}^{1} (x*y + x) dx = 0 + 0 = 0 → result is 0 for all y
        result_tt = tt.integrate(dims=[0])
        assert result_tt.eval([0.5]) == pytest.approx(0.0, abs=1e-10)


class TestCrossClassCalculusConsistency:
    """Slider/TT roots/min/max must match ChebyshevApproximation on the
    same function to ~1e-9."""

    def test_slider_matches_approx_roots(self):
        """Same quadratic, same nodes — Slider.roots == Approx.roots."""
        def f(x): return x[0] ** 2 - 0.25
        cheb = ChebyshevApproximation(f, [(-1, 1)], [10])
        slider = ChebyshevSlider(
            f, domain=[(-1, 1)], n_nodes=[10],
            partition=[[0]], pivot_point=[0.0],
        )
        cheb.build(verbose=False)
        slider.build(verbose=False)
        np.testing.assert_array_almost_equal(
            sorted(cheb.roots()), sorted(slider.roots()), decimal=10
        )

    def test_tt_matches_approx_roots(self):
        """Same quadratic — TT.roots == Approx.roots."""
        def f(x): return x[0] ** 2 - 0.25
        cheb = ChebyshevApproximation(f, [(-1, 1)], [10])
        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[10])
        cheb.build(verbose=False)
        tt.build(verbose=False)
        np.testing.assert_array_almost_equal(
            sorted(cheb.roots()), sorted(tt.roots()), decimal=9
        )

    def test_slider_matches_approx_minmax_2d(self):
        """2-D function — Slider min/max == Approx min/max with same fixed."""
        def f(x): return (x[0] - 0.2) ** 2 + (x[1] - 0.1) ** 2
        cheb = ChebyshevApproximation(f, [(-1, 1), (-1, 1)], [9, 9])
        slider = ChebyshevSlider(
            f, domain=[(-1, 1), (-1, 1)], n_nodes=[9, 9],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        cheb.build(verbose=False)
        slider.build(verbose=False)
        v_c, l_c = cheb.minimize(dim=0, fixed={1: 0.1})
        v_s, l_s = slider.minimize(dim=0, fixed={1: 0.1})
        assert abs(v_c - v_s) < 1e-9
        assert abs(l_c - l_s) < 1e-9

    def test_tt_matches_approx_minmax_3d(self):
        """3-D — TT min/max == Approx min/max with same fixed."""
        def f(x): return (x[0] - 0.3) ** 2 + (x[1] + 0.1) ** 2 + x[2]
        cheb = ChebyshevApproximation(f, [(-1, 1)] * 3, [7, 7, 7])
        tt = ChebyshevTT(f, domain=[(-1, 1)] * 3, n_nodes=[7, 7, 7])
        cheb.build(verbose=False)
        tt.build(verbose=False)
        v_c, l_c = cheb.maximize(dim=0, fixed={1: 0.0, 2: 0.5})
        v_t, l_t = tt.maximize(dim=0, fixed={1: 0.0, 2: 0.5})
        assert abs(v_c - v_t) < 1e-7
        assert abs(l_c - l_t) < 1e-7


def test_root_just_outside_the_domain_is_not_reported():
    model = ChebyshevApproximation(lambda x: 1 + 1e11 * x[0], [[0, 1]], [4]).build()
    assert len(model.roots()) == 0
    jump = ChebyshevSpline(
        lambda x: 1 - 1e11 * x[0] if x[0] < 0 else 2, [[-1, 1]], [4], [[0]]
    ).build()
    assert len(jump.roots()) == 0


@pytest.mark.parametrize("lo, hi", [(0.2, 1), (-1, 0.2)])
def test_root_on_the_edge_is_reported_inside_the_domain(lo, hi):
    model = ChebyshevApproximation(lambda x: x[0] - 0.2, [[lo, hi]], [4]).build()
    (root,) = model.roots()
    assert root == pytest.approx(0.2, abs=1e-15)
    assert model.eval([root]) == pytest.approx(0, abs=1e-15)


@pytest.mark.parametrize("bounds", [(2e-15, 3e-15), (-3e-15, -2e-15)])
def test_integral_outside_a_narrow_domain_is_rejected(bounds):
    model = ChebyshevApproximation(lambda x: 1.0, [[0, 1e-15]], [4]).build()
    with pytest.raises(ValueError, match="outside domain"):
        model.integrate(bounds=[bounds])


@pytest.mark.parametrize("knots", [[0.0], [-1e-11, 0.0, 1e-11]])
def test_roots_on_both_sides_of_a_knot_are_kept(knots):
    # A V with its tip at the knot and crossings 5e-12 away on either side.
    spline = ChebyshevSpline(
        lambda p: min(abs(p[0]) - 5e-12, 5e-12 if len(knots) > 1 else 1), [[-1, 1]], [4], knots=[knots]
    ).build()
    assert spline.roots() == pytest.approx([-5e-12, 5e-12], abs=1e-15)


@pytest.mark.parametrize("gap", [0.0, 1e-12, -1e-12])
def test_root_at_a_knot_is_found_once(gap):
    # The pieces miss each other by about the error of a good fit.
    spline = ChebyshevSpline(
        lambda p: math.sin(p[0] - 1) + (gap if p[0] < 1 else -gap), [[0, 3]], [14], knots=[[1.0]]
    ).build()
    assert spline.roots() == pytest.approx([1.0], abs=1e-11)


@pytest.mark.parametrize(
    "function, knots, expected",
    [
        (lambda p: (p[0] - 100) * abs(p[0] - 100), [100], [100.0]),  # a flat crossing
        (lambda p: max(p[0] - 100, 0.0), [90, 100], [100.0]),  # the knot at 90 lies in the zero part
        (lambda p: float(p[0] > 100), [100], []),  # a jump away from zero is not a crossing
    ],
)
def test_roots_when_the_value_at_a_knot_is_zero(function, knots, expected):
    spline = ChebyshevSpline(function, [[80, 120]], [3], knots=[knots]).build()
    assert spline.roots().tolist() == expected


def test_one_root_per_crossing_with_many_knots():
    # Each piece misses the knot by rounding, which is large next to a short piece of a long domain.
    spline = ChebyshevSpline(
        lambda p: math.sin(math.pi * p[0]), [[0.5, 20.5]], [11], knots=[list(range(1, 21))]
    ).build()
    assert spline.roots() == pytest.approx(range(1, 21), abs=1e-9)


def _models_on(domain, function):
    """The same function as every class, with the other input on [0, 1]."""
    domain = [domain, [0, 1]]
    return [
        ChebyshevApproximation(function, domain, [6, 2]).build(),
        ChebyshevSpline(function, domain, [6, 2], knots=[[], [0.5]]).build(),
        ChebyshevSlider(function, domain, [6, 2], [[0], [1]], [domain[0][0], 0.5]).build(),
        ChebyshevTT(function, domain, [6, 2]).build(),
    ]


def test_integral_over_a_narrow_window_keeps_its_digits():
    for model in _models_on([0, 1e12], lambda p: 1.0):
        assert model.integrate(bounds=[(0, 1), None]) == pytest.approx(1, rel=1e-14)
        partial = model.integrate(dims=[0], bounds=[(5e11, 5e11 + 1)])
        assert partial.eval([0.3]) == pytest.approx(1, rel=1e-14)
    # The function reaches 1e12, so its rounding error is about 1e-4. The integral is 5e11 + 1/2.
    for model in _models_on([0, 1e12], lambda p: p[0]):
        window = model.integrate(bounds=[(5e11, 5e11 + 1), None])
        assert window == pytest.approx(5e11 + 0.5, abs=5e-3)
