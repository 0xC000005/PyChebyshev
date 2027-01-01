"""Integrals, roots and extrema of tensor trains."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevTT,
)
from pychebyshev._calculus import _integrate_tt_along_dim


class TestIntegrateTTAlongDim:
    def test_contract_single_core(self):
        """Contracting a (1, n, 1) core along its node axis with weights
        returns a (1, 1) matrix."""
        # Rank-1 core, n=4 nodes, values [1, 2, 3, 4]
        core = np.array([[[1.0], [2.0], [3.0], [4.0]]])  # shape (1, 4, 1)
        weights = np.array([0.25, 0.25, 0.25, 0.25])  # uniform
        result = _integrate_tt_along_dim(core, weights)
        # Expected: 1*0.25 + 2*0.25 + 3*0.25 + 4*0.25 = 2.5
        assert result.shape == (1, 1)
        np.testing.assert_allclose(result, [[2.5]])

    def test_contract_higher_rank_core(self):
        """Contracting a (2, 3, 2) core preserves the rank dimensions."""
        rng = np.random.default_rng(42)
        core = rng.standard_normal((2, 3, 2))
        weights = np.array([0.5, 0.25, 0.25])
        result = _integrate_tt_along_dim(core, weights)
        assert result.shape == (2, 2)
        # Manual check
        expected = (
            core[:, 0, :] * 0.5 + core[:, 1, :] * 0.25 + core[:, 2, :] * 0.25
        )
        np.testing.assert_allclose(result, expected)

    def test_contract_n_nodes_one(self):
        """A core with n=1 (singleton dim) integrates to weights[0] * core[:,0,:]."""
        core = np.array([[[3.0, 4.0]]])  # shape (1, 1, 2)
        weights = np.array([2.0])
        result = _integrate_tt_along_dim(core, weights)
        np.testing.assert_allclose(result, [[6.0, 8.0]])


class TestTTFullIntegrate:
    def test_separable_function(self):
        """f(x, y) = sin(x) * cos(y) over [-1, 1]^2.

        ∫∫ sin(x)cos(y) dx dy = [−cos(x)]_{-1}^{1} · [sin(y)]_{-1}^{1}
                              = (−cos(1) + cos(−1)) · (sin(1) − sin(−1))
                              = 0 · (2 sin(1)) = 0
        """
        def f(x):
            return math.sin(x[0]) * math.cos(x[1])

        tt = ChebyshevTT(f, [[-1, 1], [-1, 1]], [12, 12])
        tt.build(verbose=False)
        result = tt.integrate()  # full integration over all dims
        assert result == pytest.approx(0.0, abs=1e-8)

    def test_constant_function(self):
        """f(x) = 7 over [0, 2] × [0, 3] integrates to 7 × 6 = 42."""
        def f(x):
            return 7.0

        tt = ChebyshevTT(f, [[0, 2], [0, 3]], [4, 4])
        tt.build(verbose=False)
        result = tt.integrate()
        assert result == pytest.approx(42.0, abs=1e-10)

    def test_against_scipy_nquad(self):
        """5-D separable function vs scipy.integrate.nquad."""
        from scipy.integrate import nquad

        def f_scalar(x):
            return math.exp(-(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 + x[4] ** 2))

        domain = [[-1, 1]] * 5
        tt = ChebyshevTT(f_scalar, domain, [10] * 5)
        tt.build(verbose=False)
        cheb_result = tt.integrate()

        def f_nquad(*args):
            return math.exp(-sum(a ** 2 for a in args))

        scipy_result, _ = nquad(f_nquad, domain)
        assert cheb_result == pytest.approx(scipy_result, rel=1e-4)


class TestTTPartialIntegrate:
    def test_returns_tt_with_correct_dim(self):
        def f(x):
            return x[0] + x[1] + x[2]

        tt = ChebyshevTT(f, [[-1, 1]] * 3, [6, 6, 6])
        tt.build(verbose=False)
        result = tt.integrate(dims=[1])
        assert isinstance(result, ChebyshevTT)
        assert result.num_dimensions == 2
        assert result.n_nodes == [6, 6]

    def test_partial_consistent_with_consecutive(self):
        """integrate([0, 1]) should equal integrate([1]).integrate([0])."""
        def f(x):
            return math.sin(x[0]) * math.cos(x[1]) * (1 + x[2] ** 2)

        tt1 = ChebyshevTT(f, [[-1, 1]] * 3, [10, 10, 10])
        tt1.build(verbose=False)
        tt2 = ChebyshevTT(f, [[-1, 1]] * 3, [10, 10, 10])
        tt2.build(verbose=False)

        # Two-shot
        joint = tt1.integrate(dims=[0, 1])
        # One-at-a-time (note dim re-indexing after first integrate)
        step1 = tt2.integrate(dims=[1])  # surviving dims = [0, 2]; new dim 1 was original dim 2
        step2 = step1.integrate(dims=[0])  # integrate over original dim 0

        # joint and step2 should both be functions of original dim 2
        x_test = 0.3
        np.testing.assert_allclose(
            joint.eval([x_test]),
            step2.eval([x_test]),
            atol=1e-8,
        )

    def test_endpoint_dim_left(self):
        """Integrate over dim 0 (no left neighbor)."""
        def f(x):
            return x[0] * x[1]

        tt = ChebyshevTT(f, [[-1, 1]] * 2, [4, 6])
        tt.build(verbose=False)
        result = tt.integrate(dims=[0])
        assert isinstance(result, ChebyshevTT)
        # ∫_{-1}^{1} x dx = 0, so result(y) ≈ 0 for all y
        assert result.eval([0.5]) == pytest.approx(0.0, abs=1e-10)

    def test_endpoint_dim_right(self):
        """Integrate over last dim (no right neighbor)."""
        def f(x):
            return x[0] * x[1]

        tt = ChebyshevTT(f, [[-1, 1]] * 2, [6, 4])
        tt.build(verbose=False)
        result = tt.integrate(dims=[1])
        # ∫_{-1}^{1} y dy = 0, so result(x) ≈ 0
        assert result.eval([0.5]) == pytest.approx(0.0, abs=1e-10)


class TestTTIntegrateBoundsAndValidation:
    def test_with_sub_interval_bounds(self):
        """∫_0^1 x dx = 0.5 over [-1, 1]."""
        def f(x):
            return x[0]

        tt = ChebyshevTT(f, [[-1, 1]], [4])
        tt.build(verbose=False)
        result = tt.integrate(bounds=[(0.0, 1.0)])
        assert result == pytest.approx(0.5, abs=1e-10)

    def test_sub_interval_away_from_the_origin(self):
        """Integrating x²y over x in [3, 4] at y = 2 gives 74/3."""
        tt = ChebyshevTT(lambda x: x[0] ** 2 * x[1], [[2, 5], [1, 3]], [5, 4])
        tt.build(verbose=False)
        result = tt.integrate(dims=[0], bounds=[(3, 4)])
        assert result.eval([2]) == pytest.approx(74 / 3, abs=1e-9)

    def test_validation_dims_oob(self):
        def f(x):
            return x[0]

        tt = ChebyshevTT(f, [[-1, 1]] * 2, [4, 4])
        tt.build(verbose=False)
        with pytest.raises(ValueError, match="out-of-range"):
            tt.integrate(dims=[5])

    def test_validation_bounds_outside_domain(self):
        def f(x):
            return x[0]

        tt = ChebyshevTT(f, [[-1, 1]], [4])
        tt.build(verbose=False)
        with pytest.raises(ValueError):
            tt.integrate(dims=[0], bounds=[(-2.0, 2.0)])

    def test_validation_bounds_length_mismatch(self):
        def f(x):
            return x[0]

        tt = ChebyshevTT(f, [[-1, 1]] * 2, [4, 4])
        tt.build(verbose=False)
        with pytest.raises(ValueError):
            tt.integrate(dims=[0], bounds=[(0, 1), (0, 1)])  # 2 bounds, 1 dim

    def test_dims_order_invariance(self):
        """integrate(dims=[0, 1]) == integrate(dims=[1, 0])."""
        def f(x):
            return math.sin(x[0]) + math.cos(x[1]) + x[2]

        tt = ChebyshevTT(f, [[-1, 1]] * 3, [10, 10, 4])
        tt.build(verbose=False)
        a = tt.integrate(dims=[0, 1]).eval([0.3])
        # Re-build to get an independent TT
        tt2 = ChebyshevTT(f, [[-1, 1]] * 3, [10, 10, 4])
        tt2.build(verbose=False)
        b = tt2.integrate(dims=[1, 0]).eval([0.3])
        assert a == pytest.approx(b, abs=1e-10)

    def test_works_after_method_svd(self):
        def f(x):
            return x[0] * x[1]

        tt = ChebyshevTT(f, [[-1, 1]] * 2, [6, 6])
        tt.build(verbose=False, method="svd")
        result = tt.integrate()
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_serialization_round_trip(self, tmp_path):
        def f(x):
            return x[0] * x[1]

        tt = ChebyshevTT(f, [[-1, 1]] * 2, [6, 6])
        tt.build(verbose=False)
        result = tt.integrate(dims=[0])
        path = tmp_path / "result.pkl"
        result.save(str(path))
        loaded = ChebyshevTT.load(str(path))
        assert loaded.eval([0.5]) == pytest.approx(result.eval([0.5]), abs=1e-12)

    def test_out_of_domain_error_uses_user_frame_dim(self):
        """Issue #20: error message must reference the user-frame dim
        the user passed, not the storage-frame index."""
        def f(x): return x[0] + x[1] + x[2]
        tt = ChebyshevTT(
            f, domain=[(-1, 1), (-2, 2), (-3, 3)], n_nodes=[5, 5, 5],
        )
        tt.build(verbose=False)
        tt_reordered = tt.reorder([2, 0, 1])
        # User passes dims=[1] (user-frame dim 1, range [-2, 2]).
        # Pre-fix: error would reference dim 2 (storage position).
        with pytest.raises(ValueError) as exc_info:
            tt_reordered.integrate(dims=[1], bounds=[(5.0, 6.0)])
        msg = str(exc_info.value)
        assert "dim 1" in msg, f"Error message references wrong dim: {msg}"


class TestTTTo1DChebyshev:
    """TT._to_1d_chebyshev: build a 1-D ChebyshevApproximation from
    a 1-D TT via to_dense()."""

    def test_to_1d_chebyshev_recovers_function(self):
        """1-D TT built from f(x) = x^3, _to_1d_chebyshev returns
        a 1-D Approximation with the same values."""
        def f(x): return x[0] ** 3
        tt = ChebyshevTT(
            f, domain=[(-1, 1)], n_nodes=[7],
        )
        tt.build(verbose=False)
        cheb_1d = tt._to_1d_chebyshev(tt)
        for x in np.linspace(-0.9, 0.9, 11):
            expected = x ** 3
            got = float(cheb_1d.eval([float(x)], derivative_order=[0]))
            assert abs(got - expected) < 1e-9, f"x={x}: got {got}, expected {expected}"

    def test_to_1d_chebyshev_preserves_domain_and_n_nodes(self):
        """The 1-D Approximation has the same domain and n_nodes as input."""
        def f(x): return x[0]
        tt = ChebyshevTT(
            f, domain=[(-2.5, 3.5)], n_nodes=[9],
        )
        tt.build(verbose=False)
        cheb_1d = tt._to_1d_chebyshev(tt)
        assert cheb_1d.num_dimensions == 1
        assert abs(cheb_1d.domain[0][0] - (-2.5)) < 1e-12
        assert abs(cheb_1d.domain[0][1] - 3.5) < 1e-12
        assert cheb_1d.n_nodes[0] == 9


class TestTTRoots:
    """Tests for ChebyshevTT.roots()."""

    def test_roots_quadratic_1d(self):
        """1-D TT: roots of x^2 - 0.25 on [-1,1] are {-0.5, 0.5}."""
        def f(x): return x[0] ** 2 - 0.25
        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[10])
        tt.build(verbose=False)
        roots = tt.roots()
        assert len(roots) == 2
        for r, e in zip(roots, [-0.5, 0.5]):
            assert abs(r - e) < 1e-9

    def test_roots_no_roots_1d(self):
        """1-D TT: exp(x) on [0,1] has no roots."""
        def f(x): return math.exp(x[0])
        tt = ChebyshevTT(f, domain=[(0, 1)], n_nodes=[10])
        tt.build(verbose=False)
        roots = tt.roots()
        assert len(roots) == 0

    def test_roots_2d_fixed(self):
        """2-D TT: f(x,y) = x - y, with y fixed at 0.3, root at x=0.3."""
        def f(x): return x[0] - x[1]
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5])
        tt.build(verbose=False)
        roots = tt.roots(dim=0, fixed={1: 0.3})
        assert len(roots) == 1
        assert abs(roots[0] - 0.3) < 1e-9

    def test_roots_3d_fixed(self):
        """3-D TT: f(x,y,z) = x*y - z, with y=2, z=0.5, root at x=0.25."""
        def f(x): return x[0] * x[1] - x[2]
        tt = ChebyshevTT(
            f, domain=[(-1, 1), (1, 3), (-1, 1)], n_nodes=[7, 7, 7],
        )
        tt.build(verbose=False)
        roots = tt.roots(dim=0, fixed={1: 2.0, 2: 0.5})
        assert len(roots) == 1
        assert abs(roots[0] - 0.25) < 1e-8

    def test_roots_missing_fixed_raises(self):
        def f(x): return x[0] + x[1]
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5])
        tt.build(verbose=False)
        with pytest.raises(ValueError):
            tt.roots(dim=0)

    def test_roots_fixed_out_of_domain_raises(self):
        def f(x): return x[0] + x[1]
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5])
        tt.build(verbose=False)
        with pytest.raises(ValueError):
            tt.roots(dim=0, fixed={1: 5.0})

    def test_roots_before_build_raises(self):
        def f(x): return x[0]
        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[5])
        with pytest.raises(RuntimeError, match="build"):
            tt.roots()


class TestTTMinimize:
    """Tests for ChebyshevTT.minimize()."""

    def test_minimize_quadratic_1d(self):
        def f(x): return (x[0] - 0.3) ** 2 + 1.0
        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[10])
        tt.build(verbose=False)
        val, loc = tt.minimize()
        assert abs(val - 1.0) < 1e-10
        assert abs(loc - 0.3) < 1e-10

    def test_minimize_constant(self):
        def f(x): return 5.0
        tt = ChebyshevTT(f, domain=[(-2, 4)], n_nodes=[5])
        tt.build(verbose=False)
        val, _ = tt.minimize()
        assert abs(val - 5.0) < 1e-10

    def test_minimize_2d_fixed(self):
        def f(x): return (x[0] - 0.5) ** 2 + x[1]
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[8, 8])
        tt.build(verbose=False)
        val, loc = tt.minimize(dim=0, fixed={1: 0.0})
        assert abs(val - 0.0) < 1e-9
        assert abs(loc - 0.5) < 1e-9

    def test_minimize_endpoint(self):
        """Linear x on [0,1] — min at x=0."""
        def f(x): return x[0]
        tt = ChebyshevTT(f, domain=[(0, 1)], n_nodes=[5])
        tt.build(verbose=False)
        val, loc = tt.minimize()
        assert abs(val - 0.0) < 1e-9
        assert abs(loc - 0.0) < 1e-9

    def test_minimize_missing_fixed_raises(self):
        def f(x): return x[0] + x[1]
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5])
        tt.build(verbose=False)
        with pytest.raises(ValueError):
            tt.minimize(dim=0)

    def test_minimize_before_build_raises(self):
        def f(x): return x[0]
        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[5])
        with pytest.raises(RuntimeError, match="build"):
            tt.minimize()


class TestTTMaximize:
    """Tests for ChebyshevTT.maximize()."""

    def test_maximize_quadratic_1d(self):
        def f(x): return -(x[0] - 0.3) ** 2 + 5.0
        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[10])
        tt.build(verbose=False)
        val, loc = tt.maximize()
        assert abs(val - 5.0) < 1e-10
        assert abs(loc - 0.3) < 1e-10

    def test_maximize_constant(self):
        def f(x): return 7.0
        tt = ChebyshevTT(f, domain=[(-2, 4)], n_nodes=[5])
        tt.build(verbose=False)
        val, _ = tt.maximize()
        assert abs(val - 7.0) < 1e-10

    def test_maximize_2d_fixed(self):
        def f(x): return -(x[0] - 0.5) ** 2 + x[1]
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[8, 8])
        tt.build(verbose=False)
        val, loc = tt.maximize(dim=0, fixed={1: 1.0})
        assert abs(val - 1.0) < 1e-9
        assert abs(loc - 0.5) < 1e-9

    def test_maximize_endpoint(self):
        def f(x): return x[0]
        tt = ChebyshevTT(f, domain=[(0, 1)], n_nodes=[5])
        tt.build(verbose=False)
        val, loc = tt.maximize()
        assert abs(val - 1.0) < 1e-9
        assert abs(loc - 1.0) < 1e-9

    def test_maximize_missing_fixed_raises(self):
        def f(x): return x[0] + x[1]
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[5, 5])
        tt.build(verbose=False)
        with pytest.raises(ValueError):
            tt.maximize(dim=0)

    def test_maximize_before_build_raises(self):
        def f(x): return x[0]
        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[5])
        with pytest.raises(RuntimeError, match="build"):
            tt.maximize()


class TestTTCalculusCrossFeature:
    """Cross-feature integration tests for TT roots/min/max."""

    def test_roots_after_with_auto_order(self):
        """with_auto_order builds a TT with potentially non-identity _dim_order;
        roots in user-frame must still find the correct values."""
        # Function with known root structure along dim 0
        def f(x): return (x[0] - 0.4) * (1.0 + 0.1 * x[1] + 0.2 * x[2])
        tt = ChebyshevTT.with_auto_order(
            f, domain=[(-1, 1)] * 3, n_nodes=[10, 10, 10],
            n_trials=3,
        )
        # Whatever the storage order, user-frame dim=0 should yield root at 0.4
        roots = tt.roots(dim=0, fixed={1: 0.0, 2: 0.0})
        assert len(roots) == 1
        assert abs(roots[0] - 0.4) < 1e-8

    def test_minimize_after_reorder(self):
        """Explicit reorder([2, 0, 1]) preserves user-frame minimize results."""
        def f(x): return (x[0] - 0.2) ** 2 + x[1] ** 2 + x[2] ** 2
        tt = ChebyshevTT(
            f, domain=[(-1, 1)] * 3, n_nodes=[8, 8, 8],
        )
        tt.build(verbose=False)
        tt_reordered = tt.reorder([2, 0, 1])
        val, loc = tt_reordered.minimize(dim=0, fixed={1: 0.0, 2: 0.0})
        # f(0.2, 0, 0) = 0
        assert abs(val - 0.0) < 1e-7
        assert abs(loc - 0.2) < 1e-7

    def test_maximize_after_extrude(self):
        """Extrude a 1-D TT to 2-D; max along original dim still works."""
        def f(x): return -(x[0] - 0.3) ** 2 + 5.0
        tt_1d = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[10])
        tt_1d.build(verbose=False)
        tt_2d = tt_1d.extrude([(1, (-1.0, 1.0), 5)])
        val, loc = tt_2d.maximize(dim=0, fixed={1: 0.5})
        assert abs(val - 5.0) < 1e-9
        assert abs(loc - 0.3) < 1e-9

    def test_roots_after_slice(self):
        """Slice a 3-D TT to 2-D, then roots along surviving dim."""
        def f(x): return x[0] * x[1] - 0.1 + 0.0 * x[2]
        tt = ChebyshevTT(
            f, domain=[(-1, 1), (0.5, 1.5), (-1, 1)],
            n_nodes=[7, 7, 7],
        )
        tt.build(verbose=False)
        tt_2d = tt.slice([(2, 0.0)])
        # f(x, 0.5, 0) = 0.5*x - 0.1 = 0 at x = 0.2
        roots = tt_2d.roots(dim=0, fixed={1: 0.5})
        assert len(roots) == 1
        assert abs(roots[0] - 0.2) < 1e-8

    def test_minimize_after_algebra(self):
        """TT built via algebra (e.g. tt + 2*other) — minimize still works."""
        def f(x): return x[0]
        def g(x): return -x[0]
        tf = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[5])
        tg = ChebyshevTT(g, domain=[(-1, 1)], n_nodes=[5])
        tf.build(verbose=False)
        tg.build(verbose=False)
        # h(x) = f(x) + 2*g(x) = x - 2x = -x; min on [-1,1] is -1 at x=1
        h = tf + 2.0 * tg
        val, loc = h.minimize()
        assert abs(val - (-1.0)) < 1e-10
        assert abs(loc - 1.0) < 1e-10

    def test_save_load_round_trip_preserves_roots(self):
        """Pickle round-trip preserves TT.roots()."""
        import pickle
        def f(x): return x[0] ** 2 - 0.25
        tt = ChebyshevTT(f, domain=[(-1, 1)], n_nodes=[10])
        tt.build(verbose=False)
        roots_before = tt.roots()
        data = pickle.dumps(tt)
        tt_loaded = pickle.loads(data)
        roots_after = tt_loaded.roots()
        np.testing.assert_array_almost_equal(roots_before, roots_after, decimal=10)

    def test_roots_non_uniform_domain_after_reorder(self):
        """Non-uniform domain + reorder: fixed= must validate against
        user-frame domain, and roots must be in user-frame coordinates."""
        # f(x, y, z) = (x - 0.4) (1 + 0*y + 0*z)
        # User-frame dim 0: domain [-1, 1], root at x=0.4
        # User-frame dim 1: domain [-2, 2]
        # User-frame dim 2: domain [-3, 3]
        def f(x): return (x[0] - 0.4) * (1.0 + 0.0 * x[1] + 0.0 * x[2])
        tt = ChebyshevTT(
            f, domain=[(-1, 1), (-2, 2), (-3, 3)], n_nodes=[8, 8, 8],
        )
        tt.build(verbose=False)
        tt_reordered = tt.reorder([2, 0, 1])
        # fixed[1] = 1.5 is valid in user-frame dim 1 ([-2, 2]).
        # In storage-frame after reorder([2,0,1]), storage dim 1 is original dim 0
        # with domain [-1, 1]; 1.5 would be out of that storage-frame range.
        # Pre-fix: validation against storage-frame raises misleading error.
        roots = tt_reordered.roots(dim=0, fixed={1: 1.5, 2: 0.0})
        assert len(roots) == 1
        assert abs(roots[0] - 0.4) < 1e-7

    def test_roots_non_uniform_domain_user_frame_out_of_range_raises(self):
        """A fixed value outside the user-frame domain must raise ValueError."""
        def f(x): return x[0] + x[1] + x[2]
        tt = ChebyshevTT(
            f, domain=[(-1, 1), (-2, 2), (-3, 3)], n_nodes=[5, 5, 5],
        )
        tt.build(verbose=False)
        tt_reordered = tt.reorder([2, 0, 1])
        # User-frame dim 1 has range [-2, 2]; passing 5.0 must fail
        with pytest.raises(ValueError, match="domain"):
            tt_reordered.roots(dim=0, fixed={1: 5.0, 2: 0.0})

    def test_minimize_non_uniform_domain_after_reorder(self):
        """Same non-uniform-domain pattern for minimize."""
        def f(x): return (x[0] - 0.3) ** 2 + 0.0 * x[1] + 0.0 * x[2]
        tt = ChebyshevTT(
            f, domain=[(-1, 1), (-2, 2), (-3, 3)], n_nodes=[8, 8, 8],
        )
        tt.build(verbose=False)
        tt_reordered = tt.reorder([2, 0, 1])
        val, loc = tt_reordered.minimize(dim=0, fixed={1: 1.5, 2: 0.0})
        assert abs(val - 0.0) < 1e-7
        assert abs(loc - 0.3) < 1e-7

    def test_maximize_non_uniform_domain_after_reorder(self):
        """Same non-uniform-domain pattern for maximize."""
        def f(x): return -(x[0] - 0.3) ** 2 + 0.0 * x[1] + 0.0 * x[2]
        tt = ChebyshevTT(
            f, domain=[(-1, 1), (-2, 2), (-3, 3)], n_nodes=[8, 8, 8],
        )
        tt.build(verbose=False)
        tt_reordered = tt.reorder([2, 0, 1])
        val, loc = tt_reordered.maximize(dim=0, fixed={1: 1.5, 2: 0.0})
        assert abs(val - 0.0) < 1e-7
        assert abs(loc - 0.3) < 1e-7
