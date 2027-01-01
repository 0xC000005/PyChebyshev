"""Tests for ChebyshevTT (Tensor Train Chebyshev interpolation)."""

import math
import os
import tempfile

import numpy as np
import pytest
from conftest import (
    _TT_5D_BS_DOMAIN,
    _bs_5d_func,
    _bs_call_delta,
    _bs_call_gamma,
    sin_sum_3d,
)

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevTT,
)

# ======================================================================
# Accuracy tests
# ======================================================================


class TestAccuracy:
    """Test approximation accuracy for various functions."""

    def test_1d_sin(self):
        """1D sin(x) — TT is trivially rank 1."""
        def f(x):
            return math.sin(x[0])

        tt = ChebyshevTT(f, [[-1, 1]], [11], max_rank=3)
        tt.build(verbose=False, method="svd")
        for x in [-0.9, -0.3, 0.0, 0.5, 0.99]:
            assert abs(tt.eval([x]) - math.sin(x)) < 1e-8

    def test_3d_sin_svd(self, tt_sin_3d_svd):
        """3D sin sum with TT-SVD — should be near-exact."""
        test_pts = [
            [0.5, 0.3, 0.1],
            [-0.7, 0.0, 0.8],
            [0.0, 0.0, 0.0],
            [0.99, -0.99, 0.5],
        ]
        for pt in test_pts:
            exact = sum(math.sin(xi) for xi in pt)
            approx = tt_sin_3d_svd.eval(pt)
            assert abs(approx - exact) < 1e-8, (
                f"SVD error {abs(approx - exact):.2e} at {pt}"
            )

    def test_3d_sin_cross(self, tt_sin_3d):
        """3D sin sum with TT-Cross — should match SVD quality."""
        test_pts = [
            [0.5, 0.3, 0.1],
            [-0.7, 0.0, 0.8],
            [0.99, -0.99, 0.5],
        ]
        for pt in test_pts:
            exact = sum(math.sin(xi) for xi in pt)
            approx = tt_sin_3d.eval(pt)
            assert abs(approx - exact) < 1e-6, (
                f"Cross error {abs(approx - exact):.2e} at {pt}"
            )

    def test_3d_polynomial(self):
        """x0^2*x1 + x2 — polynomial with known structure."""
        def f(x):
            return x[0]**2 * x[1] + x[2]

        tt = ChebyshevTT(f, [[-1, 1], [-1, 1], [-1, 1]], [7, 7, 7], max_rank=5)
        tt.build(verbose=False, method="svd")
        test_pts = [[0.5, 0.3, 0.1], [-0.8, 0.7, -0.5], [0.0, 1.0, -1.0]]
        for pt in test_pts:
            exact = pt[0]**2 * pt[1] + pt[2]
            approx = tt.eval(pt)
            assert abs(approx - exact) < 1e-8, (
                f"Poly error {abs(approx - exact):.2e} at {pt}"
            )

    def test_5d_bs_price(self, tt_bs_5d):
        """5D Black-Scholes: price error < 1%."""
        rng = np.random.default_rng(99)
        max_rel = 0.0
        for _ in range(30):
            pt = [rng.uniform(lo, hi) for lo, hi in _TT_5D_BS_DOMAIN]
            exact = _bs_5d_func(pt)
            approx = tt_bs_5d.eval(pt)
            if abs(exact) > 0.1:
                rel = abs(approx - exact) / abs(exact)
                max_rel = max(max_rel, rel)
        assert max_rel < 0.01, f"Max relative error {max_rel:.4e} exceeds 1%"


# ======================================================================
# Batch evaluation
# ======================================================================


class TestBatch:
    """Test vectorized batch evaluation."""

    def test_batch_matches_loop(self, tt_sin_3d):
        """eval_batch must match eval called in a loop."""
        rng = np.random.default_rng(77)
        pts = rng.uniform(-1, 1, size=(50, 3))
        batch = tt_sin_3d.eval_batch(pts)
        loop = np.array([tt_sin_3d.eval(list(p)) for p in pts])
        np.testing.assert_allclose(batch, loop, atol=1e-12)

    def test_batch_5d(self, tt_bs_5d):
        """Batch eval on 5D BS matches loop eval."""
        rng = np.random.default_rng(88)
        pts = np.column_stack([
            rng.uniform(lo, hi, size=20) for lo, hi in _TT_5D_BS_DOMAIN
        ])
        batch = tt_bs_5d.eval_batch(pts)
        loop = np.array([tt_bs_5d.eval(list(p)) for p in pts])
        np.testing.assert_allclose(batch, loop, atol=1e-12)


# ======================================================================
# Derivative tests
# ======================================================================


class TestDerivatives:
    """Test derivatives via eval_multi."""

    def test_delta(self, tt_bs_5d):
        """Delta vs analytical — error < 5%."""
        pt = [100.0, 100.0, 0.5, 0.25, 0.05]
        results = tt_bs_5d.eval_multi(pt, [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]])
        analytical = _bs_call_delta(S=100, K=100, T=0.5, r=0.05, sigma=0.25, q=0.02)
        rel_err = abs(results[1] - analytical) / abs(analytical)
        assert rel_err < 0.05, f"Delta rel error {rel_err:.2e}"

    def test_gamma(self, tt_bs_5d):
        """Gamma vs analytical — error < 10%."""
        pt = [100.0, 100.0, 0.5, 0.25, 0.05]
        results = tt_bs_5d.eval_multi(pt, [[2, 0, 0, 0, 0]])
        analytical = _bs_call_gamma(S=100, K=100, T=0.5, r=0.05, sigma=0.25, q=0.02)
        rel_err = abs(results[0] - analytical) / abs(analytical)
        assert rel_err < 0.10, f"Gamma rel error {rel_err:.2e}"

    def test_3d_sin_deriv(self, tt_sin_3d):
        """First derivative of sin(x0)+sin(x1)+sin(x2) ~ cos(x0)."""
        pt = [0.5, 0.3, 0.1]
        results = tt_sin_3d.eval_multi(pt, [[0, 0, 0], [1, 0, 0]])
        analytical_dx0 = math.cos(0.5)
        rel_err = abs(results[1] - analytical_dx0) / abs(analytical_dx0)
        assert rel_err < 0.01, f"dsin/dx0 rel error {rel_err:.2e}"


# ======================================================================
# Rank & structure
# ======================================================================


class TestStructure:
    """Test TT rank behavior and compression."""

    def test_separable_rank(self, tt_sin_3d_svd):
        """Separable sin sum should have TT rank <= 2 with SVD."""
        ranks = tt_sin_3d_svd.tt_ranks
        # Boundary ranks are 1, interior should be <= 2 for separable
        assert ranks[0] == 1
        assert ranks[-1] == 1
        for r in ranks[1:-1]:
            assert r <= 2, f"Interior rank {r} > 2 for separable function"

    def test_higher_rank_improves(self):
        """Higher max_rank should give lower error."""
        def f(x):
            return math.sin(x[0] * x[1]) + math.cos(x[2])

        errors = {}
        for mr in [3, 8]:
            tt = ChebyshevTT(f, [[-1, 1]] * 3, [11, 11, 11], max_rank=mr)
            tt.build(verbose=False, method="svd")
            errs = []
            rng = np.random.default_rng(42)
            for _ in range(20):
                pt = rng.uniform(-1, 1, size=3).tolist()
                exact = f(pt)
                approx = tt.eval(pt)
                errs.append(abs(approx - exact))
            errors[mr] = max(errs)
        assert errors[8] <= errors[3] + 1e-14, (
            f"rank 8 error {errors[8]:.2e} > rank 3 error {errors[3]:.2e}"
        )

    def test_compression_ratio_5d(self, tt_bs_5d):
        """5D TT should have compression_ratio > 1."""
        assert tt_bs_5d.compression_ratio > 1.0

    def test_tt_ranks_property(self, tt_sin_3d):
        """tt_ranks returns correct boundary ranks."""
        ranks = tt_sin_3d.tt_ranks
        assert ranks[0] == 1
        assert ranks[-1] == 1
        assert len(ranks) == 4  # d + 1


# ======================================================================
# Infrastructure
# ======================================================================


class TestInfrastructure:
    """Test build guards, serialization, printing."""

    def test_not_built_raises(self):
        """Operations before build() should raise RuntimeError."""
        tt = ChebyshevTT(sin_sum_3d, [[-1, 1]] * 3, [5, 5, 5])
        with pytest.raises(RuntimeError, match="build"):
            tt.eval([0.0, 0.0, 0.0])
        with pytest.raises(RuntimeError, match="build"):
            tt.eval_batch(np.zeros((1, 3)))
        with pytest.raises(RuntimeError, match="build"):
            tt.eval_multi([0.0, 0.0, 0.0], [[0, 0, 0]])
        with pytest.raises(RuntimeError, match="build"):
            _ = tt.tt_ranks
        with pytest.raises(RuntimeError, match="build"):
            tt.error_estimate()
        with pytest.raises(RuntimeError, match="build"):
            tt.save("/tmp/test.pkl")

    def test_invalid_method(self):
        """build() with unknown method should raise ValueError."""
        tt = ChebyshevTT(sin_sum_3d, [[-1, 1]] * 3, [5, 5, 5])
        with pytest.raises(ValueError, match="method"):
            tt.build(method="bad")

    def test_domain_validation(self):
        """Mismatched domain length should raise ValueError."""
        with pytest.raises(ValueError):
            ChebyshevTT(sin_sum_3d, [[-1, 1], [-1, 1]], [5, 5, 5])

    def test_nodes_validation(self):
        """Mismatched n_nodes length should raise ValueError."""
        with pytest.raises(ValueError):
            ChebyshevTT(sin_sum_3d, [[-1, 1]] * 3, [5, 5])

    def test_serialization_roundtrip(self, tt_sin_3d):
        """save/load round-trip preserves evaluation."""
        pt = [0.5, 0.3, 0.1]
        expected = tt_sin_3d.eval(pt)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name
        try:
            tt_sin_3d.save(path)
            loaded = ChebyshevTT.load(path)
            assert loaded.function is None
            assert abs(loaded.eval(pt) - expected) < 1e-14
            assert loaded.tt_ranks == tt_sin_3d.tt_ranks
        finally:
            os.unlink(path)

    def test_error_estimate_positive(self, tt_sin_3d):
        """error_estimate() should return a non-negative value."""
        err = tt_sin_3d.error_estimate()
        assert err >= 0.0

    def test_repr_str(self, tt_sin_3d):
        """__repr__ and __str__ should contain key info."""
        r = repr(tt_sin_3d)
        assert "ChebyshevTT" in r
        assert "dims=3" in r
        assert "built=True" in r

        s = str(tt_sin_3d)
        assert "ChebyshevTT" in s
        assert "TT ranks" in s
        assert "Compression" in s

    def test_total_build_evals(self, tt_sin_3d):
        """total_build_evals should be > 0 after build."""
        assert tt_sin_3d.total_build_evals > 0


# ======================================================================
# Cross vs SVD consistency
# ======================================================================


class TestCrossVsSVD:
    """Verify that TT-Cross and TT-SVD give similar results."""

    def test_3d_sin_cross_vs_svd(self, tt_sin_3d, tt_sin_3d_svd):
        """Cross and SVD should agree on sin sum evaluation."""
        rng = np.random.default_rng(55)
        for _ in range(20):
            pt = rng.uniform(-1, 1, size=3).tolist()
            v_cross = tt_sin_3d.eval(pt)
            v_svd = tt_sin_3d_svd.eval(pt)
            assert abs(v_cross - v_svd) < 1e-6, (
                f"Cross-SVD diff {abs(v_cross - v_svd):.2e} at {pt}"
            )


# ======================================================================
# Additional coverage tests
# ======================================================================


class TestCoverageGaps:
    def test_verbose_cross_build(self, capsys):
        """Build TT-Cross with verbose=True should print progress."""
        def f(x):
            return math.sin(x[0]) + math.sin(x[1]) + math.sin(x[2])

        tt = ChebyshevTT(f, [[-1, 1]] * 3, [7, 7, 7], max_rank=3)
        tt.build(verbose=True, method="cross")
        captured = capsys.readouterr()
        assert "Building" in captured.out
        assert "TT-Cross" in captured.out

    def test_verbose_svd_build(self, capsys):
        """Build TT-SVD with verbose=True should print progress."""
        def f(x):
            return math.sin(x[0]) + math.sin(x[1]) + math.sin(x[2])

        tt = ChebyshevTT(f, [[-1, 1]] * 3, [5, 5, 5], max_rank=3)
        tt.build(verbose=True, method="svd")
        captured = capsys.readouterr()
        assert "Building" in captured.out
        assert "TT-SVD" in captured.out or "full tensor" in captured.out

    def test_cross_derivative_mixed_partial(self, tt_sin_3d):
        """Cross-derivative d^2f/dx0dx1 for separable function should be ~0."""
        pt = [0.5, 0.3, 0.1]
        results = tt_sin_3d.eval_multi(pt, [[1, 1, 0]])
        # For f = sin(x0) + sin(x1) + sin(x2), d^2f/dx0dx1 = 0
        assert abs(results[0]) < 0.01, f"Mixed partial = {results[0]:.4e}"

    def test_derivative_near_boundary(self, tt_sin_3d):
        """Derivative near the left domain boundary."""
        # Point very close to left boundary of [-1, 1]
        pt = [-0.999, 0.3, 0.1]
        results = tt_sin_3d.eval_multi(pt, [[1, 0, 0]])
        # cos(-0.999) ~ cos(-1) ~ 0.5403
        analytical = math.cos(-0.999)
        rel_err = abs(results[0] - analytical) / abs(analytical)
        assert rel_err < 0.05, f"Boundary rel error {rel_err:.2e}"

    def test_derivative_near_right_boundary(self, tt_sin_3d):
        """Derivative near the right domain boundary."""
        pt = [0.3, 0.1, 0.999]
        results = tt_sin_3d.eval_multi(pt, [[0, 0, 1]])
        analytical = math.cos(0.999)
        rel_err = abs(results[0] - analytical) / abs(analytical)
        assert rel_err < 0.05, f"Boundary rel error {rel_err:.2e}"

    def test_derivative_order_3_raises(self, tt_sin_3d):
        """Derivative order > 2 should raise ValueError."""
        pt = [0.5, 0.3, 0.1]
        with pytest.raises(ValueError, match="out of range"):
            tt_sin_3d.eval_multi(pt, [[3, 0, 0]])

    def test_load_wrong_type_raises(self, tmp_path):
        """Loading a non-ChebyshevTT object should raise TypeError."""
        import pickle

        path = tmp_path / "not_tt.pkl"
        with open(path, "wb") as fh:
            pickle.dump({"not": "a tt"}, fh)
        with pytest.raises(TypeError, match="ChebyshevTT"):
            ChebyshevTT.load(path)

    def test_version_mismatch_warning(self, tt_sin_3d):
        """Loading with version mismatch should emit a warning."""
        import warnings

        state = tt_sin_3d.__getstate__()
        state["_pychebyshev_version"] = "0.0.0-fake"

        obj = object.__new__(ChebyshevTT)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            obj.__setstate__(state)
            assert len(w) == 1
            assert "0.0.0-fake" in str(w[0].message)

    def test_str_unbuilt(self):
        """str() of unbuilt TT should show 'not built'."""
        def f(x):
            return x[0]

        tt = ChebyshevTT(f, [[-1, 1]] * 3, [5, 5, 5], max_rank=3)
        s = str(tt)
        assert "not built" in s
        assert "Domain:" in s

    def test_high_dim_str_truncation(self):
        """__str__() for 7D+ should truncate nodes and domain display."""
        def f(x):
            return sum(x)

        tt = ChebyshevTT(f, [[-1, 1]] * 7, [3] * 7, max_rank=2)
        s = str(tt)
        assert "...]" in s
        assert "..." in s

    def test_higher_order_cross_derivative(self, tt_sin_3d):
        """Higher-order cross derivative [2,1,0] of a separable function is zero."""
        pt = [0.5, 0.3, 0.1]
        # d^3f/dx0^2 dx1 for f = sin(x0)+sin(x1)+sin(x2)
        # = d/dx1 (d^2/dx0^2 sin(x0)) = d/dx1 (-sin(x0)) = 0
        results = tt_sin_3d.eval_multi(pt, [[2, 1, 0]])
        assert abs(results[0]) < 0.1, f"Higher-order cross deriv = {results[0]:.4e}"

    def test_triple_cross_derivative(self, tt_sin_3d):
        """Triple cross [1,1,1] of a separable function is zero."""
        pt = [0.5, 0.3, 0.1]
        # d^3f/dx0 dx1 dx2 for separable f = 0
        results = tt_sin_3d.eval_multi(pt, [[1, 1, 1]])
        assert abs(results[0]) < 0.1, f"Triple cross deriv = {results[0]:.4e}"


class TestOrthogonalization:
    """Tests for ChebyshevTT.orth_left / orth_right (v0.13)."""

    @pytest.fixture
    def tt_3d(self):
        from pychebyshev.tensor_train import ChebyshevTT
        def f(x):
            return np.sin(x[0]) * np.cos(x[1]) + 0.3 * x[2] ** 2
        tt = ChebyshevTT(f, [(-1.0, 1.0)] * 3, [11, 11, 11],
                         tolerance=1e-6, max_rank=6)
        tt.build(verbose=False, method="cross", seed=42)
        return tt

    def test_orth_left_produces_left_orthogonal_cores(self, tt_3d):
        tt_3d.orth_left(position=2)
        # Cores 0 and 1 must satisfy Q^T Q = I after unfolding as (r_k*n_k, r_{k+1})
        for k in (0, 1):
            C = tt_3d._coeff_cores[k]
            r0, n, r1 = C.shape
            Q = C.reshape(r0 * n, r1)
            gram = Q.T @ Q
            assert np.allclose(gram, np.eye(r1), atol=1e-10), \
                f"core {k} not left-orthogonal after orth_left(2)"

    def test_orth_right_produces_right_orthogonal_cores(self, tt_3d):
        tt_3d.orth_right(position=0)
        # Cores 1 and 2 must satisfy Q Q^T = I after unfolding as (r_k, n_k*r_{k+1})
        for k in (1, 2):
            C = tt_3d._coeff_cores[k]
            r0, n, r1 = C.shape
            Q = C.reshape(r0, n * r1)
            gram = Q @ Q.T
            assert np.allclose(gram, np.eye(r0), atol=1e-10), \
                f"core {k} not right-orthogonal after orth_right(0)"

    def test_orth_left_preserves_eval(self, tt_3d):
        pts = np.array([[0.1, -0.2, 0.3], [0.5, 0.5, -0.5], [-0.9, 0.1, 0.7]])
        before = np.array([tt_3d.eval(p.tolist()) for p in pts])
        tt_3d.orth_left(position=2)
        after = np.array([tt_3d.eval(p.tolist()) for p in pts])
        assert np.allclose(before, after, atol=1e-10)

    def test_orth_right_preserves_eval(self, tt_3d):
        pts = np.array([[0.1, -0.2, 0.3], [0.5, 0.5, -0.5], [-0.9, 0.1, 0.7]])
        before = np.array([tt_3d.eval(p.tolist()) for p in pts])
        tt_3d.orth_right(position=0)
        after = np.array([tt_3d.eval(p.tolist()) for p in pts])
        assert np.allclose(before, after, atol=1e-10)

    def test_orth_left_position_zero_raises(self, tt_3d):
        with pytest.raises(ValueError, match="position must be in"):
            tt_3d.orth_left(position=0)

    def test_orth_right_position_last_raises(self, tt_3d):
        with pytest.raises(ValueError, match="position must be in"):
            tt_3d.orth_right(position=2)  # d=3, last valid is d-2=1

    def test_orth_left_out_of_range_raises(self, tt_3d):
        with pytest.raises(ValueError, match="position must be in"):
            tt_3d.orth_left(position=5)

    def test_orth_left_on_unbuilt_raises(self):
        from pychebyshev.tensor_train import ChebyshevTT
        tt = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [5, 5])
        with pytest.raises(RuntimeError, match="Call build"):
            tt.orth_left(position=1)


class TestInnerProduct:
    """Tests for ChebyshevTT.inner_product (v0.13)."""

    def test_inner_product_matches_explicit_contraction_2d(self):
        from pychebyshev.tensor_train import ChebyshevTT
        def f(x):
            return np.sin(x[0]) + 0.5 * x[1]
        def g(x):
            return np.cos(x[0]) * x[1]
        domain = [(-1.0, 1.0), (-1.0, 1.0)]
        n_nodes = [8, 8]
        tt_a = ChebyshevTT(f, domain, n_nodes,
                           tolerance=1e-8, max_rank=8)
        tt_b = ChebyshevTT(g, domain, n_nodes,
                           tolerance=1e-8, max_rank=8)
        tt_a.build(verbose=False, method="cross", seed=1)
        tt_b.build(verbose=False, method="cross", seed=2)

        ip = tt_a.inner_product(tt_b)

        # Reference: contract full TT tensors explicitly via einsum on cores
        def full_tensor(tt):
            T = tt._coeff_cores[0]  # (1, n, r1)
            for k in range(1, tt.num_dimensions):
                T = np.einsum("...i,ijk->...jk", T, tt._coeff_cores[k])
            return T.squeeze()

        Ta = full_tensor(tt_a)
        Tb = full_tensor(tt_b)
        ref = np.sum(Ta * Tb)
        assert abs(ip - ref) < 1e-10, f"inner_product {ip} != reference {ref}"

    def test_self_inner_product_is_squared_norm(self):
        from pychebyshev.tensor_train import ChebyshevTT
        def f(x):
            return np.cos(x[0]) + x[1] ** 2
        tt = ChebyshevTT(f, [(-1.0, 1.0)] * 2, [10, 10],
                         tolerance=1e-8, max_rank=8)
        tt.build(verbose=False, method="cross", seed=0)
        ip = tt.inner_product(tt)
        # T is the full Chebyshev coefficient tensor; sum(T*T) is its squared Frobenius norm
        def full_tensor(tt):
            T = tt._coeff_cores[0]
            for k in range(1, tt.num_dimensions):
                T = np.einsum("...i,ijk->...jk", T, tt._coeff_cores[k])
            return T.squeeze()
        T = full_tensor(tt)
        assert abs(ip - float(np.sum(T * T))) < 1e-10
        assert ip > 0  # squared norm is positive

    def test_inner_product_raises_on_non_tt(self):
        from pychebyshev.tensor_train import ChebyshevTT
        tt = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [5, 5],
                         tolerance=1e-4, max_rank=3)
        tt.build(verbose=False, method="cross")
        with pytest.raises(ValueError, match="must be a ChebyshevTT"):
            tt.inner_product("not a tt")

    def test_inner_product_raises_on_domain_mismatch(self):
        from pychebyshev.tensor_train import ChebyshevTT
        tt_a = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [5, 5],
                           tolerance=1e-4, max_rank=3)
        tt_b = ChebyshevTT(lambda x: x[0], [(-2.0, 2.0)] * 2, [5, 5],
                           tolerance=1e-4, max_rank=3)
        tt_a.build(verbose=False, method="cross")
        tt_b.build(verbose=False, method="cross")
        with pytest.raises(ValueError, match="matching domains"):
            tt_a.inner_product(tt_b)

    def test_inner_product_raises_on_n_nodes_mismatch(self):
        from pychebyshev.tensor_train import ChebyshevTT
        tt_a = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [5, 5],
                           tolerance=1e-4, max_rank=3)
        tt_b = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [7, 7],
                           tolerance=1e-4, max_rank=3)
        tt_a.build(verbose=False, method="cross")
        tt_b.build(verbose=False, method="cross")
        with pytest.raises(ValueError, match="matching n_nodes"):
            tt_a.inner_product(tt_b)

    def test_inner_product_raises_on_unbuilt_self(self):
        from pychebyshev.tensor_train import ChebyshevTT
        tt_a = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [5, 5])
        tt_b = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [5, 5],
                           tolerance=1e-4, max_rank=3)
        tt_b.build(verbose=False, method="cross")
        with pytest.raises(RuntimeError, match="Call build"):
            tt_a.inner_product(tt_b)

    def test_inner_product_raises_on_unbuilt_other(self):
        from pychebyshev.tensor_train import ChebyshevTT
        tt_a = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [5, 5],
                           tolerance=1e-4, max_rank=3)
        tt_b = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)] * 2, [5, 5])
        tt_a.build(verbose=False, method="cross")
        with pytest.raises(RuntimeError, match="Call build"):
            tt_a.inner_product(tt_b)

    def test_inner_product_dim_order_mismatch_raises(self):
        """Two TTs with different _dim_order must raise ValueError."""
        def f(x): return x[0] ** 2 + x[1] + x[2] ** 2
        tt_canonical = ChebyshevTT(
            f, domain=[(-1, 1)] * 3, n_nodes=[5, 5, 5]
        )
        tt_canonical.build(verbose=False)
        tt_reordered = tt_canonical.reorder([2, 0, 1])
        with pytest.raises(ValueError, match="dim_order"):
            tt_canonical.inner_product(tt_reordered)
        # Also the reverse direction
        with pytest.raises(ValueError, match="dim_order"):
            tt_reordered.inner_product(tt_canonical)

    def test_inner_product_after_explicit_reorder_alignment(self):
        """After explicit reorder() to align dim_orders, inner_product
        succeeds and matches the canonical-vs-canonical result."""
        def f(x): return x[0] ** 2 + x[1] + x[2] ** 2
        tt_a = ChebyshevTT(
            f, domain=[(-1, 1)] * 3, n_nodes=[5, 5, 5]
        )
        tt_b = ChebyshevTT(
            f, domain=[(-1, 1)] * 3, n_nodes=[5, 5, 5]
        )
        tt_a.build(verbose=False)
        tt_b.build(verbose=False)
        baseline = tt_a.inner_product(tt_b)
        # Permute b, then realign before calling inner_product
        tt_b_permuted = tt_b.reorder([2, 0, 1])
        tt_b_realigned = tt_b_permuted.reorder([0, 1, 2])
        aligned = tt_a.inner_product(tt_b_realigned)
        assert abs(baseline - aligned) < 1e-9, (
            f"baseline {baseline} != aligned {aligned}"
        )


class TestCoreTransforms:
    """Conversion between value and coefficient cores."""

    def test_value_coeff_round_trip(self):
        from pychebyshev.tensor_train import (
            _coeff_core_to_value_core,
            _value_core_to_coeff_core,
        )
        rng = np.random.default_rng(2)
        for shape in [(1, 8, 3), (2, 11, 4), (3, 5, 1)]:
            v = rng.standard_normal(shape)
            c = _value_core_to_coeff_core(v)
            v_back = _coeff_core_to_value_core(c)
            assert np.allclose(v, v_back, atol=1e-12), \
                f"round-trip failed for shape {shape}"


class TestBuildMethod:
    """Tests for the ``method`` argument."""

    def test_invalid_method_raises(self):
        from pychebyshev.tensor_train import ChebyshevTT
        tt = ChebyshevTT(lambda x: x[0], [(-1.0, 1.0)], [5])
        with pytest.raises(ValueError, match="'cross' or 'svd'"):
            tt.build(verbose=False, method="bogus")


class TestInnerProductAcrossMethods:
    """Inner products between models built by different methods."""

    def test_inner_product_svd_vs_cross_matches_reference(self):
        """inner_product on mixed SVD/cross TTs should match explicit full-tensor contraction."""
        from pychebyshev.tensor_train import ChebyshevTT

        def f(x):
            return np.sin(x[0]) + 0.5 * x[1]

        def g(x):
            return np.cos(x[0]) * x[1]

        domain = [(-1.0, 1.0), (-1.0, 1.0)]
        n_nodes = [10, 10]
        kwargs = {"tolerance": 1e-6, "max_rank": 8}
        tt_svd = ChebyshevTT(f, domain, n_nodes, **kwargs)
        tt_cross = ChebyshevTT(g, domain, n_nodes, **kwargs)
        tt_svd.build(verbose=False, method="svd", seed=0)
        tt_cross.build(verbose=False, method="cross", seed=0)

        ip = tt_svd.inner_product(tt_cross)

        # Reference: contract full TT tensors explicitly via einsum on cores
        def full_tensor(tt):
            T = tt._coeff_cores[0]  # (1, n, r1)
            for k in range(1, tt.num_dimensions):
                T = np.einsum("...i,ijk->...jk", T, tt._coeff_cores[k])
            return T.squeeze()

        T_svd = full_tensor(tt_svd)
        T_cross = full_tensor(tt_cross)
        ref = np.sum(T_svd * T_cross)
        assert abs(ip - ref) < 1e-10, f"inner_product {ip} != reference {ref}"

# ======================================================================
# v0.21.1: Sobol indices via native TT contraction
# ======================================================================


class TestSobolFromTTCores:
    """The indices from the cores match those of the dense model."""

    def test_separable_2d(self):
        """Separable f(x, y) = x + y -- equal main-effect indices ~50/50."""
        from pychebyshev._sensitivity import _compute_sobol_from_tt_cores

        def f(x):
            return x[0] + x[1]

        cheb = ChebyshevApproximation(f, [(-1, 1), (-1, 1)], [7, 7])
        cheb.build(verbose=False)
        ref = cheb.sobol_indices()
        tt = ChebyshevTT(f, domain=[(-1, 1), (-1, 1)], n_nodes=[7, 7])
        tt.build(verbose=False)
        tt_indices = _compute_sobol_from_tt_cores(tt._coeff_cores)
        # Check first_order and total_order dicts agree
        for key in ["first_order", "total_order"]:
            assert set(tt_indices[key].keys()) == set(ref[key].keys())
            for d in tt_indices[key]:
                assert abs(tt_indices[key][d] - ref[key][d]) < 1e-9, (
                    f"{key}[{d}]: TT={tt_indices[key][d]}, Approx={ref[key][d]}"
                )
        # Variance: should match too (same coefficients)
        assert abs(tt_indices["variance"] - ref["variance"]) < 1e-9 * abs(ref["variance"])

    def test_dominant_dim_3d(self):
        """3D function dominated by dim 0 -- first_order[0] near 1.0."""
        from pychebyshev._sensitivity import _compute_sobol_from_tt_cores

        def f(x):
            return x[0] + 0.01 * x[1] + 0.01 * x[2]

        tt = ChebyshevTT(f, domain=[(-1, 1)] * 3, n_nodes=[8, 8, 8])
        tt.build(verbose=False)
        idx = _compute_sobol_from_tt_cores(tt._coeff_cores)
        # Dim 0 should dominate
        assert idx["first_order"][0] > 0.99
        assert idx["first_order"][1] < 0.01
        assert idx["first_order"][2] < 0.01

    def test_quadratic_3d_parity(self):
        """3D quadratic -- match Approximation indices to ~1e-8."""
        from pychebyshev._sensitivity import _compute_sobol_from_tt_cores

        def f(x):
            return x[0] ** 2 + 0.5 * x[1] ** 2 + 0.25 * x[2] ** 2

        cheb = ChebyshevApproximation(f, [(-1, 1)] * 3, [9, 9, 9])
        cheb.build(verbose=False)
        ref = cheb.sobol_indices()
        tt = ChebyshevTT(f, domain=[(-1, 1)] * 3, n_nodes=[9, 9, 9])
        tt.build(verbose=False)
        idx = _compute_sobol_from_tt_cores(tt._coeff_cores)
        for key in ["first_order", "total_order"]:
            for d in idx[key]:
                assert abs(idx[key][d] - ref[key][d]) < 1e-8


def _svd_tt(function, n, max_rank, tolerance=1e-12):
    tt = ChebyshevTT(
        function, [[-1, 1]] * len(n), n, max_rank=max_rank, tolerance=tolerance
    )
    tt.build(verbose=False, method="svd")
    return tt


def test_arithmetic_keeps_the_rank_cap_given_to_reorder():
    tt = _svd_tt(lambda x: (1 + 0.7 * x[0] * x[1]) * (1 + 0.4 * x[2] * x[3]), [3] * 4, 2)
    reordered = tt.reorder([0, 2, 1, 3], max_rank=4)
    for same in (reordered + 0 * reordered, reordered - 0 * reordered, (reordered + reordered) / 2):
        assert same.eval([-1.0] * 4) == pytest.approx(2.38, rel=1e-12)


def test_addition_keeps_small_terms_in_either_order():
    large = _svd_tt(lambda x: 1e7, [3, 3], 3, tolerance=1e-6)
    small = _svd_tt(lambda x: x[0] * x[1], [3, 3], 3)
    for total in (large + small, small + large):
        assert total.eval_multi([1.0, 1.0], [[1, 1]])[0] == pytest.approx(1.0, rel=1e-6)


def test_rectangular_factorization_reconstructs_polynomial(monkeypatch):
    original = np.linalg.svd

    def checked(a, *args, **kwargs):
        u, s, v = original(a, *args, **kwargs)
        assert u.shape[1] == v.shape[0] == len(s)
        return u, s, v

    monkeypatch.setattr(np.linalg, "svd", checked)
    n = [4, 8, 16]
    x, y, z = np.meshgrid(
        *(np.cos(np.pi * (np.arange(k) + 0.5) / k)[::-1] for k in n), indexing="ij"
    )
    t = ChebyshevTT.from_values(x + y * z, [[-1, 1]] * 3, max_rank=3)
    assert t.eval([0.3, -0.2, 0.4]) == pytest.approx(0.22, abs=1e-12)


@pytest.mark.parametrize("scale", [1e-18, 1e-14, 1.0])
def test_tt_svd_preserves_scaled_polynomial(scale):
    t = ChebyshevTT(lambda p: scale * (1 + p[0] * p[1]), [[-1, 1]] * 2, [6, 6])
    t.build(method="svd", verbose=False)
    assert t.eval([0.5, -0.5]) / scale == pytest.approx(0.75, abs=1e-12)


def built(model, **options):
    model.build(verbose=False, **options)
    return model


def coupled(x):
    return math.exp(-(x[0] * x[1] + x[1] * x[2] + x[2] * x[3] + x[0] * x[3]))


def test_builds_repeat_without_a_seed():
    def build():
        return built(ChebyshevTT(coupled, [[-1, 1]] * 4, [9] * 4, max_rank=5))

    first, second = build(), build()
    assert all(np.array_equal(a, b) for a, b in zip(first._coeff_cores, second._coeff_cores, strict=True))


def test_orthogonalizing_updates_the_ranks():
    tt = built(ChebyshevTT(coupled, [[-1, 1]] * 4, [6, 7, 8, 9]), method="svd")
    tt = tt.slice((0, 0.3))
    before = tt.tt_ranks
    estimate = tt.error_estimate()
    tt.orth_left(2)
    tt.orth_right(0)
    ranks = [1] + [core.shape[2] for core in tt._coeff_cores]
    assert ranks != before
    assert tt.tt_ranks == ranks
    assert tt.error_estimate() == pytest.approx(estimate, rel=1e-10)


class TestTTToDense:
    def test_returns_ndarray(self):
        def f(x):
            return x[0] * x[1]

        tt = ChebyshevTT(f, [[-1, 1], [-1, 1]], [4, 4])
        tt.build(verbose=False)
        dense = tt.to_dense()
        assert isinstance(dense, np.ndarray)

    def test_to_dense_shape_matches_n_nodes(self):
        def f(x):
            return x[0] + x[1] + x[2]

        tt = ChebyshevTT(f, [[-1, 1]] * 3, [4, 5, 6])
        tt.build(verbose=False)
        dense = tt.to_dense()
        assert dense.shape == (4, 5, 6)

    def test_to_dense_values_match_eval_at_nodes(self):
        def f(x):
            return math.sin(x[0]) + math.cos(x[1])

        n = 5
        tt = ChebyshevTT(f, [[-1, 1], [-1, 1]], [n, n])
        tt.build(verbose=False)
        dense = tt.to_dense()
        nodes_x = ChebyshevTT.nodes([[-1, 1], [-1, 1]], [n, n])["nodes_per_dim"][0]
        nodes_y = nodes_x.copy()
        for i in range(n):
            for j in range(n):
                expected = tt.eval([float(nodes_x[i]), float(nodes_y[j])])
                np.testing.assert_allclose(dense[i, j], expected, atol=1e-10)

    def test_to_dense_round_trip_via_from_values(self):
        def f(x):
            return x[0] * math.sin(x[1])

        tt_a = ChebyshevTT(f, [[-1, 1], [-1, 1]], [8, 8])
        tt_a.build(verbose=False)
        tt_b = ChebyshevTT.from_values(
            tt_a.to_dense(), [[-1, 1], [-1, 1]]
        )
        # Eval should match to TT-SVD truncation precision
        x_test = [0.3, -0.4]
        assert tt_a.eval(x_test) == pytest.approx(tt_b.eval(x_test), abs=1e-8)

    def test_to_dense_constant_function(self):
        def f(x):
            return 3.0

        tt = ChebyshevTT(f, [[0, 1], [0, 1]], [4, 4])
        tt.build(verbose=False)
        dense = tt.to_dense()
        np.testing.assert_allclose(dense, 3.0, atol=1e-10)


class TestTTCrossFeatures:
    def test_algebra_then_integrate(self):
        """(tt_a + tt_b).integrate() == tt_a.integrate() + tt_b.integrate()."""
        def f(x):
            return math.sin(x[0])

        def g(x):
            return math.cos(x[0])

        tt_a = ChebyshevTT(f, [[-1, 1]], [10])
        tt_a.build(verbose=False)
        tt_b = ChebyshevTT(g, [[-1, 1]], [10])
        tt_b.build(verbose=False)
        sum_int = (tt_a + tt_b).integrate()
        a_int = tt_a.integrate()
        b_int = tt_b.integrate()
        assert sum_int == pytest.approx(a_int + b_int, abs=1e-6)

    def test_clone_after_algebra(self):
        """v0.16 clone() works on algebra results."""
        def f(x):
            return x[0]

        tt_a = ChebyshevTT(f, [[-1, 1]], [4])
        tt_a.build(verbose=False)
        tt_b = ChebyshevTT(f, [[-1, 1]], [4])
        tt_b.build(verbose=False)
        result = tt_a + tt_b
        clone = result.clone()
        assert clone is not result
        assert clone.eval([0.3]) == pytest.approx(result.eval([0.3]), abs=1e-10)

    def test_extrude_then_get_evaluation_points(self):
        """v0.16 get_evaluation_points() works on extruded TT."""
        def f(x):
            return x[0]

        tt = ChebyshevTT(f, [[-1, 1]], [4])
        tt.build(verbose=False)
        extruded = tt.extrude((1, (0, 1), 5))
        pts = extruded.get_evaluation_points()
        assert pts.shape == (4 * 5, 2)

    def test_slice_then_to_dense(self):
        def f(x):
            return x[0] * x[1]

        tt = ChebyshevTT(f, [[-1, 1], [-1, 1]], [5, 5])
        tt.build(verbose=False)
        sliced = tt.slice((0, 0.5))
        dense = sliced.to_dense()
        assert dense.shape == (5,)

    def test_from_values_then_eval(self):
        n = 5
        nodes = ChebyshevTT.nodes([[-1, 1], [-1, 1]], [n, n])["nodes_per_dim"]
        X, Y = np.meshgrid(nodes[0], nodes[1], indexing="ij")
        dense = X ** 2 + Y ** 2

        tt = ChebyshevTT.from_values(dense, [[-1, 1], [-1, 1]])
        # Eval at a grid point should match dense entry
        assert tt.eval([float(nodes[0][2]), float(nodes[1][3])]) == pytest.approx(
            dense[2, 3], abs=1e-8
        )

    def test_serialization_round_trip_algebra(self, tmp_path):
        def f(x):
            return x[0]

        tt_a = ChebyshevTT(f, [[-1, 1]], [4])
        tt_a.build(verbose=False)
        tt_b = ChebyshevTT(f, [[-1, 1]], [4])
        tt_b.build(verbose=False)
        result = tt_a + tt_b
        path = tmp_path / "result.pkl"
        result.save(str(path))
        loaded = ChebyshevTT.load(str(path))
        assert loaded.eval([0.5]) == pytest.approx(result.eval([0.5]), abs=1e-10)


def product_tt(**options):
    return ChebyshevTT(lambda x: x[0] * x[1], [[-1, 1]] * 2, [3, 3], **options).build(method="svd")


@pytest.mark.parametrize(
    "options", [{"tolerance": math.nan}, {"tolerance": math.inf}, {"tolerance": -1}, {"max_rank": 0}]
)
def test_tensor_train_rejects_bad_truncation_settings(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        product_tt(**options)
    with pytest.raises(ValueError, match=next(iter(options))):
        product_tt().reorder([1, 0], **options)
    with pytest.raises(ValueError, match=next(iter(options))):
        ChebyshevTT.from_values([[1, 2], [3, 5]], [[0, 1]] * 2, **options)


@pytest.mark.parametrize(
    "derive",
    [
        lambda tt: 2 * tt,
        lambda tt: tt + tt,
        lambda tt: tt.reorder([1, 0]),
        lambda tt: tt.extrude((2, (0, 1), 3)),
        lambda tt: tt.slice(1, 0.5),
        lambda tt: tt.integrate(dims=[1]),
    ],
)
def test_derived_tensor_train_has_its_own_domain(derive):
    tt = product_tt()
    derive(tt).domain[0][1] = 3
    assert tt.domain == [[-1, 1], [-1, 1]]
    assert tt.eval([1, 1]) == pytest.approx(1)
