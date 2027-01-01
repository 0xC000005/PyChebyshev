"""Check returned TT fits against the function on the grid itself."""

import itertools
import math
import warnings

import numpy as np
import pytest

from pychebyshev import ChebyshevTT


@pytest.mark.parametrize("n, seed", [(3, 21), (6, 78)])
def test_opposite_columns_do_not_hide_rank_two(n, seed):
    # Opposite y nodes give the same column. Other columns reveal rank two.
    tt = ChebyshevTT(
        lambda x, _: x[0] + x[1] ** 2, 2, [[-1, 1]] * 2, [n, n], max_rank=2
    )
    tt.build(seed=seed, verbose=False)
    assert tt.eval([0.2, 0.8]) == pytest.approx(0.84, abs=1e-12)


def test_small_improvement_that_meets_tolerance_is_kept():
    def f(x, _):
        a, b, c = x
        return a + b + c + 0.1 * a * b * c + 0.03 * b * b + 0.01 * a * a * c * c

    tol = 0.00175
    tt = ChebyshevTT(
        f, 3, [[-1, 1]] * 3, [4] * 3, max_rank=2, max_sweeps=1, tolerance=tol
    )
    tt.build(seed=2, verbose=False)
    nodes = [math.cos((2 * i + 1) * math.pi / 8) for i in range(4)]
    points = list(itertools.product(nodes, repeat=3))
    error = math.fsum((tt.eval(list(x)) - f(x, None)) ** 2 for x in points)
    norm = math.fsum(f(x, None) ** 2 for x in points)
    assert math.sqrt(error / norm) < tol
    report = tt.cross_diagnostics
    assert report.stop_reason == "tolerance"
    assert report.selection_count == 64
    assert report.verification_error is None
    assert report.selection_error == pytest.approx(math.sqrt(error / norm), abs=1e-13)


def test_separate_sample_can_reject_an_apparent_success():
    tt = ChebyshevTT(
        lambda x, _: 1 / (1 + sum(x) ** 2), 3, [[-1, 1]] * 3, [9] * 3,
        max_rank=20, max_sweeps=1, tolerance=1e-8,
    )
    with pytest.warns(RuntimeWarning, match="verification_failed"):
        tt.build(seed=20, verbose=False)
    report = tt.cross_diagnostics
    assert report.stop_reason == "verification_failed"
    assert report.selection_count == report.verification_count == 32
    assert report.selection_error < 1e-14
    assert 1e-5 < report.verification_error < 1e-2
    tt.build(method="svd", verbose=False)
    assert tt.cross_diagnostics is None


def test_rejected_success_uses_the_remaining_sweeps():
    # Only the upper right corner is nonzero. Seed 0 misses it during selection.
    tt = ChebyshevTT(
        lambda x, _: float(min(x) > 0.95), 2, [[-1, 1]] * 2, [9, 9], max_rank=2
    )
    tt.build(seed=0, verbose=False)
    corner = math.cos(math.pi / 18)
    assert tt.eval([corner, corner]) == pytest.approx(1, abs=1e-12)
    # 64 of the 81 grid points guide selection. The other 17 verify the fit.
    assert tt.cross_diagnostics == ("tolerance", 0, 64, 0, 17)


@pytest.mark.parametrize("sweeps, reason", [(1, "sweep_limit"), (10, "stagnation")])
def test_rank_cap_prevents_convergence(sweeps, reason):
    tt = ChebyshevTT(
        lambda x, _: 1 + 1e-4 * x[0] * x[1],
        2,
        [[-1, 1]] * 2,
        [6, 6],
        max_rank=1,
        max_sweeps=sweeps,
    )
    with pytest.warns(RuntimeWarning, match=f"{reason}.*without meeting tolerance 1.00e-06") as caught:
        tt.build(seed=0, verbose=False)
    assert caught[0].filename == __file__
    assert tt.cross_diagnostics.stop_reason == reason
    assert tt.cross_diagnostics.selection_error > tt.tolerance


def test_rank_cap_warns_in_svd_and_from_values():
    def ridge(x, _):
        return math.exp(-6 * (x[0] - x[1]) ** 2)

    n, domain = [9, 9], [[-1, 1]] * 2
    full = ChebyshevTT(ridge, 2, domain, n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full.build(method="svd", verbose=False)
        ChebyshevTT.from_values(full.to_dense(), 2, domain, n)
        ChebyshevTT.from_values(np.zeros(n), 2, domain, n, max_rank=1)
    capped = ChebyshevTT(ridge, 2, domain, n, max_rank=3)
    for build in (
        lambda: capped.build(method="svd", verbose=False),
        lambda: ChebyshevTT.from_values(full.to_dense(), 2, domain, n, max_rank=3),
    ):
        with pytest.warns(RuntimeWarning, match="max_rank=3 without meeting tolerance 1.00e-06") as caught:
            build()
        assert [w.filename for w in caught] == [__file__]


def test_auto_order_warns_only_about_the_model_it_returns():
    def pairs(x, _):
        return math.exp(x[0] * x[2] + x[1] * x[3])

    def build(max_rank):
        return ChebyshevTT.with_auto_order(pairs, 4, [[-1, 1]] * 4, [6] * 4, max_rank=max_rank)

    given = ChebyshevTT(pairs, 4, [[-1, 1]] * 4, [6] * 4, max_rank=8)
    with pytest.warns(RuntimeWarning):
        given.build(verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert build(8).cross_diagnostics.stop_reason == "tolerance"
    with pytest.warns(RuntimeWarning, match="without meeting tolerance") as caught:
        build(2)
    assert [w.filename for w in caught] == [__file__]
