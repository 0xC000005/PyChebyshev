"""How TT-Cross samples a function and decides that the fit is good."""
import itertools
import math
import warnings

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevTT,
)
from pychebyshev.tensor_train import _maxvol


def test_cross_build_survives_unfolding_larger_than_int64():
    # 8^21 columns on the first bond. All unfoldings are rank one.
    tt = ChebyshevTT(lambda x: 1 + x[0], [[-1, 1]] * 22, [8] * 22, max_rank=1)
    tt.build(verbose=False, seed=42)
    assert tt.eval([0.25] * 22) == pytest.approx(1.25, abs=1e-10)
    assert tt.get_num_evaluation_points() == 8**22


@pytest.mark.parametrize("seed", [0, 1, 96])
def test_cross_preserves_four_independent_polynomial_modes(seed):
    # Any four distinct columns give an invertible Vandermonde system.
    def polynomial(x):
        z = x[0] * x[1]
        return 1 + z + z**2 + z**3

    model = ChebyshevTT(polynomial, [[-1, 1]] * 2, [6, 6], max_rank=4)
    model.build(seed=seed, verbose=False)
    for point in [[0.3, -0.4], [-1, 1], [1, 1]]:
        assert model.eval(point) == pytest.approx(polynomial(point), abs=1e-11)


@pytest.mark.parametrize("seed", [7, 42, 88])
def test_cross_recovers_missing_direction_in_additive_tensor(seed):
    model = ChebyshevTT(lambda x: sum(x), [[-1, 1]] * 7, [3] * 7, max_rank=3)
    model.build(seed=seed, verbose=False)
    point = [0.5, -0.3, 0.1, 0.7, -0.9, 0.2, -0.4]
    assert model.eval(point) == pytest.approx(sum(point), abs=1e-11)


def test_weak_rank_two_mode_survives_tight_tolerance():
    # The signed corner contrast cancels the large constant exactly in real arithmetic.
    t = ChebyshevTT(
        lambda x: 1 + 8e-13 * x[0] * x[1],
        [[-1, 1]] * 2,
        [6, 6],
        max_rank=2,
        tolerance=1e-14,
    )
    t.build(seed=2, verbose=False)
    assert t.eval([1, 1]) - t.eval([1, -1]) == pytest.approx(1.6e-12, abs=2e-14)
    assert t.cross_diagnostics.stop_reason == "tolerance"


def test_row_swaps_recover_independent_directions():
    # Pivoted QR gives volume 240. The largest of the 20 minors is 308.
    a = np.array(
        [[6, -6, 4], [-3, 6, -5], [6, -1, 3], [5, 3, -3], [-2, -5, 5], [6, -6, -1]],
        dtype=float,
    )
    assert abs(np.linalg.det(a[_maxvol(a)])) == pytest.approx(308)


@pytest.mark.parametrize("n, seed", [(3, 21), (6, 78)])
def test_opposite_columns_do_not_hide_rank_two(n, seed):
    # Opposite y nodes give the same column. Other columns reveal rank two.
    tt = ChebyshevTT(
        lambda x: x[0] + x[1] ** 2, [[-1, 1]] * 2, [n, n], max_rank=2
    )
    tt.build(seed=seed, verbose=False)
    assert tt.eval([0.2, 0.8]) == pytest.approx(0.84, abs=1e-12)


def test_small_improvement_that_meets_tolerance_is_kept():
    def f(x):
        a, b, c = x
        return a + b + c + 0.1 * a * b * c + 0.03 * b * b + 0.01 * a * a * c * c

    tol = 0.00175
    tt = ChebyshevTT(
        f, [[-1, 1]] * 3, [4] * 3, max_rank=2, max_sweeps=1, tolerance=tol
    )
    tt.build(seed=2, verbose=False)
    nodes = [math.cos((2 * i + 1) * math.pi / 8) for i in range(4)]
    points = list(itertools.product(nodes, repeat=3))
    error = math.fsum((tt.eval(list(x)) - f(x)) ** 2 for x in points)
    norm = math.fsum(f(x) ** 2 for x in points)
    assert math.sqrt(error / norm) < tol
    report = tt.cross_diagnostics
    assert report.stop_reason == "tolerance"
    assert report.selection_count == 64
    assert report.verification_error is None
    assert report.selection_error == pytest.approx(math.sqrt(error / norm), abs=1e-13)


def test_separate_sample_can_reject_an_apparent_success():
    tt = ChebyshevTT(
        lambda x: 1 / (1 + sum(x) ** 2), [[-1, 1]] * 3, [9] * 3,
        max_rank=20, max_sweeps=1, tolerance=1e-8,
    )
    with pytest.warns(RuntimeWarning, match="verification_failed"):
        tt.build(seed=20, verbose=False)
    report = tt.cross_diagnostics
    assert report.stop_reason == "verification_failed"
    assert report.selection_count == report.verification_count == 32
    assert min(report.selection_error, report.verification_error) > 1e-5
    tt.build(method="svd", verbose=False)
    assert tt.cross_diagnostics is None


def test_rejected_success_uses_the_remaining_sweeps():
    # Only the upper right corner is nonzero. Seed 0 misses it during selection.
    tt = ChebyshevTT(
        lambda x: float(min(x) > 0.95), [[-1, 1]] * 2, [9, 9], max_rank=2
    )
    tt.build(seed=0, verbose=False)
    corner = math.cos(math.pi / 18)
    assert tt.eval([corner, corner]) == pytest.approx(1, abs=1e-12)
    # 64 of the 81 grid points guide selection. The other 17 verify the fit.
    assert tt.cross_diagnostics == ("tolerance", 0, 64, 0, 17)


@pytest.mark.parametrize("sweeps, reason", [(1, "sweep_limit"), (10, "stagnation")])
def test_rank_cap_prevents_convergence(sweeps, reason):
    tt = ChebyshevTT(
        lambda x: 1 + 1e-4 * x[0] * x[1],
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
    def ridge(x):
        return math.exp(-6 * (x[0] - x[1]) ** 2)

    n, domain = [9, 9], [[-1, 1]] * 2
    full = ChebyshevTT(ridge, domain, n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full.build(method="svd", verbose=False)
        ChebyshevTT.from_values(full.to_dense(), domain)
        ChebyshevTT.from_values(np.zeros(n), domain, max_rank=1)
    capped = ChebyshevTT(ridge, domain, n, max_rank=3)
    for build in (
        lambda: capped.build(method="svd", verbose=False),
        lambda: ChebyshevTT.from_values(full.to_dense(), domain, max_rank=3),
    ):
        with pytest.warns(RuntimeWarning, match="max_rank=3 without meeting tolerance 1.00e-06") as caught:
            build()
        assert [w.filename for w in caught] == [__file__]


def test_fit_agrees_with_the_values_it_has_sampled():
    # A product of last Lagrange polynomials: 1 at the last corner, 0 at the other 65 nodes.
    counts = [11, 2, 3]
    nodes = ChebyshevTT.nodes([[-1, 1]] * 3, counts)["nodes_per_dim"]
    last = [x[-1] for x in nodes]

    def corner(p):
        return math.prod(
            float(np.prod((a - x[:-1]) / (x[-1] - x[:-1]))) for a, x in zip(p, nodes)
        )

    for seed in [*range(150), 1851]:
        seen = []

        def sampled(p, seen=seen):
            seen.append(corner(p))
            return seen[-1]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tt = ChebyshevTT(sampled, [[-1, 1]] * 3, counts).build(seed=seed)
        if max(seen) > 0.5 and not caught:
            assert tt.eval(last) == pytest.approx(1, abs=1e-9), seed


NODES = [math.cos((2 * i + 1) * math.pi / 34) for i in range(17)]


def peak_at(centre, width=200):
    """A smooth function plus a peak of height 5 that covers very few grid nodes."""
    def f(x):
        return math.exp(-0.3 * sum(x)) + 5 * math.exp(
            -width * sum((a - b) ** 2 for a, b in zip(x, centre, strict=True))
        )

    return f


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4], [3, 0, 4, 1, 2]])
def test_check_points_reveal_a_peak_that_random_samples_miss(order):
    # A different node in each dimension, so a wrong order would look elsewhere.
    centre = [NODES[i] for i in (4, 7, 11, 2, 14)]
    f = peak_at(centre)
    tt = ChebyshevTT(f, [[-1, 1]] * 5, [17] * 5, tolerance=1e-5)
    tt._dim_order = order
    tt.build()
    assert tt.cross_diagnostics.stop_reason == "tolerance"
    assert abs(tt.eval(centre) - f(centre)) > 4.9
    tt.build(check_points=[centre])
    assert tt.eval(centre) == pytest.approx(f(centre), abs=1e-4)
    assert tt.cross_diagnostics.selection_count == 33


def test_auto_order_keeps_check_points():
    centre = [NODES[i] for i in (4, 7, 11, 2)]
    f = peak_at(centre)
    grid = [[-1, 1]] * 4, [17] * 4
    missed = ChebyshevTT.with_auto_order(f, *grid, tolerance=1e-5)
    assert abs(missed.eval(centre) - f(centre)) > 4.9
    tt = ChebyshevTT.with_auto_order(f, *grid, tolerance=1e-5, check_points=[centre])
    assert tt.eval(centre) == pytest.approx(f(centre), abs=1e-4)


@pytest.mark.parametrize("method", ["cross", "svd"])
def test_warns_when_a_check_point_is_wrong_between_nodes(method):
    centre = [(NODES[4] + NODES[5]) / 2] * 3
    f = peak_at(centre)
    tt = ChebyshevTT(f, [[-1, 1]] * 3, [17] * 3, tolerance=1e-5)
    with pytest.warns(RuntimeWarning, match="Use more nodes or a smaller tolerance") as caught:
        tt.build(method=method, check_points=[[0.1, 0.2, 0.3], centre])
    assert caught[0].filename == __file__
    assert str(centre) in str(caught[0].message)
    assert abs(tt.eval(centre) - f(centre)) > 1


def test_check_point_on_a_zero_of_the_function_gives_no_false_warning():
    # Rounding error at a zero is not a miss. The function has size 1 elsewhere.
    tt = ChebyshevTT(lambda x: x[0] * x[1] + x[2], [[-1, 1]] * 3, [5] * 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tt.build(check_points=[[0.3, 0.5, -0.15]])
    with pytest.raises(ValueError, match="outside domain"):
        tt.build(check_points=[[0, 0, 2]])
