"""Reference projections and adaptive sampling contracts."""

import math
import warnings

import numpy as np
import pytest

from pychebyshev import ChebyshevApproximation, ChebyshevTT
from pychebyshev.tensor_train import (
    _als_fixed_rank_sweeps,
    _relative_difference,
    _tt_als,
)


@pytest.mark.parametrize(
    "scale,limit,sweeps,tolerance",
    [
        (1, 1, 1, 0.15),
        (1, 5, 3, 0.15),
        (1e60, 5, 1, 0.85),
        (1e-60, 5, 3, 0.15),
        (1e160, 5, 3, 0.15),
    ],
)
def test_fixed_rank_stops_at_expected_projection(scale, limit, sweeps, tolerance):
    # One full rank-one sweep multiplies the right direction by AᵀA.
    # From the all-ones start, changes are .7952, .2076, .0524.
    a = np.diag([2.0, 1.0])
    start = [np.full((1, 2, 1), float(scale)), np.ones((1, 2, 1))]
    left, right = _als_fixed_rank_sweeps(
        start, lambda i: scale * a[i], [2, 2], tolerance, limit
    )
    v = np.array([4**sweeps, 1])
    reference = a @ np.outer(v, v) / (v @ v)
    np.testing.assert_allclose(
        np.outer(left, right) / scale, reference, atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("scale", [1.0, 1e-60, 1e160])
def test_grid_residual_uses_target_scale(scale):
    fit = ChebyshevTT(
        lambda p, _: scale * (1 + p[0] * p[1]),
        2,
        [[-1, 1]] * 2,
        [4, 4],
        max_rank=3,
        tolerance=1e-8,
    )
    fit.build(method="als", seed=42, verbose=False)
    assert fit.tt_ranks[1] == 2
    assert fit.eval([0.5, -0.25]) / scale == pytest.approx(0.875, abs=1e-10)


def test_tail_budget_is_shared_across_axes():
    # Both T2 tails separately pass 1.0 but their sum is 1.25.
    fit = ChebyshevApproximation(
        lambda p, _: 1.5 * p[0] ** 2 + p[1] ** 2,
        2,
        [[-1, 1]] * 2,
        error_threshold=1,
        max_n=12,
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [6, 3]
    assert fit.error_estimate() == pytest.approx(0.5)


def t3(x):
    return round(float(x * (4 * x * x - 3)), 12)


@pytest.mark.parametrize("weight", [0.125, 1])
def test_selected_axis_reuses_its_own_samples(weight):
    # Rounding makes the two residuals tie exactly for unit weight.
    fit = ChebyshevApproximation(
        lambda p, _: t3(p[0]) - weight * t3(p[1]),
        2,
        [[-1, 1]] * 2,
        error_threshold=1e-8,
        max_n=12,
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [6, 6]
    assert fit.eval([1, -1], [0, 0]) == pytest.approx(1 + weight, abs=1e-9)
    assert fit.n_evaluations == 9 + 36 + 72 + 144 + 2


def t24(x):
    return math.cos(24 * math.acos(min(1, max(-1, x))))


@pytest.mark.parametrize(
    "f,dim",
    [
        # T24 equals 1 at every root of T3 and T6, so both grids see a constant.
        (lambda x: t24(x[0]), 1),
        (lambda x: t24(x[0]) * t24(x[1]), 2),
        # Zero on both grids and at the first irregular probe.
        (lambda x: (x[0] + 0.357998918959666) * (t24(x[0]) - 1), 1),
    ],
)
def test_aliased_modes_are_not_accepted(f, dim):
    fit = ChebyshevApproximation(
        lambda p, _: f([(a - 4) / 2 for a in p]),
        dim,
        [[2, 6]] * dim,
        error_threshold=1e-6,
        max_n=48,
    )
    fit.build(verbose=False)
    for x in (-0.9, 0.1, 0.55):
        expected = f([x] * dim)
        assert fit.eval([4 + 2 * x] * dim, [0] * dim) == pytest.approx(expected, abs=1e-5)


def test_mixed_probe_refines_smaller_grid_first():
    samples = []

    def f(p, _):
        assert all(2 < x < 6 for x in p)
        samples.append(tuple(p))
        x, y = [(a - 4) / 2 for a in p]
        return x * x + (2 * t3(x) ** 2 - 1) * t3(y)

    # x² forces 6 x 3. T6(x) T3(y) vanishes on both axis probes.
    fit = ChebyshevApproximation(f, 2, [[2, 6]] * 2, error_threshold=1e-8, max_n=12)
    fit.build(verbose=False)
    assert fit.eval([6, 6], [0, 0]) == pytest.approx(2, abs=1e-9)
    probe = (4 - 2 * 0.357998918959666, 4 + 2 * 0.036785641195074)
    start = next(i for i, p in enumerate(samples) if np.allclose(p, probe)) + 1
    assert len({y for _, y in samples[start : start + 36]}) == 6


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_rank_one_stops_only_after_meeting_grid_budget(seed):
    # Singular values 1 and .2 give a best rank-one relative error of 1/sqrt(26).
    target = np.diag([1.0, 0.2])
    (left, right), calls = _tt_als(
        lambda p, _: target[int(p[0]), int(p[1])],
        [np.arange(2)] * 2,
        max_rank=2,
        tol=0.21,
        random_state=seed,
        verbose=False,
    )
    assert calls == 4
    assert left.shape[2] == 1
    error = np.linalg.norm(np.outer(left, right) - target) / np.sqrt(1.04)
    assert 1 / np.sqrt(26) - 1e-12 <= error < 0.21


def test_zero_target_is_exact_at_rank_one():
    cores, _ = _tt_als(
        lambda p, _: 0,
        [np.arange(2)] * 2,
        max_rank=2,
        tol=1e-8,
        random_state=42,
        verbose=False,
    )
    assert cores[0].shape[2] == 1
    assert not np.outer(*cores).any()


def test_validation_accepts_exact_threshold_hit():
    fit = ChebyshevApproximation(
        lambda p, _: float(abs(p[0]) > 0.9), 1, [[-1, 1]], error_threshold=1, max_n=6
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [3]
    assert fit.error_estimate() == 1


def test_seed_selects_reproducible_rank_one_projection():
    # The two singular values of I are equal. Check the projector, not its direction.
    def project():
        cores, _ = _tt_als(
            lambda p, _: float(p[0] == p[1]),
            [np.arange(2)] * 2,
            max_rank=1,
            tol=1e-8,
            random_state=17,
            verbose=False,
        )
        return np.outer(*cores)

    fit = project()
    assert np.trace(fit) == pytest.approx(1)
    np.testing.assert_allclose(fit, fit.T, atol=1e-12)
    np.testing.assert_allclose(fit, project(), atol=1e-12)


def test_tied_probes_keep_first_grid():
    fit = ChebyshevApproximation(
        lambda p, _: t3(p[0]) - t3(p[1]),
        2,
        [[-1, 1]] * 2,
        [3, 3],
        error_threshold=1e-8,
        max_n=12,
    )
    fit.build(verbose=False)
    errors, _, samples = fit._validate_auto_grid([0, 1])
    assert errors[0] == errors[1]
    assert samples.shape == (6, 3)


def test_reverse_sweep_revisits_middle_factor():
    # For diagonal entries 2 and 1 each factor's direction ratio becomes
    # twice the product of the others. Forward gives (2,4,16), reverse (2048,64,16).
    def target(i):
        return 2 - i[0] if i[0] == i[1] == i[2] else 0

    cores = _als_fixed_rank_sweeps(
        [np.ones((1, 2, 1)) for _ in range(3)], target, [2] * 3, 1e-8, 1
    )
    expected = np.einsum("i,j,k->ijk", [2048.0, 1], [64.0, 1], [16.0, 1]) / (
        (64**2 + 1) * (16**2 + 1)
    )
    actual = np.einsum("i,j,k->ijk", *(c.ravel() for c in cores))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)


def test_exact_axis_threshold_still_checks_interaction():
    def f(p, _):
        if abs(p[0] + 0.358) < 0.1 and abs(p[1] - 0.037) < 0.1:
            return 3
        return float(abs(p[0]) > 0.9)

    fit = ChebyshevApproximation(f, 2, [[-1, 1]] * 2, error_threshold=1, max_n=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit.build(verbose=False)
    assert fit.error_estimate() == 3
    assert any("max_n" in str(w.message) for w in caught)


def test_nonzero_fit_against_zero_has_infinite_relative_error():
    assert _relative_difference(np.array([1e-60, 0]), np.zeros(2)) == np.inf


def test_exact_tail_threshold_allows_validation_without_growth():
    def square(p, _):
        return p[0] ** 2

    # The exact T2 coefficient is 1/2. Use the measured last bit for equality.
    fixed = ChebyshevApproximation(square, 1, [[-1, 1]], [3])
    fixed.build(verbose=False)
    assert fixed.error_estimate() == pytest.approx(0.5)
    fit = ChebyshevApproximation(
        square, 1, [[-1, 1]], error_threshold=fixed.error_estimate(), max_n=6
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [3]
    assert fit.n_evaluations == 3 + 6 + 2
