"""Reference projections and adaptive sampling contracts."""

import math
import warnings

import numpy as np
import pytest

from pychebyshev import ChebyshevApproximation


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


def test_validation_accepts_exact_threshold_hit():
    fit = ChebyshevApproximation(
        lambda p, _: float(abs(p[0]) > 0.9), 1, [[-1, 1]], error_threshold=1, max_n=6
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [3]
    assert fit.error_estimate() == 1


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


def test_probe_grid_can_share_a_node_with_the_fitted_grid():
    # Three and five nodes both include the midpoint.
    model = ChebyshevApproximation(
        lambda x, _: 2 + x[0], 1, [[-1, 1]], error_threshold=1e-12, max_n=5
    )
    model.build(verbose=False)
    assert model.n_nodes == [3]
    assert model.n_evaluations == 3 + 5 + 2
    assert model.error_estimate() < 1e-15
