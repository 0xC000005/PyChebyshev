"""Tests for fits to scattered samples. Expected values are derived by hand."""

import math
import warnings

import numpy as np
import pytest

from pychebyshev import ChebyshevApproximation

DOMAIN = [[0, 2], [-1, 3]]


def cubic(x, y):
    return 1 + 2 * x - y + 3 * x * y**2


def scattered(n, seed=0):
    return np.random.default_rng(seed).uniform([0, -1], [2, 3], (n, 2))


def correlated(n, seed=0):
    """Points within 0.02 of the diagonal of DOMAIN, in units of its size."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.02, 0.98, n)
    u = np.column_stack([t, t + rng.uniform(-0.02, 0.02, n)])
    return np.array([0, -1]) + u * np.array([2, 4])


def test_scattered_points_need_their_own_constructor():
    points = scattered(50)
    with pytest.raises(ValueError, match="expected 2 axes"):
        ChebyshevApproximation.from_values(cubic(*points.T), DOMAIN)


def test_recovers_a_polynomial_with_its_derivatives_and_integral():
    points = scattered(60)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ChebyshevApproximation.from_samples(points, cubic(*points.T), DOMAIN, 3)
    assert model.n_nodes == [4, 4]
    new = scattered(20, seed=1)
    x, y = new.T
    np.testing.assert_allclose(model.eval_batch(new), cubic(x, y), atol=1e-11)
    np.testing.assert_allclose(model.eval_batch(new, [1, 0]), 2 + 3 * y**2, atol=1e-10)
    np.testing.assert_allclose(model.eval_batch(new, [1, 1]), 6 * y, atol=1e-10)
    # Terms: 1 -> 8, 2x -> 16, -y -> -8, 3xy^2 -> 3 * 2 * 28/3 = 56.
    assert model.integrate() == pytest.approx(72, abs=1e-10)


def test_each_dimension_keeps_its_own_column():
    points = np.random.default_rng(0).uniform([0, 10, -5], [1, 20, 5], (80, 3))
    a, b, c = points.T
    model = ChebyshevApproximation.from_samples(
        points, a + 2 * b * c, [[0, 1], [10, 20], [-5, 5]], 2
    )
    assert model.eval([0.25, 12, 3]) == pytest.approx(72.25, abs=1e-10)


def test_one_dimension_accepts_a_flat_list():
    model = ChebyshevApproximation.from_samples([0, 1, 2, 4], [0, 1, 4, 16], [[0, 4]], 2)
    assert model.eval([3]) == pytest.approx(9, abs=1e-12)


def test_more_samples_average_out_noise():
    # 10 terms and noise 0.1: the expected RMS error at the samples is 0.1 * sqrt(10 / n).
    for n in (100, 10_000):
        points = scattered(n)
        noise = np.random.default_rng(1).normal(0, 0.1, n)
        model = ChebyshevApproximation.from_samples(points, cubic(*points.T) + noise, DOMAIN, 3)
        rms = np.sqrt(np.mean((model.eval_batch(points) - cubic(*points.T)) ** 2))
        expected = 0.1 * math.sqrt(10 / n)
        assert expected / 2 < rms < 2 * expected


def test_correlated_samples_warn_and_only_fit_near_the_samples():
    def f(x, y):
        return np.exp(x - y / 2)

    points = correlated(500)
    noise = np.random.default_rng(1).normal(0, 0.01, 500)
    with pytest.warns(UserWarning, match="parts of the domain empty") as caught:
        model = ChebyshevApproximation.from_samples(points, f(*points.T) + noise, DOMAIN, 5)
    assert caught[0].filename == __file__
    new = correlated(500, seed=2)
    assert np.sqrt(np.mean((model.eval_batch(new) - f(*new.T)) ** 2)) < 0.01
    corner = [2, -1]
    assert abs(model.eval(corner) - math.exp(2.5)) > 10
    exact = (math.exp(2) - 1) * 2 * (math.exp(0.5) - math.exp(-1.5))
    assert abs(model.integrate() - exact) > exact


@pytest.mark.parametrize(
    ("points", "rank"),
    [
        (scattered(9), 9),  # one fewer than the 10 terms of degree 3
        (np.column_stack([np.linspace(0, 2, 50), np.linspace(-1, 3, 50)]), 4),  # on a line
    ],
)
def test_samples_that_do_not_determine_the_fit_raise(points, rank):
    with pytest.raises(ValueError, match=f"determine only {rank} of the 10 terms"):
        ChebyshevApproximation.from_samples(points, cubic(*points.T), DOMAIN, 3)


def test_bad_input_raises():
    points, values = scattered(20), np.ones(20)
    with pytest.raises(ValueError, match="expected \\(20,\\)"):
        ChebyshevApproximation.from_samples(points, values[:-1], DOMAIN, 1)
    with pytest.raises(ValueError, match="NaN or Inf"):
        ChebyshevApproximation.from_samples(points, values * np.nan, DOMAIN, 1)
    points[3, 1] = 3.5
    with pytest.raises(ValueError, match="points\\[3, 1\\]=3.5 is outside"):
        ChebyshevApproximation.from_samples(points, values, DOMAIN, 1)
