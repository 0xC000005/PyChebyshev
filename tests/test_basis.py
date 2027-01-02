"""The basis matrix, checked against polynomials by hand and models with a known solution."""

import numpy as np
import pytest
from numpy.polynomial.hermite_e import hermegauss

from pychebyshev import ChebyshevApproximation

DOMAIN = [[0, 2], [-1, 1]]
POINTS = np.array([[0.3, -0.7], [1.0, 0.0], [2.0, 1.0], [0.0, 0.25]])  # y = 0 is a node.


def grid(domain, n_nodes):
    return ChebyshevApproximation(None, domain, n_nodes, defer_build=True)


@pytest.mark.parametrize("order, expected", [
    (None, lambda x, y: x**3 * y + 2 * y**4),
    ([1, 0], lambda x, y: 3 * x**2 * y),
    ([0, 2], lambda x, y: 24 * y**2),
    ([2, 1], lambda x, y: 6 * x),
])
def test_values_and_derivatives_of_a_polynomial(order, expected):
    model = grid(DOMAIN, [4, 5])
    x, y = model.get_evaluation_points().T
    got = model.basis(POINTS, order) @ (x**3 * y + 2 * y**4)
    np.testing.assert_allclose(got, expected(*POINTS.T), atol=1e-12)


def test_a_node_selects_its_own_value():
    model = grid(DOMAIN, [4, 5])
    np.testing.assert_array_equal(model.basis(model.get_evaluation_points()), np.eye(20))


def test_one_input_accepts_a_flat_array():
    # The line through the two nodes, 0.5 -+ sqrt(2) / 4.
    a = np.sqrt(2) / 4
    got = grid([[0, 1]], [2]).basis([0.0, 0.5])
    np.testing.assert_allclose(got, [[(a + 0.5) / (2 * a), (a - 0.5) / (2 * a)], [0.5, 0.5]])


def test_a_built_model_has_the_same_matrix_and_an_unbuilt_one_has_none():
    model = ChebyshevApproximation(lambda p: p[0] * p[1], DOMAIN, [4, 5])
    with pytest.raises(RuntimeError, match=r"Call build\(\) first"):
        model.basis(POINTS)
    np.testing.assert_array_equal(model.build().basis(POINTS), grid(DOMAIN, [4, 5]).basis(POINTS))


def test_a_point_outside_the_domain_is_an_error():
    with pytest.raises(ValueError, match="outside domain"):
        grid(DOMAIN, [4, 5]).basis([[0.5, 1.5]])


def test_pricing_equation_has_burnsides_solution():
    """Price-dividend ratio when dividend growth is an AR(1). Burnside (1998) sums it exactly."""
    beta, theta, mean, rho, sigma = 0.95, -1.5, 0.0179, -0.139, 0.0348
    shocks, weights = hermegauss(9)
    weights = weights / weights.sum()

    model = grid([[mean - 0.3, mean + 0.3]], [12])
    x = model.get_evaluation_points()[:, 0]
    P = np.zeros((12, 12))
    for shock, weight in zip(shocks, weights, strict=True):
        growth = mean + rho * (x - mean) + sigma * shock
        P += weight * beta * np.exp(theta * growth)[:, None] * model.basis(growth)
    model.set_original_function_values(np.linalg.solve(np.eye(12) - P, P.sum(axis=1)))

    i = np.arange(1, 2000)
    a = theta * mean * i + (theta * sigma / (1 - rho)) ** 2 / 2 * (
        i - 2 * rho * (1 - rho**i) / (1 - rho) + rho**2 * (1 - rho ** (2 * i)) / (1 - rho**2)
    )
    b = theta * rho * (1 - rho**i) / (1 - rho)
    for deviation in [-0.25, 0.0, 0.1]:
        exact = np.sum(beta**i * np.exp(a + b * deviation))
        assert model.eval([mean + deviation]) == pytest.approx(exact, rel=1e-8)


def test_policy_iteration_finds_the_brock_mirman_policy():
    """Growth with log utility and full depreciation: save alpha * beta of output."""
    alpha, beta, rho, sigma = 0.36, 0.95, 0.9, 0.02
    shocks, weights = hermegauss(5)
    weights = weights / weights.sum()

    model = grid([[0.05, 0.6], [-0.6, 0.6]], [20, 5])
    capital, z = model.get_evaluation_points().T
    output = np.exp(z) * capital**alpha
    saved = 0.3 * output

    def expected(order):
        return beta * sum(
            weight * model.basis(np.column_stack([saved, rho * z + sigma * shock]), order)
            for shock, weight in zip(shocks, weights, strict=True)
        )

    for _ in range(4):
        spent = output - saved
        value = np.linalg.solve(np.eye(100) - expected([0, 0]), np.log(spent))
        slope, curvature = expected([1, 0]) @ value, expected([2, 0]) @ value
        saved = saved + (slope - 1 / spent) / (1 / spent**2 - curvature)
    np.testing.assert_allclose(saved, alpha * beta * output, rtol=1e-4)
