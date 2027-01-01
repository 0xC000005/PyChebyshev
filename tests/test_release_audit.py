"""Wrong answers and accepted bad input found while checking version 0.22.0."""

import itertools
import math

import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)


def t3(u):
    return 4 * u**3 - 3 * u


@pytest.mark.parametrize("dims", [3, 4, 5])
def test_automatic_nodes_see_a_product_that_vanishes_on_every_axis(dims):
    for i, j, k in itertools.permutations(range(dims), 3):
        if i > j:
            continue

        def f(x, i=i, j=j, k=k):
            return t3(x[i]) * t3(x[j]) * (x[i] - x[k])

        model = ChebyshevApproximation(f, [[-1, 1]] * dims, error_threshold=1e-8, max_n=6).build()
        point = [0.0] * dims
        point[i], point[j], point[k] = 0.5, 0.5, -0.5
        assert model.eval(point) == pytest.approx(1, abs=1e-8), (i, j, k)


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


def test_failed_automatic_rebuild_keeps_the_last_fit():
    fail = False

    def f(x):
        if fail:
            raise ArithmeticError
        return math.exp(x[0])

    model = ChebyshevApproximation(f, [[0, 2]], error_threshold=1e-8).build()
    nodes, estimate = model.n_nodes, model.error_estimate()
    fail = True
    with pytest.raises(ArithmeticError):
        model.build()
    assert model.eval([1.5]) == pytest.approx(math.exp(1.5), abs=1e-7)
    assert (model.n_nodes, model.error_estimate()) == (nodes, estimate)


@pytest.mark.parametrize("pivot", [5, math.nan])
def test_slider_pivot_must_be_inside_the_domain(pivot):
    with pytest.raises(ValueError, match="pivot_point"):
        ChebyshevSlider(sum, [[0, 1]] * 2, [4, 4], [[0], [1]], [0.5, pivot])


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


def test_reorder_to_the_same_order_keeps_the_larger_rank_limit():
    one = ChebyshevTT(lambda x: 1.0, [[-1, 1]] * 2, [3, 3], max_rank=1).build(method="svd")
    total = one.reorder([0, 1], max_rank=2) + product_tt(max_rank=1)
    assert total.eval([1, 1]) == pytest.approx(2)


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
