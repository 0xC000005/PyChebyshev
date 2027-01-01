"""Constructors own their inputs, and invalid arguments raise ValueError."""

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
    Domain,
    Ns,
    SpecialPoints,
)

KINDS = ("dense", "spline", "slider", "tt")


def bilinear(x, _):
    return x[0] + 2 * x[1]


def make(kind, domain, n_nodes, function=bilinear, **options):
    """Build a 2-D model. Every option is an extra constructor argument."""
    if kind == "dense":
        model = ChebyshevApproximation(function, 2, domain, n_nodes, **options)
    elif kind == "spline":
        options.setdefault("knots", [[0.5], []])
        model = ChebyshevSpline(function, 2, domain, n_nodes, **options)
    elif kind == "slider":
        options.setdefault("partition", [[0], [1]])
        options.setdefault("pivot_point", [0.5, 0.5])
        model = ChebyshevSlider(function, 2, domain, n_nodes, **options)
    else:
        model = ChebyshevTT(function, 2, domain, n_nodes, **options)
    model.build(verbose=False)
    return model


def value(model, point):
    return model.eval(point) if isinstance(model, ChebyshevTT) else model.eval(point, [0, 0])


@pytest.mark.parametrize("kind", KINDS)
def test_changing_the_inputs_leaves_the_model_alone(kind):
    domain, n_nodes = [[0.0, 1.0], [0.0, 1.0]], [4, 5]
    model = make(kind, domain, n_nodes)
    domain[0][1] = 9.0
    n_nodes[0] = 9
    assert model.domain == [[0.0, 1.0], [0.0, 1.0]]
    assert model.n_nodes == [4, 5]
    assert value(model, [0.25, 0.5]) == pytest.approx(1.25, abs=1e-14)
    assert model.integrate() == pytest.approx(1.5, abs=1e-14)


def test_changing_the_knots_or_partition_leaves_the_model_alone():
    knots, partition = [[0.5], []], [[0], [1]]
    spline = make("spline", [[0, 1], [0, 1]], [3, 3], lambda x, _: abs(x[0] - 0.5), knots=knots)
    slider = make("slider", [[0, 1], [0, 1]], [3, 3], partition=partition)
    knots[0][0] = 0.2
    partition.reverse()
    assert spline.eval([0.4, 0.0], [0, 0]) == pytest.approx(0.1, abs=1e-15)
    assert slider.eval([0.5, 0.2], [1, 0]) == pytest.approx(1.0, abs=1e-14)


def test_changing_the_supplied_values_or_special_points_leaves_the_model_alone():
    values = [np.ones(3), np.ones(3)]
    spline = ChebyshevSpline(None, 1, [[0, 1]], [3], [[0.5]], defer_build=True)
    spline.set_original_function_values(values)
    values[0][:] = 9.0
    assert spline.eval([0.2], [0]) == pytest.approx(1.0, abs=1e-15)

    domain = [[0.0, 1.0]]
    tt = ChebyshevTT.from_values(np.ones(3), 1, domain, [3])
    domain[0][1] = 2.0
    assert tt.integrate() == pytest.approx(1.0, abs=1e-15)

    points = [[]]
    dense = ChebyshevApproximation(None, 1, [[0, 1]], [3], special_points=points, defer_build=True)
    points[0].append(0.5)
    assert dense.get_special_points() == [[]]


@pytest.mark.parametrize("kind", KINDS)
def test_typed_and_tuple_inputs_match_lists(kind):
    domain, n_nodes = [[0.0, 1.0], [0.0, 2.0]], [3, 4]
    plain = make(kind, domain, n_nodes)
    options = {"partition": ((0,), (1,))} if kind == "slider" else {}
    if kind == "spline":
        options = {"knots": ((0.5,), ())}
    typed = make(kind, Domain([(0.0, 1.0), (0.0, 2.0)]), Ns([3, 4]), **options)
    assert typed.domain == plain.domain == domain
    assert typed.n_nodes == plain.n_nodes == n_nodes
    total = typed + typed + plain
    assert value(total, [0.25, 1.0]) == pytest.approx(6.75, abs=1e-13)


def test_typed_special_points_still_select_a_spline():
    model = ChebyshevApproximation(
        lambda x, _: abs(x[0]), 1, Domain([(-1, 1)]), [[3, 3]], special_points=SpecialPoints([[0.0]])
    )
    model.build(verbose=False)
    assert model.eval([-0.25], [0]) == pytest.approx(0.25, abs=1e-15)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "domain, n_nodes",
    [([[0, 1]] * 3, [3, 3]), ([[0, 1]], [3, 3]), ([[0, 1]] * 2, [3, 3, 3]), ([[0, 1]] * 2, [3])],
)
def test_constructors_reject_mismatched_lengths(kind, domain, n_nodes):
    with pytest.raises(ValueError, match="num_dimensions=2"):
        make(kind, domain, n_nodes)


def test_constructors_reject_mismatched_knots_pivot_and_special_points():
    domain = [[0, 1], [0, 1]]
    with pytest.raises(ValueError, match="knots has 1 entries"):
        make("spline", domain, [3, 3], knots=[[0.5]])
    with pytest.raises(ValueError, match="pivot_point has 3 entries"):
        make("slider", domain, [3, 3], pivot_point=[0, 0, 0])
    with pytest.raises(ValueError, match="domain has 1 entries"):
        ChebyshevApproximation(bilinear, 2, [[0, 1]], [[3, 3], [3]], special_points=[[0.5], []])


@pytest.mark.parametrize("bounds", [[0, np.inf], [np.nan, 1], [1, 0], [1, 1]])
def test_factories_reject_invalid_domains(bounds):
    for call in (
        lambda: ChebyshevApproximation.from_values(np.ones(3), 1, [bounds], [3]),
        lambda: ChebyshevSpline.from_values([np.ones(3)], 1, [bounds], [3], [[]]),
        lambda: ChebyshevTT.from_values(np.ones(3), 1, [bounds], [3]),
        lambda: ChebyshevApproximation.nodes(1, [bounds], [3]),
        lambda: ChebyshevSpline.nodes(1, [bounds], [3], [[]]),
        lambda: ChebyshevTT.nodes(1, [bounds], [3]),
    ):
        with pytest.raises(ValueError, match="finite bounds with lo < hi"):
            call()


def test_values_can_be_set_without_deferring_the_build():
    model = ChebyshevApproximation(bilinear, 2, [[-1, 1], [0, 2]], [3, 4])
    points = model.get_evaluation_points()
    model.set_original_function_values((points[:, 0] * points[:, 1]).reshape(3, 4))
    assert model.vectorized_eval([0.5, 1.5], [0, 0]) == pytest.approx(0.75, abs=1e-14)
    assert model.vectorized_eval([0.5, 1.5], [1, 0]) == pytest.approx(1.5, abs=1e-14)
