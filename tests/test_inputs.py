"""Constructors own their inputs, and invalid arguments raise ValueError."""

from collections.abc import Sequence
from typing import get_type_hints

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


def evaluators(model):
    """Every evaluation method as ``call(point, order) -> float``."""
    if isinstance(model, ChebyshevTT):
        return [lambda p, o: model.eval_multi(p, [o])[0]]
    single = [lambda p, o: model.eval(p, o)]
    if isinstance(model, ChebyshevApproximation):
        return [
            *single,
            lambda p, o: model.vectorized_eval(p, o),
            lambda p, o: model.vectorized_eval_multi(p, [o])[0],
            lambda p, o: model.vectorized_eval_batch([p], o)[0],
        ]
    single.append(lambda p, o: model.eval_multi(p, [o])[0])
    if isinstance(model, ChebyshevSpline):
        single.append(lambda p, o: model.eval_batch([p], o)[0])
    return single


@pytest.mark.parametrize("kind", KINDS)
def test_evaluation_rejects_invalid_orders(kind):
    model = make(kind, [[0, 1], [0, 1]], [3, 3])
    for call in evaluators(model):
        for order in ([-1, 0], [3, 0], [1.0, 0], [0], [0, 0, 1]):
            with pytest.raises(ValueError, match="derivative_order"):
                call([0.2, 0.5], order)


@pytest.mark.parametrize("kind", KINDS)
def test_evaluation_rejects_points_outside_the_domain(kind):
    model = make(kind, [[0, 1], [0, 2]], [3, 3])
    calls = [lambda p, call=call: call(p, [0, 0]) for call in evaluators(model)]
    if kind == "tt":
        calls += [model.eval, lambda p: model.eval_batch([p])[0]]
    for call in calls:
        assert call([0, 2]) == pytest.approx(4.0, abs=1e-14)
        assert call([1, 0]) == pytest.approx(1.0, abs=1e-14)
        for point in ([1.5, 0], [0, np.nextafter(0, -1)], [np.nan, 0], [0, np.inf], [0], [0, 0, 0]):
            with pytest.raises(ValueError, match="point"):
                call(point)


def test_batch_evaluation_names_the_first_bad_point_and_accepts_none():
    model = make("dense", [[0, 1], [0, 2]], [3, 3])
    with pytest.raises(ValueError, match=r"points\[1, 1\]=3.0 is outside domain \[0.0, 2.0\]"):
        model.vectorized_eval_batch([[0, 1], [0, 3], [5, 0]], [0, 0])
    assert model.vectorized_eval_batch(np.empty((0, 2)), [0, 0]).shape == (0,)


def test_reordered_tensor_train_checks_the_callers_axes():
    tt = make("tt", [[0, 1], [5, 9]], [3, 4]).reorder([1, 0])
    for call in (tt.eval, lambda p: tt.eval_multi(p, [[0, 0]])[0], lambda p: tt.eval_batch([p])[0]):
        assert call([0.5, 8]) == pytest.approx(16.5, abs=1e-13)
        with pytest.raises(ValueError, match=r"0.*=8.0 is outside domain \[0"):
            call([8, 0.5])


@pytest.mark.parametrize("kind", KINDS)
def test_evaluation_supports_every_order_up_to_the_maximum(kind):
    def quartic(x, _):
        return x[0] ** 4 + x[1]

    model = make(kind, [[0, 2], [0, 1]], [5, 3], quartic, max_derivative_order=4)
    for call in evaluators(model):
        assert call([1.5, 0.5], [3, 0]) == pytest.approx(36.0, abs=1e-9)
        assert call([1.5, 0.5], [4, 0]) == pytest.approx(24.0, abs=1e-9)


def test_raising_the_maximum_order_of_a_loaded_spline_takes_effect(tmp_path):
    def cubic(x, _):
        return x[0] ** 3 + x[1]

    make("spline", [[0, 1], [0, 1]], [4, 3], cubic).save(tmp_path / "s.pcb", format="binary")
    spline = ChebyshevSpline.load(tmp_path / "s.pcb")
    spline.max_derivative_order = 3
    assert spline.eval([0.2, 0.5], [3, 0]) == pytest.approx(6.0, abs=1e-10)


def test_roots_and_extrema_at_the_edge_stay_in_the_domain():
    lo, hi = -0.3, 0.1
    assert 0.5 * (lo + hi) + 0.5 * (hi - lo) > hi  # The mapping alone rounds past the edge.
    model = ChebyshevApproximation(lambda x, _: x[0] - hi, 1, [[lo, hi]], [2])
    model.build(verbose=False)
    (root,) = model.roots()
    assert root == hi
    assert model.eval([root], [0]) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("kind", KINDS)
def test_slices_fixed_values_and_bounds_reject_nan(kind):
    model = make(kind, [[0, 1], [0, 1]], [3, 3])
    nan = np.nan
    for call in (
        lambda: model.slice((0, nan)),
        lambda: model.roots(dim=0, fixed={1: nan}),
        lambda: model.minimize(dim=0, fixed={1: nan}),
        lambda: model.maximize(dim=0, fixed={1: nan}),
    ):
        with pytest.raises(ValueError, match="(?i)value nan for dim . (is )?outside domain"):
            call()
    for bounds in ((nan, 0.5), (0.5, nan)):
        with pytest.raises(ValueError, match="bounds .*nan.* for dim 0"):
            model.integrate(dims=0, bounds=bounds)


def test_factories_accept_typed_inputs():
    domain, n_nodes = Domain([(0, 1)]), Ns([3])
    for cls, extra in ((ChebyshevApproximation, ()), (ChebyshevSpline, ([[]],)), (ChebyshevTT, ())):
        cls.nodes(1, domain, n_nodes, *extra)
        values = [np.ones(3)] if cls is ChebyshevSpline else np.ones(3)
        model = cls.from_values(values, 1, domain, n_nodes, *extra)
        assert model.domain == [[0, 1]]
        assert model.integrate() == pytest.approx(1.0, abs=1e-15)


def test_slider_eval_multi_requires_a_build():
    slider = ChebyshevSlider(bilinear, 2, [[0, 1], [0, 1]], [3, 3], [[0], [1]], [0, 0])
    with pytest.raises(RuntimeError, match="build"):
        slider.eval_multi([0, 0], [[0, 0]])


def test_slider_survives_a_function_that_changes_its_point():
    def f(x, _):
        x[0] *= 2
        return x[0] + x[1]

    slider = make("slider", [[-1, 1]] * 2, [6, 6], f, pivot_point=[0.3, 0.2])
    assert slider.pivot_point == [0.3, 0.2]
    assert slider.eval([0.5, 0.5], [0, 0]) == pytest.approx(1.5, abs=1e-14)


def test_automatic_sizing_survives_a_function_that_changes_its_point():
    def f(x, _):
        value = np.sin(3 * x[0]) * x[1]
        x[0] *= 0.5
        return value

    model = ChebyshevApproximation(f, 2, [[0, 1]] * 2, error_threshold=1e-8)
    model.build(verbose=False)
    assert model.n_nodes == [12, 3]


def test_numpy_node_counts_print_as_plain_integers():
    domain, counts = [[0, 1], [2, 3]], np.array([4, 5])
    models = [
        ChebyshevApproximation(bilinear, 2, domain, counts),
        ChebyshevSpline(bilinear, 2, domain, list(counts), [[], []]),
        ChebyshevSlider(bilinear, 2, domain, counts, [[0], [1]], [0, 2]),
        ChebyshevTT(bilinear, 2, domain, counts),
    ]
    for model in models:
        assert repr(model.n_nodes) == "[4, 5]"
    nested = ChebyshevSpline(bilinear, 2, domain, [counts, [6]], [[0.5], []])
    assert repr(nested.n_nodes) == "[[4, 5], [6]]"


@pytest.mark.parametrize("model", [
    ChebyshevApproximation(bilinear, 2, [[0, 1], [0, 1]], [3, 3]),
    ChebyshevSpline(bilinear, 2, [[0, 1], [0, 1]], [3, 3], [[0.5], []]),
    ChebyshevSlider(bilinear, 2, [[0, 1], [0, 1]], [3, 3], [[0], [1]], [0, 0]),
], ids=["dense", "spline", "slider"])
def test_an_unbuilt_model_cannot_be_scaled(model):
    for scale in (lambda m: 2 * m, lambda m: m / 2, lambda m: -m, lambda m: m.__imul__(2)):
        with pytest.raises(RuntimeError, match="build"):
            scale(model)


@pytest.mark.parametrize("cls", [ChebyshevApproximation, ChebyshevSpline, ChebyshevSlider, ChebyshevTT])
def test_type_hints_match_the_documented_inputs(cls):
    grids = [cls.__init__]
    if cls is not ChebyshevSlider:
        grids += [cls.nodes, cls.from_values]
    for method in grids:
        hints = get_type_hints(method)
        for argument, typed in (("domain", Domain), ("n_nodes", Ns)):
            assert typed in hints[argument].__args__
            assert any(getattr(h, "__origin__", None) is Sequence for h in hints[argument].__args__)
    assert Sequence[float] in get_type_hints(cls.eval)["point"].__args__
    multi = cls.vectorized_eval_multi if cls is ChebyshevApproximation else cls.eval_multi
    assert get_type_hints(multi)["derivative_orders"] == Sequence[Sequence[int]]


def test_auto_knots_accepts_a_typed_domain():
    spline = ChebyshevSpline.auto_knots(lambda x, _: abs(x[0]), 1, Domain([(-1, 2)]))
    assert spline.knots[0] == pytest.approx([0.0], abs=1e-9)
