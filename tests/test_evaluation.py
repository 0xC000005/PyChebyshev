"""The same evaluation methods on all four classes."""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)

DOMAIN = [[-1, 1], [0, 3], [2, 2.5]]
COUNTS = [9, 7, 5]
KINDS = ["dense", "spline", "slider", "tt", "reordered"]


def smooth(x):
    return math.sin(x[0]) * x[1] + math.exp(-x[1]) + x[2] ** 2


def make(kind, domain=DOMAIN, counts=COUNTS, function=smooth, max_derivative_order=2):
    options = {"max_derivative_order": max_derivative_order}
    if kind == "dense":
        model = ChebyshevApproximation(function, domain, counts, **options)
    elif kind == "spline":
        knots = [[0.25], *[[] for _ in domain[1:]]]
        model = ChebyshevSpline(function, domain, counts, knots, **options)
    elif kind == "slider":
        groups = [[d] for d in range(len(domain))]
        if len(domain) == 3:
            groups = [[2], [0, 1]]
        model = ChebyshevSlider(
            function, domain, counts, groups, [lo + 0.1 for lo, _ in domain], **options
        )
    else:
        model = ChebyshevTT(function, domain, counts, **options)
    model.build(verbose=False)
    return model.reorder([2, 0, 1]) if kind == "reordered" else model


@pytest.mark.parametrize("kind", KINDS)
def test_batches_match_single_points_for_every_order(kind):
    model = make(kind)
    lo, hi = np.transpose(DOMAIN)
    points = np.random.default_rng(1).uniform(lo, hi, (7, 3))
    for order in itertools.product(range(3), repeat=3):
        batch = model.eval_batch(points, order)
        assert batch.shape == (7,)
        single = [model.eval(list(p), order) for p in points]
        assert batch == pytest.approx(single, rel=1e-9, abs=1e-8), order
        assert [model.eval_multi(p, [order])[0] for p in points] == single
        id_ = model.get_derivative_id(order)
        assert np.array_equal(model.eval_batch(points, derivative_id=id_), batch)


def test_batch_derivatives_of_a_train_and_a_slider_are_exact():
    def polynomial(x):
        return x[0] ** 3 * x[1] + x[2] ** 2

    points = np.array([[0.5, 1.0, 2.1], [-0.25, 2.0, 2.4]])
    x, y, z = points.T
    for kind in ("slider", "tt", "reordered"):
        model = make(kind, function=polynomial)
        for order, exact in [
            (None, x**3 * y + z**2), ([1, 1, 0], 3 * x**2), ([2, 0, 0], 6 * x * y),
            ([0, 0, 1], 2 * z), ([1, 0, 1], 0 * x),
        ]:
            assert model.eval_batch(points, order) == pytest.approx(exact, abs=1e-10)


@pytest.mark.parametrize("kind", KINDS)
def test_a_batch_takes_several_orders(kind):
    model = make(kind, function=lambda x: x[0] ** 3 * x[1] + x[2] ** 2)
    lo, hi = np.transpose(DOMAIN)
    # More points than one block of a tensor train. The first two are corners.
    points = np.vstack([lo, hi, np.random.default_rng(2).uniform(lo, hi, (2100, 3))])
    x, y, z = points.T
    exact = {
        (0, 0, 1): 2 * z, (1, 0, 0): 3 * x**2 * y, (0, 0, 0): x**3 * y + z**2,
        (1, 1, 0): 3 * x**2, (0, 1, 0): x**3, (2, 0, 0): 6 * x * y, (1, 0, 1): 0 * x,
    }
    orders = [*exact, (1, 0, 0)]
    expected = np.column_stack([*exact.values(), 3 * x**2 * y])
    assert model.eval_batch(points, orders) == pytest.approx(expected, abs=1e-9)
    assert model.eval_batch(points, iter(orders)) == pytest.approx(expected, abs=1e-9)
    assert model.eval_batch(points, np.array(orders[:1])).shape == (2102, 1)
    assert model.eval_batch(np.empty((0, 3)), orders).shape == (0, 8)
    for wrong in ([[1, 0]], [[3, 0, 0]], [[1, 0, 0], 0], []):
        with pytest.raises((ValueError, TypeError)):
            model.eval_batch(points, wrong)
    with pytest.raises(ValueError, match="not both"):
        model.eval_batch(points, orders, derivative_id=0)


@pytest.mark.parametrize("kind", KINDS)
def test_no_order_means_the_value(kind):
    model, point = make(kind), [0.5, 1.0, 2.25]
    value = model.eval(point)
    assert type(value) is float
    assert value == model.eval(point, [0, 0, 0])
    assert np.array_equal(model.eval_batch([point]), model.eval_batch([point], [0, 0, 0]))


@pytest.mark.parametrize("kind", KINDS)
def test_derivative_ids(kind):
    model, point = make(kind), [0.5, 1.0, 2.25]
    assert model.get_derivative_id([1, 0, 0]) == 0
    assert model.get_derivative_id((0, 1, 0)) == 1
    assert model.get_derivative_id([1, 0, 0]) == 0
    assert model.eval(point, derivative_id=1) == model.eval(point, [0, 1, 0])
    assert model.clone().get_derivative_id([0, 1, 0]) == 1
    for id_ in (2, -1):
        with pytest.raises(KeyError, match="unknown derivative_id"):
            model.eval(point, derivative_id=id_)
    with pytest.raises(ValueError, match="not both"):
        model.eval_batch([point], [0, 0, 0], derivative_id=0)
    assert (2 * model).get_derivative_id([0, 0, 2]) == 0


@pytest.mark.parametrize("kind", KINDS[:4])
def test_one_input_accepts_a_flat_batch(kind):
    model = make(kind, [[-1, 1]], [12], lambda x: math.sin(x[0]))
    x = np.linspace(-1, 1, 6)
    for order in ([0], [1]):
        flat = model.eval_batch(x, order)
        assert flat.shape == (6,)
        assert np.array_equal(model.eval_batch(x, [order]), flat[:, None])
        assert np.array_equal(flat, model.eval_batch(x[:, None], order))
    assert model.eval_batch(list(x)) == pytest.approx(np.sin(x), abs=1e-9)
    with pytest.raises(ValueError, match="points must have shape"):
        make(kind).eval_batch([0.5, 1.0, 2.25])


def test_reordered_train_reports_the_callers_grid():
    model = make("tt")
    moved = model.reorder([2, 0, 1])
    assert moved.dim_order == [2, 0, 1]
    assert (moved.domain, moved.n_nodes) == (DOMAIN, COUNTS)
    left = moved.slice((1, 1.0))
    assert (left.domain, left.n_nodes, left.dim_order) == ([[-1, 1], [2, 2.5]], [9, 5], [1, 0])
    left = moved.integrate(dims=[0])
    assert (left.domain, left.n_nodes, left.dim_order) == ([[0, 3], [2, 2.5]], [7, 5], [1, 0])
    with pytest.raises(ValueError, match="reorder"):
        _ = model + moved
    with pytest.raises(ValueError, match="reorder"):
        model.inner_product(moved)


def test_reordered_train_slices_and_extrudes_several_dimensions():
    model = make("tt")
    moved = model.reorder([1, 2, 0])
    line = moved.slice([(0, 0.5), (2, 2.25)])
    assert (line.domain, line.n_nodes) == ([[0, 3]], [7])
    assert line.eval([1.5]) == pytest.approx(model.eval([0.5, 1.5, 2.25]), abs=1e-10)

    larger = moved.extrude([(4, (5, 6), 3), (0, (-9, -8), 4)])
    assert larger.domain == [[-9, -8], *DOMAIN, [5, 6]]
    assert larger.n_nodes == [4, *COUNTS, 3]
    point = [0.5, 1.5, 2.25]
    assert larger.eval([-8.5, *point, 5.5]) == pytest.approx(model.eval(point), abs=1e-10)
    assert larger.eval([-8.5, *point, 5.5], [0, 0, 1, 0, 0]) == pytest.approx(
        model.eval(point, [0, 1, 0]), abs=1e-8
    )
    back = larger.slice([(0, -8.5), (4, 5.5)])
    assert (back.domain, back.n_nodes) == (DOMAIN, COUNTS)
    assert np.abs(back.to_dense() - model.to_dense()).max() < 1e-10


@pytest.mark.parametrize("kind", KINDS)
def test_summary_shows_the_descriptor(kind):
    model = make(kind)
    assert model.built
    assert "Descriptor" not in str(model)
    model.descriptor = "vega surface"
    assert "\n  Descriptor:  vega surface\n" in str(model)


@pytest.mark.parametrize("kind", KINDS)
def test_only_copies_and_reordered_models_keep_the_descriptor(kind):
    model = make(kind)
    model.descriptor = "source"
    assert model.clone().descriptor == "source"
    if kind in ("tt", "reordered"):
        assert model.reorder([1, 2, 0]).descriptor == "source"
    for derived in (
        model.slice(0, 0.5),
        model.extrude((3, (0, 1), 3)),
        model.integrate(dims=0),
        model + model,
        model - model,
        -model,
        model * 2,
        model / 2,
    ):
        assert derived.descriptor == ""
    model *= 2
    assert model.descriptor == "source"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bounds", [None, [(-1, 0), (0, 1)]])
def test_integrate_rejects_a_repeated_dimension(kind, bounds):
    with pytest.raises(ValueError, match="dim 0 is given more than once"):
        make(kind).integrate(dims=[0, 0], bounds=bounds)


@pytest.mark.parametrize(
    "model",
    [
        ChebyshevApproximation(sum, [[0, 1]] * 2, [3, 3]),
        ChebyshevApproximation(sum, [[0, 1]] * 2, error_threshold=1e-6),
        ChebyshevSpline(sum, [[0, 1]] * 2, [3, 3], [[0.5], []]),
        ChebyshevSlider(sum, [[0, 1]] * 2, [3, 3], [[0], [1]], [0, 0]),
        ChebyshevTT(sum, [[0, 1]] * 2, [3, 3]),
    ],
)
def test_build_is_silent_and_returns_the_model(model, capsys):
    assert model.build() is model
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("kind", KINDS)
def test_slice_takes_one_pair_or_a_list(kind):
    model = make(kind)
    expected = model.eval([0.5, 1.0, 2.25])
    for plane in (model.slice(1, 1.0), model.slice((1, 1.0)), model.slice([(1, 1.0)])):
        assert plane.domain == [[-1, 1], [2, 2.5]]
        assert plane.eval([0.5, 2.25]) == pytest.approx(expected, abs=1e-10)
    line = model.slice([(0, 0.5), (1, 1.0)])
    assert line.eval([2.25]) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("kind", KINDS)
def test_integrating_out_every_dimension_is_an_error(kind):
    model = make(kind)
    for dims, bounds in [([0, 1, 2], None), ((2, 0, 1), [None] * 3)]:
        with pytest.raises(ValueError, match=r"call integrate\(\)"):
            model.integrate(dims, bounds)
    half = model.integrate(bounds=[(0, 1), None, None])
    left = model.integrate([0, 1], [(0, 1), None])
    assert type(half) is float
    assert half == pytest.approx(left.integrate(), rel=1e-12)
    with pytest.raises(ValueError, match=r"call integrate\(\)"):
        left.integrate(dims=0)


@pytest.mark.parametrize("kind", ["approx", "spline", "slider", "tt"])
def test_old_pickles_give_a_clear_error(kind):
    cls = {"approx": ChebyshevApproximation, "spline": ChebyshevSpline,
           "slider": ChebyshevSlider, "tt": ChebyshevTT}[kind]
    path = Path(__file__).parent / f"fixtures/{kind}_0.21.1.pkl"
    with pytest.raises(ValueError, match=r"pickled by pychebyshev 0\.21\.1.*Build it again"
                       ".*one node count per dimension"):
        cls.load(path)


@pytest.mark.parametrize("kind", KINDS)
def test_in_place_arithmetic_changes_the_model_and_keeps_its_ids(kind):
    model, other, point = make(kind), make(kind), [0.3, 1, 2.2]
    slope = model.get_derivative_id([1, 0, 0])
    expected = model.eval(point, [1, 0, 0])
    alias = model
    for step, factor in [("+=", 2), ("*=", 6), ("-=", 5), ("/=", 2.5)]:
        if step == "+=":
            model += other
        elif step == "*=":
            model *= 3
        elif step == "-=":
            model -= other
        else:
            model /= 2
        assert model is alias
        assert model.eval(point, derivative_id=slope) == pytest.approx(factor * expected, rel=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_building_without_a_function_is_a_clear_error(kind):
    copy = make(kind).clone()
    with pytest.raises(RuntimeError, match="no function assigned"):
        copy.build()
    copy.function = smooth
    assert copy.build() is copy


@pytest.mark.parametrize("model", [
    ChebyshevApproximation(smooth, DOMAIN, error_threshold=1e-6),
    ChebyshevSpline(smooth, DOMAIN, COUNTS, [[0.25], [], []]),
    ChebyshevSlider(smooth, DOMAIN, COUNTS, [[2], [0, 1]], [0, 1, 2]),
], ids=["automatic", "spline", "slider"])
def test_a_grid_that_does_not_exist_yet_is_a_clear_error(model):
    with pytest.raises(RuntimeError, match=r"Call build\(\) first"):
        model.get_evaluation_points()
    if not isinstance(model, ChebyshevSlider):
        with pytest.raises(RuntimeError, match=r"Call build\(\) first"):
            model.get_num_evaluation_points()


def test_a_deferred_spline_gives_its_grid_before_it_has_values():
    spline = ChebyshevSpline(None, DOMAIN, COUNTS, [[0.25], [], []], defer_build=True)
    assert spline.get_num_evaluation_points() == 2 * 9 * 7 * 5
    assert spline.get_evaluation_points().shape == (2 * 9 * 7 * 5, 3)


def nan_above_15(x):
    return math.nan if x[1] > 15 else sum(x)


NAN_DOMAIN = [[0, 1], [10, 20], [100, 200]]


@pytest.mark.parametrize(
    "build",
    [
        lambda f, d, n: ChebyshevApproximation(f, d, n).build(),
        lambda f, d, n: ChebyshevApproximation(f, d, n, n_workers=2).build(),
        lambda f, d, n: ChebyshevApproximation(f, d, error_threshold=1e-6).build(),
        lambda f, d, n: ChebyshevSpline(f, d, n, [[0.5], [], []]).build(),
        lambda f, d, n: ChebyshevSpline.auto_knots(f, d),
        lambda f, d, n: ChebyshevSlider(f, d, n, [[2], [1, 0]], [0.5, 12, 150]).build(),
        lambda f, d, n: ChebyshevSlider(f, d, n, [[2], [1, 0]], [0.5, 18, 150]).build(),
        lambda f, d, n: ChebyshevTT(f, d, n).build(),
        lambda f, d, n: ChebyshevTT(f, d, n).build(method="svd"),
        lambda f, d, n: ChebyshevTT.with_auto_order(f, d, n),
    ],
)
def test_a_nan_price_is_an_error_that_names_the_point(build):
    with pytest.raises(ValueError, match=r"non-finite value \(nan\) at \[") as error:
        build(nan_above_15, NAN_DOMAIN, [3, 3, 3])
    point = json.loads(str(error.value).split(" at ")[1])
    assert len(point) == 3
    assert 15 < point[1] <= 20
    assert all(lo <= x <= hi for x, (lo, hi) in zip(point, NAN_DOMAIN, strict=True))


@pytest.mark.parametrize(
    "kind", [ChebyshevApproximation, ChebyshevSpline, ChebyshevSlider, ChebyshevTT]
)
def test_derivative_orders_accept_a_generator(kind):
    opts = {
        ChebyshevSpline: {"knots": [[], []]},
        ChebyshevSlider: {"partition": [[0], [1]], "pivot_point": [0, 0]},
    }
    fit = kind(lambda p: p[0] ** 2 + p[1], [[-1, 1]] * 2, [4, 4], **opts.get(kind, {}))
    fit.build(verbose=False)
    orders = ([0, 0], [1, 0], [2, 0])
    actual = fit.eval_multi([0.5, 0.25], (order for order in orders))
    assert actual == pytest.approx([0.5, 1, 2])
