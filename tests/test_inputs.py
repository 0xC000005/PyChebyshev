"""Constructors own their inputs, and invalid arguments raise ValueError."""

import math
from collections.abc import Sequence
from dataclasses import FrozenInstanceError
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


def bilinear(x):
    return x[0] + 2 * x[1]


def make(kind, domain, n_nodes, function=bilinear, **options):
    """Build a 2-D model. Every option is an extra constructor argument."""
    if kind == "dense":
        model = ChebyshevApproximation(function, domain, n_nodes, **options)
    elif kind == "spline":
        options.setdefault("knots", [[0.5], []])
        model = ChebyshevSpline(function, domain, n_nodes, **options)
    elif kind == "slider":
        options.setdefault("partition", [[0], [1]])
        options.setdefault("pivot_point", [0.5, 0.5])
        model = ChebyshevSlider(function, domain, n_nodes, **options)
    else:
        model = ChebyshevTT(function, domain, n_nodes, **options)
    model.build(verbose=False)
    return model


@pytest.mark.parametrize("kind", KINDS)
def test_changing_the_inputs_leaves_the_model_alone(kind):
    domain, n_nodes = [[0.0, 1.0], [0.0, 1.0]], [4, 5]
    model = make(kind, domain, n_nodes)
    domain[0][1] = 9.0
    n_nodes[0] = 9
    assert model.domain == [[0.0, 1.0], [0.0, 1.0]]
    assert model.n_nodes == [4, 5]
    assert model.eval([0.25, 0.5]) == pytest.approx(1.25, abs=1e-14)
    assert model.integrate() == pytest.approx(1.5, abs=1e-14)


def test_changing_the_knots_or_partition_leaves_the_model_alone():
    knots, partition = [[0.5], []], [[0], [1]]
    spline = make("spline", [[0, 1], [0, 1]], [3, 3], lambda x: abs(x[0] - 0.5), knots=knots)
    slider = make("slider", [[0, 1], [0, 1]], [3, 3], partition=partition)
    knots[0][0] = 0.2
    partition.reverse()
    assert spline.eval([0.4, 0.0], [0, 0]) == pytest.approx(0.1, abs=1e-15)
    assert slider.eval([0.5, 0.2], [1, 0]) == pytest.approx(1.0, abs=1e-14)


def test_changing_the_supplied_values_or_special_points_leaves_the_model_alone():
    values = [np.ones(3), np.ones(3)]
    spline = ChebyshevSpline(None, [[0, 1]], [3], [[0.5]], defer_build=True)
    spline.set_original_function_values(values)
    values[0][:] = 9.0
    assert spline.eval([0.2], [0]) == pytest.approx(1.0, abs=1e-15)

    domain = [[0.0, 1.0]]
    tt = ChebyshevTT.from_values(np.ones(3), domain)
    domain[0][1] = 2.0
    assert tt.integrate() == pytest.approx(1.0, abs=1e-15)

    points = [[]]
    dense = ChebyshevApproximation(None, [[0, 1]], [3], special_points=points, defer_build=True)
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
    assert total.eval([0.25, 1.0]) == pytest.approx(6.75, abs=1e-13)


def test_typed_special_points_still_select_a_spline():
    model = ChebyshevApproximation(
        lambda x: abs(x[0]), Domain([(-1, 1)]), [[3, 3]], special_points=SpecialPoints([[0.0]])
    )
    model.build(verbose=False)
    assert model.eval([-0.25], [0]) == pytest.approx(0.25, abs=1e-15)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "domain, n_nodes",
    [([[0, 1]] * 3, [3, 3]), ([[0, 1]], [3, 3]), ([[0, 1]] * 2, [3, 3, 3]), ([[0, 1]] * 2, [3])],
)
def test_constructors_reject_mismatched_lengths(kind, domain, n_nodes):
    with pytest.raises(ValueError, match=f"num_dimensions={len(domain)}"):
        make(kind, domain, n_nodes)


def test_constructors_reject_mismatched_knots_pivot_and_special_points():
    domain = [[0, 1], [0, 1]]
    with pytest.raises(ValueError, match="knots has 1 entries"):
        make("spline", domain, [3, 3], knots=[[0.5]])
    with pytest.raises(ValueError, match="pivot_point has 3 entries"):
        make("slider", domain, [3, 3], pivot_point=[0, 0, 0])
    with pytest.raises(ValueError, match="special_points must have 1 entries"):
        ChebyshevApproximation(bilinear, [[0, 1]], [[3, 3], [3]], special_points=[[0.5], []])


@pytest.mark.parametrize("bounds", [[0, np.inf], [np.nan, 1], [1, 0], [1, 1]])
def test_factories_reject_invalid_domains(bounds):
    for call in (
        lambda: ChebyshevApproximation.from_values(np.ones(3), [bounds]),
        lambda: ChebyshevSpline.from_values([np.ones(3)], [bounds], [[]]),
        lambda: ChebyshevTT.from_values(np.ones(3), [bounds]),
        lambda: ChebyshevApproximation.nodes([bounds], [3]),
        lambda: ChebyshevSpline.nodes([bounds], [3], [[]]),
        lambda: ChebyshevTT.nodes([bounds], [3]),
    ):
        with pytest.raises(ValueError, match="finite bounds with lo < hi"):
            call()


def test_values_can_be_set_without_deferring_the_build():
    model = ChebyshevApproximation(bilinear, [[-1, 1], [0, 2]], [3, 4])
    points = model.get_evaluation_points()
    model.set_original_function_values((points[:, 0] * points[:, 1]).reshape(3, 4))
    assert model.eval([0.5, 1.5], [0, 0]) == pytest.approx(0.75, abs=1e-14)
    assert model.eval([0.5, 1.5], [1, 0]) == pytest.approx(1.5, abs=1e-14)


def evaluators(model):
    """Every evaluation method as ``call(point, order) -> float``."""
    return [
        lambda p, o: model.eval(p, o),
        lambda p, o: model.eval_multi(p, [o])[0],
        lambda p, o: model.eval_batch([p], o)[0],
    ]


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
        model.eval_batch([[0, 1], [0, 3], [5, 0]], [0, 0])
    assert model.eval_batch(np.empty((0, 2)), [0, 0]).shape == (0,)


def test_reordered_tensor_train_checks_the_callers_axes():
    tt = make("tt", [[0, 1], [5, 9]], [3, 4]).reorder([1, 0])
    for call in (tt.eval, lambda p: tt.eval_multi(p, [[0, 0]])[0], lambda p: tt.eval_batch([p])[0]):
        assert call([0.5, 8]) == pytest.approx(16.5, abs=1e-13)
        with pytest.raises(ValueError, match=r"0.*=8.0 is outside domain \[0"):
            call([8, 0.5])


@pytest.mark.parametrize("kind", KINDS)
def test_evaluation_supports_every_order_up_to_the_maximum(kind):
    def quartic(x):
        return x[0] ** 4 + x[1]

    model = make(kind, [[0, 2], [0, 1]], [5, 3], quartic, max_derivative_order=4)
    for call in evaluators(model):
        assert call([1.5, 0.5], [3, 0]) == pytest.approx(36.0, abs=1e-9)
        assert call([1.5, 0.5], [4, 0]) == pytest.approx(24.0, abs=1e-9)


def test_raising_the_maximum_order_of_a_loaded_spline_takes_effect(tmp_path):
    def cubic(x):
        return x[0] ** 3 + x[1]

    make("spline", [[0, 1], [0, 1]], [4, 3], cubic).save(tmp_path / "s.pcb", format="binary")
    spline = ChebyshevSpline.load(tmp_path / "s.pcb")
    spline.max_derivative_order = 3
    assert spline.eval([0.2, 0.5], [3, 0]) == pytest.approx(6.0, abs=1e-10)


def test_roots_and_extrema_at_the_edge_stay_in_the_domain():
    lo, hi = -0.3, 0.1
    assert 0.5 * (lo + hi) + 0.5 * (hi - lo) > hi  # The mapping alone rounds past the edge.
    model = ChebyshevApproximation(lambda x: x[0] - hi, [[lo, hi]], [2])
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
        cls.nodes(domain, n_nodes, *extra)
        values = [np.ones(3)] if cls is ChebyshevSpline else np.ones(3)
        model = cls.from_values(values, domain, *extra)
        assert model.domain == [[0, 1]]
        assert model.integrate() == pytest.approx(1.0, abs=1e-15)


def test_slider_eval_multi_requires_a_build():
    slider = ChebyshevSlider(bilinear, [[0, 1], [0, 1]], [3, 3], [[0], [1]], [0, 0])
    with pytest.raises(RuntimeError, match="build"):
        slider.eval_multi([0, 0], [[0, 0]])


def test_slider_survives_a_function_that_changes_its_point():
    def f(x):
        x[0] *= 2
        return x[0] + x[1]

    slider = make("slider", [[-1, 1]] * 2, [6, 6], f, pivot_point=[0.3, 0.2])
    assert slider.pivot_point == [0.3, 0.2]
    assert slider.eval([0.5, 0.5], [0, 0]) == pytest.approx(1.5, abs=1e-14)


def test_automatic_sizing_survives_a_function_that_changes_its_point():
    def f(x):
        value = np.sin(3 * x[0]) * x[1]
        x[0] *= 0.5
        return value

    model = ChebyshevApproximation(f, [[0, 1]] * 2, error_threshold=1e-8)
    model.build(verbose=False)
    assert model.n_nodes == [12, 3]


def test_numpy_node_counts_print_as_plain_integers():
    domain, counts = [[0, 1], [2, 3]], np.array([4, 5])
    models = [
        ChebyshevApproximation(bilinear, domain, counts),
        ChebyshevSpline(bilinear, domain, list(counts), [[], []]),
        ChebyshevSlider(bilinear, domain, counts, [[0], [1]], [0, 2]),
        ChebyshevTT(bilinear, domain, counts),
    ]
    for model in models:
        assert repr(model.n_nodes) == "[4, 5]"
    nested = ChebyshevSpline(bilinear, domain, [counts, [6]], [[0.5], []])
    assert repr(nested.n_nodes) == "[[4, 5], [6]]"


@pytest.mark.parametrize("model", [
    ChebyshevApproximation(bilinear, [[0, 1], [0, 1]], [3, 3]),
    ChebyshevSpline(bilinear, [[0, 1], [0, 1]], [3, 3], [[0.5], []]),
    ChebyshevSlider(bilinear, [[0, 1], [0, 1]], [3, 3], [[0], [1]], [0, 0]),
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
        typed_arguments = [("domain", Domain), ("n_nodes", Ns)]
        for argument, typed in typed_arguments[:1 if method.__name__ == "from_values" else 2]:
            assert typed in hints[argument].__args__
            assert any(getattr(h, "__origin__", None) is Sequence for h in hints[argument].__args__)
    assert Sequence[float] in get_type_hints(cls.eval)["point"].__args__
    assert get_type_hints(cls.eval_multi)["derivative_orders"] == Sequence[Sequence[int]]


def test_auto_knots_accepts_a_typed_domain():
    spline = ChebyshevSpline.auto_knots(lambda x: abs(x[0]), Domain([(-1, 2)]))
    assert spline.knots[0] == pytest.approx([0.0], abs=1e-9)


def smooth(x):
    return math.exp(0.5 * x[0]) + x[1] ** 2


@pytest.mark.parametrize("bounds", [[1, 0], [1, 1], [0, math.inf], [math.nan, 1]])
@pytest.mark.parametrize("kind", ["dense", "spline", "slider", "tt"])
def test_constructors_reject_invalid_bounds(kind, bounds):
    domain = [[0, 1], bounds]
    with pytest.raises(ValueError, match=r"domain\[1\]"):
        if kind == "dense":
            ChebyshevApproximation(smooth, domain, [4, 4])
        elif kind == "spline":
            ChebyshevSpline(smooth, domain, [4, 4])
        elif kind == "slider":
            ChebyshevSlider(smooth, domain, [4, 4], [[0], [1]], [0.5, 0.5])
        else:
            ChebyshevTT(smooth, domain, [4, 4])


class TestTypedHelpers:
    def test_domain_dataclass_is_frozen(self):
        from pychebyshev import Domain
        d = Domain([(0.0, 1.0), (-1.0, 1.0)])
        with pytest.raises(FrozenInstanceError):
            d.bounds = []

    def test_ns_dataclass_is_frozen(self):
        from pychebyshev import Ns
        n = Ns([10, 12])
        with pytest.raises(FrozenInstanceError):
            n.counts = []

    def test_approximation_accepts_typed_domain(self):
        from pychebyshev import Domain

        def f(x):
            return x[0] ** 2

        cheb = ChebyshevApproximation(f, Domain([(-1.0, 1.0)]), [4])
        cheb.build(verbose=False)
        assert cheb.eval([0.5], [0]) == pytest.approx(0.25, abs=1e-3)

    def test_approximation_accepts_typed_ns(self):
        from pychebyshev import Ns

        def f(x):
            return x[0] + x[1]

        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], Ns([4, 5]))
        cheb.build(verbose=False)
        assert cheb.n_nodes == [4, 5]

    def test_approximation_mixed_typed_and_raw(self):
        from pychebyshev import Domain, Ns

        def f(x):
            return math.sin(x[0])

        cheb = ChebyshevApproximation(f, Domain([(-1.0, 1.0)]), Ns([6]))
        cheb.build(verbose=False)
        assert cheb.eval([0.0], [0]) == pytest.approx(0.0, abs=1e-6)

    def test_approximation_accepts_typed_special_points(self):
        from pychebyshev import SpecialPoints

        def f(x):
            return abs(x[0])

        # SpecialPoints with a kink → __new__ dispatches to Spline
        obj = ChebyshevApproximation(
            f, [[-1, 1]], n_nodes=[[8, 8]],
            special_points=SpecialPoints([[0.0]]),
        )
        assert isinstance(obj, ChebyshevSpline)

    def test_typed_and_raw_produce_identical_interpolants(self):
        from pychebyshev import Domain, Ns

        def f(x):
            return x[0] * x[1]

        a = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [5, 5])
        a.build(verbose=False)
        b = ChebyshevApproximation(
            f, Domain([(-1.0, 1.0), (-1.0, 1.0)]), Ns([5, 5]),
        )
        b.build(verbose=False)
        np.testing.assert_array_equal(a.tensor_values, b.tensor_values)

    def test_slider_accepts_typed_domain(self):
        from pychebyshev import Domain

        def f(x):
            return math.sin(x[0]) + math.sin(x[1])

        slider = ChebyshevSlider(
            f, Domain([(-1.0, 1.0), (-1.0, 1.0)]), [8, 8],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        assert slider.num_dimensions == 2

    # ------------------------------------------------------------------
    # Gap 5: spline.py:122, 124 — Domain/Ns on Spline
    # ------------------------------------------------------------------

    def test_spline_accepts_typed_domain_and_ns(self):
        from pychebyshev import Domain, Ns

        def f(x):
            return abs(x[0])

        # n_nodes=[8] means 8 nodes per piece (1D spline, 1 knot → 2 pieces)
        spl = ChebyshevSpline(
            f, Domain([(-1.0, 1.0)]), knots=[[0.0]], n_nodes=Ns([8]),
        )
        spl.build(verbose=False)
        assert spl.eval([0.5], [0]) == pytest.approx(0.5, abs=1e-3)

    # ------------------------------------------------------------------
    # Gap 6: tensor_train.py:1047, 1049 — Domain/Ns on TT
    # ------------------------------------------------------------------

    def test_tt_accepts_typed_domain_and_ns(self):
        from pychebyshev import Domain, Ns

        def f(x):
            return math.sin(x[0]) * math.cos(x[1])

        tt = ChebyshevTT(
            f, Domain([(-1.0, 1.0), (-1.0, 1.0)]), Ns([8, 8]),
        )
        tt.build(verbose=False)
        assert tt.num_dimensions == 2
        assert tt.n_nodes == [8, 8]

    # ------------------------------------------------------------------
    # Gap 7: slider.py:95 — Ns on Slider
    # ------------------------------------------------------------------

    def test_slider_accepts_typed_ns(self):
        from pychebyshev import Ns

        def f(x):
            return math.sin(x[0]) + math.sin(x[1])

        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], Ns([8, 8]),
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        assert slider.n_nodes == [8, 8]

    # ------------------------------------------------------------------
    # Gap 4: barycentric.py:360 — SpecialPoints typed helper; all-empty
    # knots stay in __init__ (line 360) since __new__ only dispatches
    # when at least one dimension has a kink.
    # ------------------------------------------------------------------

    def test_special_points_typed_all_empty_keeps_approximation(self):
        """SpecialPoints with all-empty knots: __new__ does NOT dispatch,
        so __init__ runs and unwraps the typed helper at line 360."""
        from pychebyshev import SpecialPoints

        def f(x):
            return math.sin(x[0]) + math.sin(x[1])

        cheb = ChebyshevApproximation(
            f, [[-1, 1], [-1, 1]], [8, 8],
            special_points=SpecialPoints([[], []]),
        )
        cheb.build(verbose=False)
        assert isinstance(cheb, ChebyshevApproximation)
        assert cheb.get_special_points() == [[], []]


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
@pytest.mark.parametrize("kind", KINDS)
def test_numpy_bounds_give_the_same_model_as_floats(kind, dtype):
    # Halfway between two int16 bounds overflows. Near 100 a float32 step is 8e-6.
    ends = np.array([100, 100.001] if dtype is np.float32 else [20000, 20010], dtype=dtype)
    knot = np.array([100.0005] if dtype is np.float32 else [20004], dtype=dtype)
    lo, hi = map(float, ends)

    def build(convert):
        bounds, options = [convert(ends), [0, 1]], {}
        if kind == "spline":
            options["knots"] = [convert(knot), []]
        if kind == "slider":
            options["pivot_point"] = [convert(ends)[0], 0.5]
        points = []

        def ramp(p):
            points.append(list(p))
            return (p[0] - lo) / (hi - lo) + p[1]

        return make(kind, bounds, [5, 3], ramp, **options), points

    model, points = build(lambda a: a)
    plain, plain_points = build(lambda a: [float(x) for x in a])
    assert points == plain_points
    assert all(type(x) is float for bounds in model.domain for x in bounds)
    assert model.eval([lo, 0]) == pytest.approx(0, abs=1e-10)
    assert model.extrude((0, tuple(ends), 3)).domain[0] == [lo, hi]
    x = np.float32(lo + 0.3 * (hi - lo))
    assert model.slice(0, x).eval([0.5]) == pytest.approx(plain.eval([float(x), 0.5]), abs=1e-10)


def test_numpy_bounds_survive_a_portable_file(tmp_path):
    bounds = np.array([[100, 100.001]], dtype=np.float32)
    lo, hi = map(float, bounds[0])
    for knots in (None, np.array([[100.0005]], dtype=np.float32)):
        model = ChebyshevSpline(lambda p: (p[0] - lo) / (hi - lo), bounds, [5], knots).build()
        model.save(tmp_path / "m.pcb", format="binary")
        again = ChebyshevSpline.load(tmp_path / "m.pcb")
        for x in np.linspace(lo, hi, 7):
            assert again.eval([x]) == model.eval([x])


def test_points_beside_a_float32_knot_agree_in_eval_and_eval_batch():
    knot = np.float32(0.1)  # 1.5e-9 above 0.1
    spline = ChebyshevSpline(lambda p: abs(p[0] - float(knot)), [[0, 1]], [3], [[knot]]).build()
    below = [0.1, 0.1 + 1e-9]
    assert spline.eval([below[1]], [1]) == pytest.approx(-1, abs=1e-9)
    assert spline.eval_batch([[x] for x in below], [1]) == pytest.approx([-1, -1], abs=1e-9)
