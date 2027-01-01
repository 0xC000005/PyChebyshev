"""Models that were reordered, combined or loaded must stay correct."""

import math
import pickle

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)
from pychebyshev.barycentric import compute_barycentric_weights

BOX = [[-1, 1], [0, 3]]


def smooth(x, _):
    return math.exp(0.5 * x[0]) + x[1] ** 2


def built(model):
    model.build(verbose=False)
    return model


def mixed(x, _):
    # Low exact ranks, so a random TT-Cross start cannot change the best order.
    return (1 + x[0] * x[2]) * (1 + x[1] ** 2)


def reordered():
    tt = built(ChebyshevTT(mixed, 3, [[-1, 1], [0, 3], [1, 2]], [7, 8, 9]))
    return tt.reorder([2, 0, 1])


def auto_ordered():
    # Only x0 and x2 interact, so storing them next to each other lowers the rank.
    return ChebyshevTT.with_auto_order(
        mixed, 3, [[-1, 1], [0, 3], [1, 2]], [7, 8, 9]
    )


def test_slide_added_by_extrude_is_a_complete_model():
    slider = built(ChebyshevSlider(smooth, 2, BOX, [5, 5], [[0], [1]], [0, 1]))
    slide = slider.extrude((2, (-1, 1), 4)).slides[-1]
    assert slide.get_descriptor() == ""
    assert slide.get_special_points() is None
    assert slide.get_derivative_id([1]) == 0


@pytest.mark.parametrize("make", [reordered, auto_ordered])
@pytest.mark.parametrize("action", ["build", "run_completion"])
def test_rebound_function_uses_the_callers_axis_order(make, action):
    tt = make()
    order = tt.dim_order
    tt.function = mixed
    getattr(tt, action)(verbose=False)
    point = [0.3, 2.0, 1.5]
    assert tt.dim_order == order
    assert tt.eval(point) == pytest.approx(mixed(point, None), abs=1e-5)


def test_auto_order_keeps_the_callers_function():
    tt = auto_ordered()
    assert tt.dim_order != [0, 1, 2]
    assert tt.function is mixed


@pytest.mark.parametrize("domain,n", [([0, 1e-6], 60), ([0, 1e30], 12), ([0, 1e6], 60)])
def test_loading_repairs_overflowed_weights(domain, n):
    lo, hi = domain
    model = built(
        ChebyshevApproximation(lambda x, _: math.exp((x[0] - lo) / (hi - lo)), 1, [domain], [n])
    )
    # 0.21.1 stored the unscaled products, which leave the double range here.
    state = model.__getstate__()
    with np.errstate(all="ignore"):
        state["weights"] = [compute_barycentric_weights(model.nodes[0])]
    state["diff_matrices"] = [np.full((n, n), np.nan)]
    loaded = ChebyshevApproximation.__new__(ChebyshevApproximation)
    loaded.__setstate__(state)
    x = lo + 0.3 * (hi - lo)
    assert loaded.vectorized_eval([x], [0]) == pytest.approx(math.exp(0.3), abs=1e-12)
    slope = loaded.vectorized_eval([x], [1]) * (hi - lo)
    assert slope == pytest.approx(math.exp(0.3), rel=1e-9)


@pytest.mark.parametrize("kind", ["dense", "spline", "slider"])
def test_saved_files_leave_out_what_loading_recomputes(kind):
    def f(x, _):
        return math.sin(x[0])

    if kind == "dense":
        model = ChebyshevApproximation(f, 1, [[-1, 1]], [200])
    elif kind == "spline":
        model = ChebyshevSpline(f, 1, [[-1, 1]], [200], [[0.0]])
    else:
        model = ChebyshevSlider(f, 2, [[-1, 1]] * 2, [200, 200], [[0], [1]], [0.0, 0.0])
    data = pickle.dumps(built(model))
    assert len(data) < 12_000  # One 200-node matrix alone is 320,000 bytes.
    point = [0.3] * model.num_dimensions
    loaded = pickle.loads(data)
    for order in ([0] * len(point), [1] + [0] * (len(point) - 1)):
        assert loaded.eval(point, order) == model.eval(point, order)


def test_saved_grid_without_values_keeps_its_matrices():
    grid = ChebyshevApproximation(None, 1, [[-1, 1]], [8], defer_build=True)
    loaded = pickle.loads(pickle.dumps(grid))
    assert np.array_equal(loaded.diff_matrices[0], grid.diff_matrices[0])


@pytest.mark.parametrize("value", [0.1, 123.456, 1e6])
@pytest.mark.parametrize("dim", [1, 2])
def test_constant_has_no_sobol_sensitivity(value, dim):
    model = built(ChebyshevApproximation(lambda *_: value, dim, BOX[:dim], [7, 6][:dim]))
    result = model.sobol_indices()
    zeros = dict.fromkeys(range(dim), 0.0)
    assert result == {"first_order": zeros, "total_order": zeros, "variance": 0.0}


@pytest.mark.parametrize("constant", [0.0, 1e4, 1e6, 1e7])
def test_tt_sensitivity_does_not_depend_on_a_large_constant(constant):
    model = ChebyshevTT(
        lambda x, _=None: constant + 1e-3 * x[0] + 2e-3 * x[1] * x[2],
        3, [[-1, 1]] * 3, [7, 7, 7],
    )
    model.build(verbose=False, seed=1)
    result = model.sobol_indices()
    first = [result["first_order"][d] for d in range(3)]
    total = [result["total_order"][d] for d in range(3)]
    assert first == pytest.approx([1 / 3, 0, 0], abs=1e-4)
    assert total == pytest.approx([1 / 3, 2 / 3, 2 / 3], abs=1e-4)
    assert result["variance"] == pytest.approx(1.5e-6, rel=1e-3)


def test_small_signal_on_an_offset_keeps_its_sensitivity():
    model = built(ChebyshevApproximation(lambda x, _: 1 + 1e-9 * x[0], 2, BOX, [5, 5]))
    assert model.sobol_indices()["first_order"][0] == pytest.approx(1, abs=1e-6)


def test_derived_models_answer_settings_and_rebuild():
    dense = built(ChebyshevApproximation(smooth, 2, BOX, error_threshold=1e-6))
    spline = built(ChebyshevSpline(smooth, 2, BOX, [8, 8], knots=[[0.0], []]))
    for model in (dense, spline):
        for derived in (model + model, model * 2, model.slice((0, 0.3)), model.integrate(dims=[0])):
            assert derived.get_error_threshold() is None
        combined = model + model
        combined.function = smooth
        combined.build(verbose=False)
        assert combined.eval([0.3, 2.0], [0, 0]) == pytest.approx(
            smooth([0.3, 2.0], None), abs=1e-5
        )


@pytest.mark.parametrize(
    "counts,options", [(None, {"error_threshold": 1e-6}), ([[5, 7], [9]], {})]
)
def test_splines_with_resolved_or_uneven_counts_combine(counts, options):
    spline = built(ChebyshevSpline(smooth, 2, BOX, counts, knots=[[0.0], []], **options))
    total = spline + spline
    assert total.eval([0.3, 2.0], [0, 0]) == pytest.approx(
        2 * smooth([0.3, 2.0], None), abs=1e-4
    )


def test_splines_with_different_piece_counts_do_not_combine():
    def make(counts):
        return built(ChebyshevSpline(smooth, 2, BOX, counts, knots=[[0.0], []]))

    with pytest.raises(ValueError, match="Node count mismatch"):
        make([[5, 7], [9]]) + make([[7, 5], [9]])


def test_auto_sized_spline_saves_in_the_portable_format(tmp_path):
    spline = built(ChebyshevSpline(smooth, 2, BOX, knots=[[0.0], []], error_threshold=1e-6))
    spline.save(tmp_path / "even", format="binary")
    loaded = ChebyshevSpline.load(tmp_path / "even")
    assert loaded.eval([0.3, 2.0], [0, 0]) == spline.eval([0.3, 2.0], [0, 0])

    uneven = built(
        ChebyshevSpline(
            lambda x, _: math.exp(8 * max(x[0], 0)), 1, [[-1, 1]], knots=[[0.0]],
            error_threshold=1e-6,
        )
    )
    with pytest.raises(NotImplementedError, match="pickle"):
        uneven.save(tmp_path / "uneven", format="binary")


@pytest.mark.parametrize("bounds", [[1, 0], [1, 1], [0, math.inf], [math.nan, 1]])
@pytest.mark.parametrize("kind", ["dense", "spline", "slider", "tt"])
def test_constructors_reject_invalid_bounds(kind, bounds):
    domain = [[0, 1], bounds]
    with pytest.raises(ValueError, match=r"domain\[1\]"):
        if kind == "dense":
            ChebyshevApproximation(smooth, 2, domain, [4, 4])
        elif kind == "spline":
            ChebyshevSpline(smooth, 2, domain, [4, 4])
        elif kind == "slider":
            ChebyshevSlider(smooth, 2, domain, [4, 4], [[0], [1]], [0.5, 0.5])
        else:
            ChebyshevTT(smooth, 2, domain, [4, 4])
