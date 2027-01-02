"""Copies of a model."""
from __future__ import annotations

import math

import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)


class TestClone:
    @pytest.mark.parametrize("fixture_name", [
        "cheb_sin_3d", "spline_abs_1d", "tt_sin_3d",
    ])
    def test_clone_returns_distinct_object(self, request, fixture_name):
        original = request.getfixturevalue(fixture_name)
        clone = original.clone()
        assert clone is not original

    def test_slider_clone(self):
        def f(x):
            return math.sin(x[0]) + math.sin(x[1])

        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [8, 8], partition=[[0], [1]],
            pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        clone = slider.clone()
        assert clone is not slider

    def test_clone_eval_matches_original(self, cheb_sin_3d):
        clone = cheb_sin_3d.clone()
        deriv = [0, 0, 0]
        for x in [[0.0, 0.0, 2.0], [0.5, -0.5, 1.5]]:
            assert clone.eval(x, deriv) == cheb_sin_3d.eval(x, deriv)

    def test_clone_descriptor_isolation(self, cheb_sin_3d):
        cheb_sin_3d.descriptor = "original"
        clone = cheb_sin_3d.clone()
        clone.descriptor = "modified"
        assert cheb_sin_3d.descriptor == "original"
        assert clone.descriptor == "modified"

    def test_clone_tensor_isolation(self, cheb_sin_3d):
        clone = cheb_sin_3d.clone()
        # Mutating the clone's tensor must not affect the original
        original_value = cheb_sin_3d.tensor_values[0, 0, 0]
        clone.tensor_values[0, 0, 0] = -999.0
        assert cheb_sin_3d.tensor_values[0, 0, 0] == original_value

    def test_clone_of_factory_built_object(self):
        """Object built via from_values has function=None; clone preserves that."""
        def f(x):
            return x[0] ** 2

        original = ChebyshevApproximation(f, [[-1, 1]], [5])
        original.build(verbose=False)
        from_vals = ChebyshevApproximation.from_values(
            original.tensor_values, [[-1, 1]],
        )
        clone = from_vals.clone()
        assert clone.function is None
        assert clone.eval([0.5], [0]) == from_vals.eval([0.5], [0])

    def test_clone_preserves_derivative_id_registry(self, cheb_sin_3d):
        cheb_sin_3d.get_derivative_id([1, 0, 0])  # register
        clone = cheb_sin_3d.clone()
        # Same derivative order returns the same id on the clone
        original_id = cheb_sin_3d.get_derivative_id([1, 0, 0])
        clone_id = clone.get_derivative_id([1, 0, 0])
        assert original_id == clone_id

    def test_clone_strips_function_via_getstate(self, cheb_sin_3d):
        """clone() goes through __getstate__/__setstate__, which sets function=None."""
        clone = cheb_sin_3d.clone()
        assert clone.function is None
        # Original retains its function
        assert cheb_sin_3d.function is not None


@pytest.mark.parametrize("change", [
    lambda m: m.extrude([]),
    lambda m: m.slice([]),
    lambda m: m.extrude((2, (0, 1), 3)),
])
def test_derived_models_do_not_share_values_with_their_parent(change):
    def f(x):
        return x[0] ** 2 + x[1]

    grid = [[0, 1]] * 2, [5, 3]
    for model in (
        ChebyshevApproximation(f, *grid),
        ChebyshevSpline(f, *grid, [[0.3], []]),
        ChebyshevSlider(f, *grid, [[0], [1]], [0, 0]),
        ChebyshevTT(f, *grid),
    ):
        model.build()
        derived = change(model)
        derived *= 2
        derived += derived
        assert model.eval([0.5, 0.5]) == pytest.approx(0.75, abs=1e-12)
        assert derived.eval([0.5] * derived.num_dimensions) == pytest.approx(3, abs=1e-12)
