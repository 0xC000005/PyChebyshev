"""Models built from values that are set later."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSpline,
)


class TestSetOriginalFunctionValues:
    def test_defer_build_creates_empty_object(self):
        cheb = ChebyshevApproximation(
            None, [[-1, 1], [-1, 1]], [4, 5], defer_build=True,
        )
        assert cheb.tensor_values is None
        assert cheb.built is False

    def test_set_values_then_evaluable(self):
        def f(x):
            return math.sin(x[0]) + math.cos(x[1])

        # Reference: standard build
        ref = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [6, 7])
        ref.build(verbose=False)
        ref_vals = ref.tensor_values

        # Test: defer_build + set_original_function_values
        deferred = ChebyshevApproximation(
            None, [[-1, 1], [-1, 1]], [6, 7], defer_build=True,
        )
        deferred.set_original_function_values(ref_vals)
        assert deferred.built is True
        assert deferred.eval([0.3, -0.2], [0, 0]) == pytest.approx(ref.eval([0.3, -0.2], [0, 0]))

    def test_bit_identical_to_from_values(self):
        def f(x):
            return x[0] * x[1]

        ref = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [4, 4])
        ref.build(verbose=False)

        via_factory = ChebyshevApproximation.from_values(
            ref.tensor_values, [[-1, 1], [-1, 1]],
        )
        via_in_place = ChebyshevApproximation(
            None, [[-1, 1], [-1, 1]], [4, 4], defer_build=True,
        )
        via_in_place.set_original_function_values(ref.tensor_values)

        np.testing.assert_array_equal(
            via_factory.tensor_values, via_in_place.tensor_values
        )

    def test_double_call_rejected(self):
        cheb = ChebyshevApproximation(
            None, [[-1, 1]], [4], defer_build=True,
        )
        vals = np.zeros(4)
        cheb.set_original_function_values(vals)
        with pytest.raises(RuntimeError, match="already"):
            cheb.set_original_function_values(vals)

    def test_call_on_built_object_rejected(self, cheb_sin_3d):
        with pytest.raises(RuntimeError, match="already"):
            cheb_sin_3d.set_original_function_values(cheb_sin_3d.tensor_values)

    def test_shape_mismatch_rejected(self):
        cheb = ChebyshevApproximation(
            None, [[-1, 1], [-1, 1]], [4, 5], defer_build=True,
        )
        with pytest.raises(ValueError, match="shape"):
            cheb.set_original_function_values(np.zeros((3, 5)))

    def test_nan_inf_rejected(self):
        cheb = ChebyshevApproximation(
            None, [[-1, 1]], [4], defer_build=True,
        )
        bad = np.array([0.0, float("nan"), 0.0, 0.0])
        with pytest.raises(ValueError, match="NaN|Inf|finite"):
            cheb.set_original_function_values(bad)

    def test_descriptor_preserved_through_defer_set(self):
        cheb = ChebyshevApproximation(
            None, [[-1, 1]], [4], defer_build=True,
        )
        cheb.descriptor = "deferred"
        cheb.set_original_function_values(np.zeros(4))
        assert cheb.descriptor == "deferred"

    def test_spline_defer_and_set(self):
        def f(x):
            return abs(x[0])

        ref = ChebyshevSpline(f, [[-1, 1]], knots=[[0.0]], n_nodes=[8])
        ref.build(verbose=False)

        deferred = ChebyshevSpline(
            None, [[-1, 1]], knots=[[0.0]], n_nodes=[8], defer_build=True,
        )
        per_piece = [piece.tensor_values for piece in ref._pieces]
        deferred.set_original_function_values(per_piece)
        assert deferred.eval([-0.5], [0]) == pytest.approx(ref.eval([-0.5], [0]))

    def test_function_attribute_is_none_after_defer_set(self):
        cheb = ChebyshevApproximation(
            None, [[-1, 1]], [4], defer_build=True,
        )
        cheb.set_original_function_values(np.zeros(4))
        assert cheb.function is None

    def test_special_points_dispatches_to_deferred_spline(self):
        """defer_build=True + special_points kink → __new__ dispatches to a deferred Spline."""
        obj = ChebyshevApproximation(
            None, [[-1, 1]], n_nodes=[[5, 5]],
            special_points=[[0.0]], defer_build=True,
        )
        assert isinstance(obj, ChebyshevSpline)
        assert obj.built is False
        # Fill per-piece values
        per_piece = [
            np.zeros(5),  # left piece
            np.ones(5),   # right piece
        ]
        obj.set_original_function_values(per_piece)
        assert obj.built is True
        # Eval works: left half returns 0, right half returns 1
        assert obj.eval([-0.5], [0]) == pytest.approx(0.0)
        assert obj.eval([0.5], [0]) == pytest.approx(1.0)

    def test_spline_set_values_atomic_on_validation_failure(self):
        """Spline set_original_function_values must not partially mutate on per-piece failure."""
        deferred = ChebyshevSpline(
            None, [[-1, 1]], knots=[[0.0]], n_nodes=[8],
            defer_build=True,
        )
        # Bad: piece 1 has wrong shape
        with pytest.raises(ValueError, match="shape"):
            deferred.set_original_function_values([np.zeros(8), np.zeros(3)])
        # Spline must still be in deferred state — retry with correct shapes succeeds
        assert deferred.built is False
        deferred.set_original_function_values([np.zeros(8), np.ones(8)])
        assert deferred.built is True


class TestDeferBuildRejections:
    def test_defer_build_with_function_rejected(self):
        """defer_build=True must reject a non-None function (would be ignored)."""
        def f(x):
            return x[0]

        with pytest.raises(ValueError, match="function=None|requires function"):
            ChebyshevApproximation(
                f, [[-1, 1]], [4], defer_build=True,
            )

    def test_defer_build_with_auto_n_rejected(self):
        """defer_build=True must reject auto-N (error_threshold) construction."""
        with pytest.raises(ValueError, match="positive int n_nodes|auto-N"):
            ChebyshevApproximation(
                None, [[-1, 1]], n_nodes=None, error_threshold=1e-6,
                defer_build=True,
            )

    def test_defer_build_with_invalid_n_nodes_none_entry_rejected(self):
        """defer_build=True must reject n_nodes with None entries (even with error_threshold)."""
        # Must supply error_threshold to bypass the earlier "None entry without error_threshold"
        # guard and reach the defer_build validation at line 422.
        with pytest.raises(ValueError, match="positive int n_nodes"):
            ChebyshevApproximation(
                None, [[-1, 1], [-1, 1]], n_nodes=[5, None],
                error_threshold=1e-6, defer_build=True,
            )

    def test_defer_build_with_invalid_n_nodes_zero_entry_rejected(self):
        """defer_build=True must reject n_nodes with non-positive entries."""
        with pytest.raises(ValueError, match="positive int n_nodes"):
            ChebyshevApproximation(
                None, [[-1, 1], [-1, 1]], n_nodes=[5, 0], defer_build=True,
            )


class TestSplineSetValuesPaths:
    def test_spline_set_values_length_mismatch_rejected(self):
        """Passing wrong number of piece arrays must raise ValueError."""
        deferred = ChebyshevSpline(
            None, [[-1, 1]], knots=[[0.0]], n_nodes=[8],
            defer_build=True,
        )
        # Spline has 2 pieces; pass 1 array
        with pytest.raises(ValueError, match="expected 2|piece tensors"):
            deferred.set_original_function_values([np.zeros(8)])

    def test_spline_set_values_already_built_rejected(self):
        """Calling set_original_function_values on a built spline must reject."""
        def f(x):
            return abs(x[0])

        spl = ChebyshevSpline(f, [[-1, 1]], knots=[[0.0]], n_nodes=[8])
        spl.build(verbose=False)
        with pytest.raises(RuntimeError, match="already constructed|defer_build"):
            spl.set_original_function_values([np.zeros(8), np.zeros(8)])

    def test_spline_set_values_nan_rejected(self):
        """NaN in any piece tensor must raise ValueError."""
        # 1D spline with 1 knot (2 pieces), n_nodes=[4] → each piece has shape (4,)
        deferred = ChebyshevSpline(
            None, [[-1, 1]], knots=[[0.0]], n_nodes=[4],
            defer_build=True,
        )
        bad = np.array([0.0, float("nan"), 0.0, 0.0])
        with pytest.raises(ValueError, match="NaN|Inf|finite"):
            deferred.set_original_function_values([bad, np.zeros(4)])
