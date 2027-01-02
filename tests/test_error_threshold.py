"""Tests for error-threshold-driven construction (v0.11)."""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSpline,
)


def _sin2d(x):
    return math.sin(x[0]) + math.sin(x[1])


def _sin3d(x):
    return math.sin(x[0]) + math.sin(x[1]) + math.sin(x[2])


class TestConstructorValidation:
    """Signature-level validation — no build required."""

    def test_explicit_n_unchanged(self):
        """Existing API still works: all-int n_nodes, no error_threshold."""
        cheb = ChebyshevApproximation(_sin2d, [[-1, 1], [-1, 1]], [11, 11])
        assert cheb.n_nodes == [11, 11]
        assert cheb.error_threshold is None

    def test_error_threshold_only(self):
        """Auto-N mode: error_threshold without n_nodes."""
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]], error_threshold=1e-6,
        )
        assert cheb.error_threshold == 1e-6
        # n_nodes populated with sentinel Nones
        assert cheb.n_nodes == [None, None]

    def test_semi_variable(self):
        """Mixed: some None, some int, plus error_threshold."""
        cheb = ChebyshevApproximation(
            _sin3d, [[-1, 1]] * 3,
            n_nodes=[None, 15, 15],
            error_threshold=1e-6,
        )
        assert cheb.n_nodes == [None, 15, 15]
        assert cheb.error_threshold == 1e-6

    def test_none_without_threshold_raises(self):
        """None in n_nodes without error_threshold → ValueError."""
        with pytest.raises(ValueError, match="error_threshold"):
            ChebyshevApproximation(
                _sin2d, [[-1, 1], [-1, 1]], n_nodes=[None, 11],
            )

    def test_neither_n_nor_threshold_raises(self):
        """Omitting both n_nodes and error_threshold → ValueError."""
        with pytest.raises(ValueError, match="n_nodes.*error_threshold"):
            ChebyshevApproximation(_sin2d, [[-1, 1], [-1, 1]])

    def test_all_none_all_dim_auto(self):
        """All-None n_nodes is equivalent to omitting n_nodes."""
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]],
            n_nodes=[None, None], error_threshold=1e-6,
        )
        assert cheb.n_nodes == [None, None]

    def test_max_n_default(self):
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]], error_threshold=1e-6,
        )
        assert cheb.max_n == 64

    def test_max_n_custom(self):
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]],
            error_threshold=1e-6, max_n=128,
        )
        assert cheb.max_n == 128

    def test_max_n_below_minimum_raises(self):
        """max_n < 3 fails fast with a clear message (doubling loop starts at N=3)."""
        for bad in (2, 1, 0, -1):
            with pytest.raises(ValueError, match="max_n must be at least 3"):
                ChebyshevApproximation(
                    _sin2d, [[-1, 1], [-1, 1]],
                    error_threshold=1e-6, max_n=bad,
                )

    def test_max_n_equal_to_minimum_accepted(self):
        """max_n=3 is the lower bound (degenerate: no doubling, just a single iteration)."""
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]],
            error_threshold=1e-6, max_n=3,
        )
        assert cheb.max_n == 3

    def test_str_on_unbuilt_auto_n(self):
        """__str__ must not crash on an unbuilt auto-N object."""
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]], error_threshold=1e-6,
        )
        # Pre-build: np.prod([None, None]) would raise TypeError without guard
        s = str(cheb)
        assert isinstance(s, str)
        assert "ChebyshevApproximation" in s

    def test_str_on_built_auto_n(self):
        """__str__ on a built auto-N object shows the resolved n_nodes."""
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]], error_threshold=1e-6,
        )
        cheb.build(verbose=False)
        s = str(cheb)
        assert isinstance(s, str)
        # Now n_nodes is all ints, normal path
        assert all(isinstance(n, int) for n in cheb.n_nodes)
        assert str(cheb.n_nodes[0]) in s


class TestDoublingLoop:
    """Tests that auto-N build actually achieves the target ε."""

    def test_1d_converges(self):
        """Simple 1-D function should converge well under max_n."""
        cheb = ChebyshevApproximation(
            lambda x: math.sin(x[0]),
            [[-1, 1]], error_threshold=1e-8,
        )
        cheb.build(verbose=False)
        assert cheb.n_nodes[0] is not None
        assert cheb.n_nodes[0] <= 64
        assert cheb.error_estimate() <= 1e-8

    def test_2d_auto_converges(self):
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]], error_threshold=1e-6,
        )
        cheb.build(verbose=False)
        assert all(n is not None for n in cheb.n_nodes)
        assert cheb.error_estimate() <= 1e-6

    def test_3d_auto_converges(self):
        cheb = ChebyshevApproximation(
            _sin3d, [[-1, 1]] * 3, error_threshold=1e-6,
        )
        cheb.build(verbose=False)
        assert cheb.error_estimate() <= 1e-6

    def test_semi_variable_respects_fixed_dims(self):
        """Fixed dims must not be grown by the doubling loop."""
        cheb = ChebyshevApproximation(
            _sin3d, [[-1, 1]] * 3,
            n_nodes=[None, 15, 15], error_threshold=1e-6,
        )
        cheb.build(verbose=False)
        assert cheb.n_nodes[1] == 15
        assert cheb.n_nodes[2] == 15
        assert cheb.n_nodes[0] is not None

    def test_already_accurate_stops_immediately(self):
        """A low-frequency function should stop at the minimum N (3)."""
        cheb = ChebyshevApproximation(
            lambda x: x[0] + x[1],  # linear — exact at N=3
            [[-1, 1], [-1, 1]],
            error_threshold=1e-6,
        )
        cheb.build(verbose=False)
        assert cheb.n_nodes[0] == 3
        assert cheb.n_nodes[1] == 3

    def test_tight_threshold_eventual(self):
        """Tight ε on a smooth function hits a reasonable N."""
        cheb = ChebyshevApproximation(
            lambda x: math.exp(-x[0]**2),
            [[-2, 2]], error_threshold=1e-12,
        )
        cheb.build(verbose=False)
        assert cheb.error_estimate() <= 1e-12

    def test_rebuild_with_tighter_threshold_rebuilds_auto_dims(self):
        """Second build() with a tighter threshold must re-run the doubling loop."""
        cheb = ChebyshevApproximation(
            lambda x: math.sin(x[0]),
            [[-1, 1]], error_threshold=1e-4,
        )
        cheb.build(verbose=False)
        n_first = cheb.n_nodes[0]
        err_first = cheb.error_estimate()
        assert err_first <= 1e-4

        # Tighten and rebuild
        cheb.error_threshold = 1e-10
        cheb.build(verbose=False)
        assert cheb.error_estimate() <= 1e-10
        # Tighter threshold should force at least as many nodes as before
        assert cheb.n_nodes[0] >= n_first


class TestMaxNCap:
    """Tests for max_n cap behavior in the auto-N doubling loop."""

    def test_cap_warns_and_returns_usable_object(self):
        """Deliberately unreachable ε with small max_n → warn, still usable."""
        # Oscillatory function + tight ε + tiny cap → cap kicks in.
        # Use sin(20x) + cos(17x) rather than sin(50x): the latter
        # aliases to antisymmetric values at n=3, causing the
        # last-coefficient error estimate to be 0 and the doubling
        # loop to exit before the cap is reached.
        def wiggly(x):
            return math.sin(20 * x[0]) + math.cos(17 * x[0])

        cheb = ChebyshevApproximation(
            wiggly, [[-1, 1]],
            error_threshold=1e-12, max_n=16,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cheb.build(verbose=False)
        assert any(
            issubclass(w.category, RuntimeWarning)
            and "max_n" in str(w.message)
            for w in caught
        ), f"Expected RuntimeWarning mentioning 'max_n', got: {[str(w.message) for w in caught]}"

        # Object still usable — eval returns finite value
        value = cheb.eval([0.1], [0])
        assert np.isfinite(value)

        # Final N respects cap
        assert cheb.n_nodes[0] <= 16

    def test_no_warning_when_threshold_met(self):
        """Successful auto-N build should not emit any RuntimeWarning."""
        cheb = ChebyshevApproximation(
            lambda x: math.sin(x[0]) + math.sin(x[1]),
            [[-1, 1], [-1, 1]], error_threshold=1e-6,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cheb.build(verbose=False)
        runtime_warnings = [
            w for w in caught
            if issubclass(w.category, RuntimeWarning)
        ]
        assert not runtime_warnings, (
            f"Expected no RuntimeWarnings, got: "
            f"{[str(w.message) for w in runtime_warnings]}"
        )


class TestGetErrorThreshold:
    """Tests for error_threshold."""

    def test_returns_threshold_when_set(self):
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]], error_threshold=1e-6,
        )
        cheb.build(verbose=False)
        assert cheb.error_threshold == 1e-6

    def test_returns_none_when_not_set(self):
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]], n_nodes=[11, 11],
        )
        cheb.build(verbose=False)
        assert cheb.error_threshold is None


class TestGetOptimalN1:
    """Tests for the get_optimal_n1() 1-D capacity estimator classmethod."""

    def test_returns_int_above_minimum(self):
        n = ChebyshevApproximation.get_optimal_n1(
            lambda x: math.sin(x[0]),
            domain_1d=[-1, 1],
            error_threshold=1e-8,
        )
        assert isinstance(n, int)
        assert 3 <= n <= 64

    def test_smooth_low_freq_small_n(self):
        """Linear function is exact at N=3."""
        n = ChebyshevApproximation.get_optimal_n1(
            lambda x: x[0],
            domain_1d=[-1, 1],
            error_threshold=1e-10,
        )
        assert n == 3

    def test_high_freq_larger_n(self):
        """Higher frequency needs more nodes."""
        # sin(kx) alone is odd about 0 — on the symmetric Chebyshev grid
        # its highest-frequency DCT coefficient aliases to 0, so the
        # error estimate stops the doubling loop at n=3 regardless of k
        # (same aliasing issue called out for test_respects_max_n).
        # sin(kx) + cos(kx) breaks the antisymmetry and exercises the
        # "higher frequency needs more nodes" invariant cleanly.
        n_low = ChebyshevApproximation.get_optimal_n1(
            lambda x: math.sin(x[0]) + math.cos(x[0]),
            domain_1d=[-1, 1],
            error_threshold=1e-8,
        )
        n_high = ChebyshevApproximation.get_optimal_n1(
            lambda x: math.sin(10 * x[0]) + math.cos(10 * x[0]),
            domain_1d=[-1, 1],
            error_threshold=1e-8,
        )
        assert n_high > n_low

    def test_respects_max_n(self):
        """Unreachable ε → returns max_n with a warning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            n = ChebyshevApproximation.get_optimal_n1(
                lambda x: math.sin(50 * x[0]) + math.cos(43 * x[0]),
                domain_1d=[-1, 1],
                error_threshold=1e-14,
                max_n=8,
            )
        assert n == 8
        assert any(
            issubclass(w.category, RuntimeWarning) and "max_n" in str(w.message)
            for w in caught
        )


class TestSplineErrorThreshold:
    """error_threshold applied per-piece in ChebyshevSpline."""

    def test_1d_with_knot(self):
        from pychebyshev import ChebyshevSpline

        def abs_fn(x):
            return abs(x[0])

        spl = ChebyshevSpline(
            abs_fn, [[-1, 1]],
            n_nodes=[None],
            knots=[[0.0]],
            error_threshold=1e-6,
        )
        spl.build(verbose=False)
        # Each piece should have fully-resolved Ns and hit the threshold
        for piece in spl._pieces:
            assert all(n is not None for n in piece.n_nodes)
            assert piece.error_estimate() <= 1e-6

    def test_2d_no_knots_matches_flat(self):
        """Spline with empty knots lists should behave like a single ChebyshevApproximation."""
        from pychebyshev import ChebyshevSpline

        spl = ChebyshevSpline(
            _sin2d, [[-1, 1], [-1, 1]],
            n_nodes=[None, None],
            knots=[[], []],
            error_threshold=1e-6,
        )
        spl.build(verbose=False)
        # Single piece (flat list)
        assert len(spl._pieces) == 1
        assert spl._pieces[0].error_estimate() <= 1e-6

    def test_explicit_n_still_works(self):
        """Backward compat: existing fixed-N spline builds unchanged."""
        from pychebyshev import ChebyshevSpline

        def abs_fn(x):
            return abs(x[0])

        spl = ChebyshevSpline(
            abs_fn, [[-1, 1]],
            n_nodes=[15],
            knots=[[0.0]],
        )
        spl.build(verbose=False)
        # Pieces should use the explicit N
        for piece in spl._pieces:
            assert piece.n_nodes == [15]

    def test_total_build_evals_unbuilt_auto(self):
        """total_build_evals on an unbuilt auto-N spline returns 0, no crash."""
        from pychebyshev import ChebyshevSpline

        def abs_fn(x):
            return abs(x[0])

        spl = ChebyshevSpline(
            abs_fn, [[-1, 1]],
            n_nodes=[None], knots=[[0.0]], error_threshold=1e-6,
        )
        assert spl.total_build_evals == 0
        spl.build(verbose=False)
        # Post-build: sum of per-piece n_evaluations
        assert spl.total_build_evals > 0
        assert spl.total_build_evals == sum(p.n_evaluations for p in spl._pieces)

    def test_spline_neither_n_nor_threshold_raises(self):
        """ChebyshevSpline: omitting both n_nodes and error_threshold -> ValueError."""
        from pychebyshev import ChebyshevSpline

        with pytest.raises(ValueError, match="n_nodes.*error_threshold"):
            ChebyshevSpline(_sin2d, [[-1, 1], [-1, 1]])

    def test_spline_none_without_threshold_raises(self):
        """ChebyshevSpline: None entries in n_nodes without error_threshold -> ValueError."""
        from pychebyshev import ChebyshevSpline

        with pytest.raises(ValueError, match="error_threshold"):
            ChebyshevSpline(
                _sin2d, [[-1, 1], [-1, 1]],
                n_nodes=[None, 11],
            )

    def test_spline_max_n_below_minimum_raises(self):
        """ChebyshevSpline: max_n < 3 fails fast (mirrors ChebyshevApproximation)."""
        from pychebyshev import ChebyshevSpline

        with pytest.raises(ValueError, match="max_n must be at least 3"):
            ChebyshevSpline(
                _sin2d, [[-1, 1], [-1, 1]],
                error_threshold=1e-6, max_n=2,
            )

    def test_spline_knots_default_to_empty_per_dim(self):
        """ChebyshevSpline: omitting knots defaults to empty lists per dim."""
        from pychebyshev import ChebyshevSpline

        spl = ChebyshevSpline(
            _sin2d, [[-1, 1], [-1, 1]], error_threshold=1e-6,
        )
        # knots was normalized to [[], []] internally
        assert spl.knots == [[], []]
        spl.build(verbose=False)
        # Single piece, since every dim has empty knots
        assert len(spl._pieces) == 1

    def test_spline_verbose_auto_n_prints(self, capsys):
        """Auto-N spline with verbose=True exercises the spline-level banner."""
        from pychebyshev import ChebyshevSpline

        spl = ChebyshevSpline(
            _sin2d, [[-1, 1], [-1, 1]],
            n_nodes=[None, None],
            error_threshold=1e-4,
        )
        spl.build(verbose=True)
        captured = capsys.readouterr()
        # Spline-level banner mentions auto-N
        assert "auto-N" in captured.out
        assert "error_threshold" in captured.out

    def test_approximation_verbose_auto_n_prints(self, capsys):
        """Auto-N ChebyshevApproximation with verbose=True prints [auto-N] line."""
        cheb = ChebyshevApproximation(
            _sin2d, [[-1, 1], [-1, 1]],
            error_threshold=1e-4,
        )
        cheb.build(verbose=True)
        captured = capsys.readouterr()
        # _build_with_threshold prints [auto-N] n_nodes=..., error=... each iter
        assert "[auto-N]" in captured.out


def t3(x):
    return x * (4 * x * x - 3)


def test_capped_grid_checks_off_node_values():
    # T3 vanishes at all three roots, but T3(1) = 1.
    a = ChebyshevApproximation(
        lambda p: t3(p[0]), [[-1, 1]], error_threshold=1e-8, max_n=3
    )
    with pytest.warns(RuntimeWarning, match="max_n"):
        a.build(verbose=False)
    assert a.error_estimate() >= 0.99


@pytest.mark.parametrize("dim", [1, 2])
def test_hidden_modes_refine_without_repeating_evaluations(dim):
    seen = []

    def f(p):
        seen.append(tuple(p))
        return math.prod(t3(x) for x in p)

    a = ChebyshevApproximation(f, [[-1, 1]] * dim, error_threshold=1e-8, max_n=12)
    a.build(verbose=False)
    assert a.eval([1.0] * dim, [0] * dim) == pytest.approx(1, abs=1e-10)
    assert len(seen) == a.n_evaluations
    if dim == 1:
        assert len(set(seen)) == len(seen)


def test_mixed_grid_rejects_invalid_count():
    with pytest.raises(ValueError):
        ChebyshevApproximation(
            lambda p: 0, [[-1, 1]] * 2, [0, None], error_threshold=1e-4
        )


def test_adaptive_spline_counts_all_calls():
    calls = 0

    def f(x):
        nonlocal calls
        calls += 1
        return x[0]

    spline = ChebyshevSpline(f, [[-1, 1]], [None], knots=[[0]], error_threshold=1e-6)
    spline.build(verbose=False)
    assert spline.total_build_evals == calls


def test_nonfinite_probe_does_not_leave_a_finished_fit():
    calls = 0

    def f(p):
        nonlocal calls
        calls += 1
        return p[0] if calls <= 3 else math.nan

    a = ChebyshevApproximation(f, [[-1, 1]], error_threshold=1e-6)
    with pytest.raises(ValueError, match="finite"):
        a.build(verbose=False)
    assert not a.built


@pytest.mark.parametrize("kind", [ChebyshevApproximation, ChebyshevSpline])
@pytest.mark.parametrize(
    "counts,threshold,cap",
    [
        ([None], 1e-6, 6),
        ([None, 0], 1e-6, 6),
        ([None, 3], math.nan, 6),
        ([None, 3], 1e-6, 4.5),
    ],
)
def test_invalid_adaptive_configurations(kind, counts, threshold, cap):
    with pytest.raises(ValueError):
        kind(
            lambda p: sum(p),
            [[-1, 1]] * 2,
            counts,
            error_threshold=threshold,
            max_n=cap,
        )


def test_narrow_or_translated_intervals_cannot_hide_a_grid_change():
    from pychebyshev._algebra import _same_domain

    for a, b in [
        ([0, 1e-12], [2e-12, 3e-12]),
        ([1e9, 1e9 + 1], [1e9 + 2, 1e9 + 3]),
        ([100, 101], [100.00000005, 101]),
        ([1e6, 1e6 + 1e-8], [1e6 + 1e-9, 1e6 + 1.1e-8]),
    ]:
        assert not _same_domain([a], [b])
        assert not _same_domain([b], [a])


@pytest.mark.parametrize("dim", [1, 2])
def test_adaptive_validation_stays_inside_open_domain(dim):
    def f(p):
        assert all(0 < x < 1 for x in p)
        return sum(p)

    a = ChebyshevApproximation(
        f, [[0, 1]] * dim, error_threshold=1e-6, max_n=3 if dim == 1 else 12
    )
    a.build(verbose=False)
    assert a.eval([0.25] * dim, [0] * dim) == pytest.approx(0.25 * dim)


def test_tail_budget_is_shared_across_axes():
    # Both T2 tails separately pass 1.0 but their sum is 1.25.
    fit = ChebyshevApproximation(
        lambda p: 1.5 * p[0] ** 2 + p[1] ** 2,
        [[-1, 1]] * 2,
        error_threshold=1,
        max_n=12,
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [6, 3]
    assert fit.error_estimate() == pytest.approx(0.5)


def cubic(x):
    return round(float(x * (4 * x * x - 3)), 12)


@pytest.mark.parametrize("weight", [0.125, 1])
def test_selected_axis_reuses_its_own_samples(weight):
    # Rounding makes the two residuals tie exactly for unit weight.
    fit = ChebyshevApproximation(
        lambda p: cubic(p[0]) - weight * cubic(p[1]),
        [[-1, 1]] * 2,
        error_threshold=1e-8,
        max_n=12,
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [6, 6]
    assert fit.eval([1, -1], [0, 0]) == pytest.approx(1 + weight, abs=1e-9)
    assert fit.n_evaluations == 9 + 36 + 72 + 144 + 2


def t24(x):
    return math.cos(24 * math.acos(min(1, max(-1, x))))


@pytest.mark.parametrize(
    "f,dim",
    [
        # T24 equals 1 at every root of T3 and T6, so both grids see a constant.
        (lambda x: t24(x[0]), 1),
        (lambda x: t24(x[0]) * t24(x[1]), 2),
        # Zero on both grids and at the first irregular probe, 2 * (sqrt(2) - 1) - 1.
        (lambda x: (x[0] + 3 - 2 * math.sqrt(2)) * (t24(x[0]) - 1), 1),
    ],
)
def test_aliased_modes_are_not_accepted(f, dim):
    fit = ChebyshevApproximation(
        lambda p: f([(a - 4) / 2 for a in p]),
        [[2, 6]] * dim,
        error_threshold=1e-6,
        max_n=48,
    )
    fit.build(verbose=False)
    for x in (-0.9, 0.1, 0.55):
        expected = f([x] * dim)
        assert fit.eval([4 + 2 * x] * dim, [0] * dim) == pytest.approx(expected, abs=1e-5)


def test_mixed_probe_refines_smaller_grid_first():
    samples = []

    def f(p):
        assert all(2 < x < 6 for x in p)
        samples.append(tuple(p))
        x, y = [(a - 4) / 2 for a in p]
        return x * x + (2 * cubic(x) ** 2 - 1) * cubic(y)

    # x² forces 6 x 3. T6(x) T3(y) vanishes on both axis probes.
    fit = ChebyshevApproximation(f, [[2, 6]] * 2, error_threshold=1e-8, max_n=12)
    fit.build(verbose=False)
    assert fit.eval([6, 6], [0, 0]) == pytest.approx(2, abs=1e-9)
    # The fractional parts of sqrt(2) and sqrt(3), stretched from [0, 1] to [2, 6].
    probe = (2 + 4 * 0.414213562373095, 2 + 4 * 0.732050807568877)
    # Both irregular points are sent together. The next grid follows them.
    start = next(i for i, p in enumerate(samples) if np.allclose(p, probe)) + 2
    assert len({y for _, y in samples[start : start + 36]}) == 6


def test_validation_accepts_exact_threshold_hit():
    fit = ChebyshevApproximation(
        lambda p: float(abs(p[0]) > 0.9), [[-1, 1]], error_threshold=1, max_n=6
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [3]
    assert fit.error_estimate() == 1


def test_tied_probes_keep_first_grid():
    fit = ChebyshevApproximation(
        lambda p: cubic(p[0]) - cubic(p[1]),
        [[-1, 1]] * 2,
        [3, 3],
        error_threshold=1e-8,
        max_n=12,
    )
    fit.build(verbose=False)
    errors, _, samples = fit._validate_auto_grid([0, 1])
    assert errors[0] == errors[1]
    assert samples.shape == (6, 3)


def test_exact_axis_threshold_still_checks_interaction():
    def f(p):
        # The first irregular probe is (2 sqrt(2) - 3, 2 sqrt(3) - 3).
        if abs(p[0] + 0.172) < 0.1 and abs(p[1] - 0.464) < 0.1:
            return 3
        return float(abs(p[0]) > 0.9)

    fit = ChebyshevApproximation(f, [[-1, 1]] * 2, error_threshold=1, max_n=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit.build(verbose=False)
    assert fit.error_estimate() == 3
    assert any("max_n" in str(w.message) for w in caught)


def test_exact_tail_threshold_allows_validation_without_growth():
    def square(p):
        return p[0] ** 2

    # The exact T2 coefficient is 1/2. Use the measured last bit for equality.
    fixed = ChebyshevApproximation(square, [[-1, 1]], [3])
    fixed.build(verbose=False)
    assert fixed.error_estimate() == pytest.approx(0.5)
    fit = ChebyshevApproximation(
        square, [[-1, 1]], error_threshold=fixed.error_estimate(), max_n=6
    )
    fit.build(verbose=False)
    assert fit.n_nodes == [3]
    assert fit.n_evaluations == 3 + 6 + 2


def test_probe_grid_can_share_a_node_with_the_fitted_grid():
    # Three and five nodes both include the midpoint.
    model = ChebyshevApproximation(
        lambda x: 2 + x[0], [[-1, 1]], error_threshold=1e-12, max_n=5
    )
    model.build(verbose=False)
    assert model.n_nodes == [3]
    assert model.n_evaluations == 3 + 5 + 2
    assert model.error_estimate() < 1e-15


def test_adaptive_timestamp_probes_stay_inside_domain():
    lo = 1.7e9
    hi = lo + 64 * math.ulp(lo)

    def cubic(p):
        assert lo < p[0] < hi
        return (2 * ((p[0] - lo) / (hi - lo)) - 1) ** 3

    a = ChebyshevApproximation(cubic, [[lo, hi]], error_threshold=0.1, max_n=6)
    a.build(verbose=False)
    assert a.n_nodes == [6]
    assert a.eval([lo + (hi - lo) / 4], [0]) == pytest.approx(-0.125, abs=1e-12)


def test_unrepresentable_lookahead_rejected_before_endpoint_call():
    lo = 1.7e9
    hi = lo + 16 * math.ulp(lo)

    def constant(p):
        assert lo < p[0] < hi
        return 1.0

    a = ChebyshevApproximation(constant, [[lo, hi]], error_threshold=0.1, max_n=6)
    with pytest.raises(ValueError, match="interior"):
        a.build(verbose=False)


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


@pytest.mark.parametrize("order", list(itertools.permutations(range(4))))
def test_every_input_order_of_a_coupled_polynomial_is_fitted(order):
    # Degree 4 per input, so six nodes are exact. Every grid of three nodes sees zero.
    def f(p):
        a, b, c, d = (p[k] for k in order)
        return cubic(a) * cubic(b) * (a - b - c + d)

    point = [0.0] * 4
    for k, x in zip(order, (0.5, 0.5, -0.5, 0.5)):
        point[k] = x
    fit = ChebyshevApproximation(f, [[-1, 1]] * 4, error_threshold=1e-8, max_n=8).build()
    assert fit.eval(point) == pytest.approx(1, abs=1e-9)  # (-1)(-1)(0.5 - 0.5 + 0.5 + 0.5)


@pytest.mark.parametrize("dim", [1, 4])
def test_probes_stay_inside_a_domain_of_nine_floats(dim):
    lo, hi = 1.0, 1 + 8 * np.finfo(float).eps
    samples = []

    def constant(p):
        samples.append(list(p))
        return 1.0

    ChebyshevApproximation(constant, [[lo, hi]] * dim, error_threshold=1e-8, max_n=3).build()
    assert lo < np.min(samples) and np.max(samples) < hi


def test_constant_is_not_an_error_on_a_one_node_axis():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = ChebyshevApproximation(
            lambda p: 10.0, [[0, 1]] * 2, [1, None], error_threshold=1e-6
        ).build()
    assert fit.n_nodes == [1, 3]


def test_change_along_a_one_node_axis_is_still_an_error():
    with pytest.warns(RuntimeWarning, match="max_n"):
        ChebyshevApproximation(
            lambda p: p[0], [[0, 1]] * 2, [1, None], error_threshold=1e-6, max_n=6
        ).build()


def test_check_points_make_an_automatic_grid_grow():
    def f(x):
        return math.exp(-0.3 * x[0]) + 5 * math.exp(-5000 * (x[0] - 0.2) ** 2)

    def model(**options):
        return ChebyshevApproximation(f, [[-1, 1]], error_threshold=1e-5, **options)

    peak = math.exp(-0.3 * 0.2) + 5
    assert abs(model().build().eval([0.2]) - peak) > 4.9
    fitted = model(max_n=1024).build(check_points=[0.2])
    assert fitted.eval([0.2]) == pytest.approx(peak, abs=1e-5)
    # Too narrow for 64 nodes: say so instead of reporting success.
    with pytest.warns(RuntimeWarning, match="max_n=64"):
        model().build(check_points=[0.2])


def test_check_points_need_automatic_node_counts():
    fixed = ChebyshevApproximation(lambda x: x[0], [[-1, 1]], [4])
    with pytest.raises(ValueError, match="automatic"):
        fixed.build(check_points=[0.5])
