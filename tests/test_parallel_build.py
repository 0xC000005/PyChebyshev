"""Parallel builds and progress bars."""
from __future__ import annotations

import math
import os
import time
from functools import partial

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)
from pychebyshev._parallel import _evaluate_points
from pychebyshev._progress import _maybe_progress


class TestMaybeProgress:
    def test_passthrough_when_verbose_false(self):
        items = list(range(5))
        result = list(_maybe_progress(items, desc="test", verbose=False))
        assert result == items

    def test_passthrough_when_verbose_true(self):
        items = list(range(5))
        result = list(_maybe_progress(items, desc="test", verbose=True))
        assert result == items

    def test_wraps_with_tqdm_when_verbose_2(self):
        items = list(range(3))
        result = list(_maybe_progress(items, desc="test", verbose=2))
        assert result == items


# Module-level functions (picklable for ProcessPoolExecutor)
def _t3_f_simple(x):
    return math.sin(x[0]) + math.cos(x[1])


def _t3_f_with_ad(x, ad):
    return ad["k"] * x[0]


def _wait_for_both_workers(directory, x):
    """From point 600 on, wait until a second worker has such a point too."""
    if x[0] < 600:
        return 0
    (directory / str(os.getpid())).touch()
    deadline = time.monotonic() + 60
    while len(os.listdir(directory)) < 2:
        if time.monotonic() > deadline:
            raise TimeoutError("one worker got all the slow points")
        time.sleep(0.01)
    return os.getpid()


class TestParallelBuildApproximation:
    def test_parallel_matches_sequential(self):
        seq = ChebyshevApproximation(_t3_f_simple, [[-1, 1], [-1, 1]], [10, 10])
        seq.build(verbose=False)
        par = ChebyshevApproximation(
            _t3_f_simple, [[-1, 1], [-1, 1]], [10, 10], n_workers=2
        )
        par.build(verbose=False)
        np.testing.assert_allclose(seq.tensor_values, par.tensor_values, rtol=1e-12)

    def test_workers_share_slow_neighbours(self, tmp_path):
        function = partial(_wait_for_both_workers, tmp_path)
        workers = _evaluate_points(function, [[i] for i in range(640)], n_workers=2)
        assert len(set(workers[600:])) == 2

    def test_n_workers_minus_one_uses_cpu_count(self):
        cheb = ChebyshevApproximation(
            _t3_f_simple, [[-1, 1], [-1, 1]], [4, 4], n_workers=-1
        )
        cheb.build(verbose=False)
        assert cheb.built

    def test_n_workers_zero_rejected(self):
        with pytest.raises(ValueError, match="n_workers"):
            ChebyshevApproximation(
                _t3_f_simple, [[-1, 1], [-1, 1]], [4, 4], n_workers=0
            )

    def test_n_workers_default_is_none(self):
        cheb = ChebyshevApproximation(_t3_f_simple, [[-1, 1], [-1, 1]], [4, 4])
        assert cheb.n_workers is None

    def test_n_workers_negative_below_minus_one_rejected(self):
        with pytest.raises(ValueError, match="n_workers"):
            ChebyshevApproximation(
                _t3_f_simple, [[-1, 1], [-1, 1]], [4, 4], n_workers=-5
            )

    def test_parallel_with_bound_data(self):
        sentinel = {"k": 7}
        cheb = ChebyshevApproximation(
            partial(_t3_f_with_ad, ad=sentinel), [[-1, 1]], [4], n_workers=2,
        )
        cheb.build(verbose=False)
        # f(x, ad) = 7 * x; eval at 0.5 should be 3.5
        assert cheb.eval([0.5], [0]) == pytest.approx(3.5, abs=1e-10)

    def test_n_workers_bool_rejected(self):
        with pytest.raises(ValueError, match="n_workers"):
            ChebyshevApproximation(
                _t3_f_simple, [[-1, 1], [-1, 1]], [4, 4], n_workers=True
            )


def _t4_f_abs(x):
    return abs(x[0])


def _t4_f_x_squared(x):
    return x[0] ** 2


class TestParallelBuildSpline:
    def test_parallel_matches_sequential(self):
        # n_nodes=[8]: flat form — 8 nodes per dimension for all pieces in this 1D spline
        seq = ChebyshevSpline(_t4_f_abs, [[-1, 1]], knots=[[0.0]], n_nodes=[8])
        seq.build(verbose=False)
        par = ChebyshevSpline(
            _t4_f_abs, [[-1, 1]], knots=[[0.0]], n_nodes=[8], n_workers=2,
        )
        par.build(verbose=False)
        for x in [-0.7, -0.3, 0.3, 0.7]:
            assert seq.eval([x], [0]) == pytest.approx(par.eval([x], [0]), abs=1e-10)

    def test_spline_n_workers_propagates_to_pieces(self):
        spl = ChebyshevSpline(
            _t4_f_x_squared, [[-1, 1]], knots=[[0.0]], n_nodes=[6], n_workers=2,
        )
        spl.build(verbose=False)
        for piece in spl._pieces:
            assert piece.n_workers == 2

    def test_spline_n_workers_default_none(self):
        spl = ChebyshevSpline(_t4_f_x_squared, [[-1, 1]], knots=[[0.0]], n_nodes=[4])
        assert spl.n_workers is None
        spl.build(verbose=False)
        # Pieces should also have n_workers=None
        for piece in spl._pieces:
            assert piece.n_workers is None

    def test_spline_n_workers_minus_one(self):
        spl = ChebyshevSpline(
            _t4_f_x_squared, [[-1, 1]], knots=[[0.0]], n_nodes=[4], n_workers=-1,
        )
        spl.build(verbose=False)
        # Each piece should have positive int n_workers (cpu_count)
        for piece in spl._pieces:
            assert isinstance(piece.n_workers, int) and piece.n_workers >= 1

    def test_special_points_dispatch_forwards_n_workers(self):
        """ChebyshevApproximation.__new__ dispatch to Spline must forward n_workers."""
        def f(x):
            return abs(x[0])

        obj = ChebyshevApproximation(
            f, [[-1, 1]],
            n_nodes=[[6, 6]],
            special_points=[[0.0]],
            n_workers=2,
        )
        # Should be a ChebyshevSpline (dispatched), with n_workers preserved
        assert isinstance(obj, ChebyshevSpline)
        assert obj.n_workers == 2


def _t5_f_simple(x):
    return x[0]


def _t5_f_2d(x):
    return x[0] + x[1]


class TestProgressBars:
    def test_verbose_2_does_not_break_approximation_build(self):
        cheb = ChebyshevApproximation(_t5_f_simple, [[-1, 1]], [4])
        cheb.build(verbose=2)
        assert cheb.built

    def test_verbose_2_does_not_break_spline_build(self):
        spl = ChebyshevSpline(
            _t5_f_simple, [[-1, 1]], knots=[[0.0]], n_nodes=[4]
        )
        spl.build(verbose=2)
        assert spl.built

    def test_verbose_2_does_not_break_slider_build(self):
        slider = ChebyshevSlider(
            _t5_f_2d, [[-1, 1], [-1, 1]], [4, 4],
            partition=[[0], [1]], pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=2)
        assert slider.built

    def test_verbose_2_does_not_break_tt_build(self):
        tt = ChebyshevTT(_t5_f_2d, [[-1, 1], [-1, 1]], [4, 4])
        tt.build(verbose=2)
        assert tt.built

    def test_verbose_false_no_progress_output(self, capsys):
        cheb = ChebyshevApproximation(_t5_f_simple, [[-1, 1]], [4])
        cheb.build(verbose=False)
        captured = capsys.readouterr()
        assert "it/s" not in captured.err and "it/s" not in captured.out

    def test_verbose_true_unchanged(self):
        # Existing verbose=True path should still work
        cheb = ChebyshevApproximation(_t5_f_simple, [[-1, 1]], [4])
        cheb.build(verbose=True)
        assert cheb.built


def _t8_f(x):
    return math.sin(x[0])


class TestCrossFeatures:
    @pytest.fixture
    def matplotlib_or_skip(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            return matplotlib
        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_plot_after_algebra(self, matplotlib_or_skip):
        """v0.19 viz works on algebra-result interpolants (function=None)."""
        a = ChebyshevApproximation(_t8_f, [[-1, 1]], [4])
        a.build(verbose=False)
        b = ChebyshevApproximation(_t8_f, [[-1, 1]], [4])
        b.build(verbose=False)
        sum_obj = a + b
        ax = sum_obj.plot_1d()
        assert ax is not None

    def test_plot_after_clone(self, matplotlib_or_skip):
        """v0.16 clone() result supports v0.19 plotting."""
        cheb = ChebyshevApproximation(_t8_f, [[-1, 1]], [8])
        cheb.build(verbose=False)
        ax = cheb.clone().plot_1d()
        assert ax is not None

    def test_plot_after_tt_extrude(self, matplotlib_or_skip):
        """v0.18 TT extrude() result supports v0.19 plotting."""
        tt = ChebyshevTT(_t8_f, [[-1, 1]], [6])
        tt.build(verbose=False)
        extruded = tt.extrude((1, (0, 1), 4))
        ax = extruded.plot_1d(fixed={1: 0.5})
        assert ax is not None

    def test_plot_convergence_after_algebra_raises(self, matplotlib_or_skip):
        """plot_convergence requires function-bound; algebra result has function=None."""
        a = ChebyshevApproximation(_t8_f, [[-1, 1]], [4])
        a.build(verbose=False)
        b = ChebyshevApproximation(_t8_f, [[-1, 1]], [4])
        b.build(verbose=False)
        sum_obj = a + b
        with pytest.raises(RuntimeError, match="function"):
            sum_obj.plot_convergence()

    def test_n_workers_with_descriptor_and_bound_data(self):
        """A partial reaches the workers; descriptor preserved."""
        sentinel = {"k": 5}
        cheb = ChebyshevApproximation(
            partial(_t8_f_with_ad, ad=sentinel), [[-1, 1]], [4], n_workers=2,
        )
        cheb.descriptor = "source"
        cheb.build(verbose=False)
        assert cheb.descriptor == "source"
        assert cheb.eval([0.5], [0]) == pytest.approx(2.5, abs=1e-10)

    def test_save_load_with_n_workers(self, tmp_path):
        """Save/load preserves the interpolant; n_workers default after load is None."""
        cheb = ChebyshevApproximation(_t8_f, [[-1, 1]], [6], n_workers=2)
        cheb.build(verbose=False)
        path = tmp_path / "cheb.pkl"
        cheb.save(str(path))
        loaded = ChebyshevApproximation.load(str(path))
        assert loaded.eval([0.3], [0]) == pytest.approx(cheb.eval([0.3], [0]), abs=1e-10)


def _t8_f_with_ad(x, ad):
    return ad["k"] * x[0]


def test_parallel_points_are_sent_in_chunks(monkeypatch):
    from pychebyshev import _parallel

    sizes = []

    class Pool(_parallel.ProcessPoolExecutor):
        def map(self, fn, points, chunksize=1):
            sizes.append(chunksize)
            return map(fn, points)

    monkeypatch.setattr(_parallel, "ProcessPoolExecutor", Pool)
    for count in (3, 1000):
        points = [[float(i)] for i in range(count)]
        result = _parallel._evaluate_points(lambda x: 2 * x[0], points, n_workers=2)
        assert result.tolist() == [2.0 * i for i in range(count)]
    assert sizes == [1, 15]
