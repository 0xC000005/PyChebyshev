"""Nodes and evaluation points."""
from __future__ import annotations

import math

import numpy as np

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevTT,
)


class TestGetNumEvaluationPoints:
    def test_approximation_product_of_n_nodes(self, cheb_sin_3d):
        # Built with [10, 8, 4]
        assert cheb_sin_3d.get_num_evaluation_points() == 10 * 8 * 4

    def test_spline_sum_across_pieces(self, spline_abs_1d):
        """Spline returns sum of per-piece grid sizes (matching grid, not work)."""
        expected = sum(
            int(np.prod(piece.n_nodes)) for piece in spline_abs_1d._pieces
        )
        assert spline_abs_1d.get_num_evaluation_points() == expected

    def test_slider_matches_total_build_evals(self):
        def f(x):
            return math.sin(x[0]) + math.sin(x[1])

        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [8, 8], partition=[[0], [1]],
            pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        assert slider.get_num_evaluation_points() == slider.total_build_evals

    def test_tt_returns_full_grid_size(self, tt_sin_3d):
        """TT returns prod(n_nodes), the full Cartesian grid (not the sparse cross sample count)."""
        expected = int(np.prod(tt_sin_3d.n_nodes))
        assert tt_sin_3d.get_num_evaluation_points() == expected


class TestGetEvaluationPoints:
    def test_approximation_shape(self, cheb_sin_3d):
        pts = cheb_sin_3d.get_evaluation_points()
        assert pts.shape == (10 * 8 * 4, 3)
        assert pts.dtype == np.float64

    def test_approximation_within_domain(self, cheb_sin_3d):
        pts = cheb_sin_3d.get_evaluation_points()
        # Domain is [[-1,1], [-1,1], [1,3]]
        assert pts[:, 0].min() >= -1.0 and pts[:, 0].max() <= 1.0
        assert pts[:, 1].min() >= -1.0 and pts[:, 1].max() <= 1.0
        assert pts[:, 2].min() >= 1.0 and pts[:, 2].max() <= 3.0

    def test_approximation_count_matches_num_eval_points(self, cheb_sin_3d):
        pts = cheb_sin_3d.get_evaluation_points()
        assert len(pts) == cheb_sin_3d.get_num_evaluation_points()

    def test_approximation_unique_nodes_per_dim(self):
        def f(x):
            return x[0] + x[1]

        cheb = ChebyshevApproximation(f, [[-1, 1], [0, 1]], [4, 4])
        cheb.build(verbose=False)
        pts = cheb.get_evaluation_points()
        assert pts.shape == (16, 2)
        assert len(np.unique(pts[:, 0])) == 4
        assert len(np.unique(pts[:, 1])) == 4

    def test_spline_concatenates_pieces(self, spline_abs_1d):
        pts = spline_abs_1d.get_evaluation_points()
        assert pts.shape[1] == 1
        assert len(pts) == spline_abs_1d.get_num_evaluation_points()

    def test_slider_returns_2d_array(self):
        def f(x):
            return math.sin(x[0]) + math.sin(x[1])

        slider = ChebyshevSlider(
            f, [[-1, 1], [-1, 1]], [8, 8], partition=[[0], [1]],
            pivot_point=[0.0, 0.0],
        )
        slider.build(verbose=False)
        pts = slider.get_evaluation_points()
        assert pts.ndim == 2
        assert pts.shape[1] == 2
        assert len(pts) == slider.get_num_evaluation_points()

    def test_tt_returns_2d_array(self, tt_sin_3d):
        pts = tt_sin_3d.get_evaluation_points()
        assert pts.ndim == 2
        assert pts.shape[1] == 3
        assert len(pts) == tt_sin_3d.get_num_evaluation_points()

    def test_consistency_with_get_num_eval_points(self):
        """The fundamental contract: len(get_evaluation_points) == get_num_evaluation_points."""
        def f(x):
            return x[0] * x[1]

        cheb = ChebyshevApproximation(f, [[-1, 1], [-1, 1]], [5, 7])
        cheb.build(verbose=False)
        pts = cheb.get_evaluation_points()
        assert len(pts) == cheb.get_num_evaluation_points()
        assert len(pts) == 5 * 7


class TestTTNodes:
    def test_static_method_callable_without_instance(self):
        result = ChebyshevTT.nodes([[-1, 1], [-1, 1]], [4, 4])
        assert isinstance(result, dict)

    def test_returns_dict_with_nodes_per_dim(self):
        result = ChebyshevTT.nodes([[-1, 1], [-1, 1]], [4, 5])
        assert "nodes_per_dim" in result
        assert len(result["nodes_per_dim"]) == 2
        assert len(result["nodes_per_dim"][0]) == 4
        assert len(result["nodes_per_dim"][1]) == 5

    def test_node_count_matches_input(self):
        result = ChebyshevTT.nodes([[-1, 1]] * 3, [3, 5, 7])
        assert [len(n) for n in result["nodes_per_dim"]] == [3, 5, 7]

    def test_nodes_within_domain(self):
        result = ChebyshevTT.nodes([[0, 2], [-3, 3]], [6, 6])
        for d, (lo, hi) in enumerate([[0, 2], [-3, 3]]):
            nodes = result["nodes_per_dim"][d]
            assert nodes.min() >= lo - 1e-12
            assert nodes.max() <= hi + 1e-12

    def test_consistency_with_approximation_nodes(self):
        tt_result = ChebyshevTT.nodes([[-1, 1], [-1, 1]], [5, 5])
        cheb_result = ChebyshevApproximation.nodes([[-1, 1], [-1, 1]], [5, 5])
        for d in range(2):
            np.testing.assert_array_equal(
                tt_result["nodes_per_dim"][d], cheb_result["nodes_per_dim"][d]
            )
