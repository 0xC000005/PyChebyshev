"""Replay selected regressions against independent tests in a disposable copy."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "derived_models",
    "numerical_references",
    "numerical_contracts",
    "kernel_references",
    "cross_acceptance",
    "convergence",
    "review_regressions",
    "precision_boundaries",
    "state_integrity",
    "wrong_answers",
)

# Each edit must be unique and fail the named reference test.
MUTATIONS = [
    (
        "_binary",
        "writer(buffer, model)",
        "writer(buffer, model); writer(buffer, model)",
        "pickle_serializes_metadata_once",
    ),
    (
        "slider",
        "pivot_value = float(self.function(self.pivot_point, self.additional_data))",
        "self.pivot_value = pivot_value = float(self.function(self.pivot_point, self.additional_data))",
        "nonfinite_pivot_cannot_replace_good_slider",
    ),
    (
        "slider",
        "slides = [slide.slice([]) for slide in self.slides]",
        "slides = list(self.slides)",
        "scaling_derived_fit_leaves_parent_unchanged",
    ),
    (
        "barycentric",
        "_binary.write_file(path, _binary.write_pickle, self)",
        'with open(path, "wb") as stream: _binary.write_pickle(stream, self)',
        "failed_pickle_save_preserves_previous_fit",
    ),
    (
        "barycentric",
        "weights = np.exp(logs - logs.max())",
        "weights = np.sin(np.pi * (np.arange(len(nodes)) + 0.5) / len(nodes))",
        "timestamp_grid_reproduces_exponential",
    ),
    (
        "tensor_train",
        "else range(d - 1, -1, -1)",
        "else range(0, -1, -1)",
        "reverse_sweep_revisits_middle_factor",
    ),
    (
        "tensor_train",
        "T_new = reconstruct(cores) * scale",
        "T_new = reconstruct(cores)",
        "fixed_rank_stops_at_expected_projection",
    ),
    (
        "tensor_train",
        "return 0.0 if difference == 0 else math.inf",
        "return 0.0",
        "nonzero_fit_against_zero_has_infinite_relative_error",
    ),
    (
        "barycentric",
        "max(errors) > self.error_threshold",
        "max(errors) >= self.error_threshold",
        "exact_axis_threshold_still_checks_interaction",
    ),
    (
        "barycentric",
        "if err <= self.error_threshold:\n                start",
        "if err < self.error_threshold:\n                start",
        "exact_tail_threshold_allows_validation_without_growth",
    ),
    (
        "tensor_train",
        'range(d) if direction == "left_to_right" else range(d - 1, -1, -1)',
        "range(d)",
        "fixed_rank_stops_at_expected_projection",
    ),
    (
        "tensor_train",
        "if err < tol:",
        "if err > tol:",
        "grid_residual_uses_target_scale",
    ),
    (
        "barycentric",
        "not capped and errors[dim] > worst",
        "not capped or errors[dim] > worst",
        "tied_probes_keep_first_grid",
    ),
    (
        "barycentric",
        "max(errors) > self.error_threshold",
        "min(errors) > self.error_threshold",
        "selected_axis_reuses_its_own_samples",
    ),
    (
        "tensor_train",
        "if rel_change < tolerance:",
        "if rel_change > tolerance:",
        "fixed_rank_stops_at_expected_projection",
    ),
    (
        "tensor_train",
        "range(max_iter):",
        "range(max_iter + 1):",
        "fixed_rank_stops_at_expected_projection",
    ),
    (
        "tensor_train",
        "float(difference / norm)",
        "float(difference * norm)",
        "fixed_rank_stops_at_expected_projection",
    ),
    (
        "tensor_train",
        "float(difference / norm)",
        "float(difference / max(norm, 1e-30))",
        "grid_residual_uses_target_scale",
    ),
    (
        "tensor_train",
        "tolerance=tol * 0.1, max_iter=5",
        "tolerance=tol / 0.1, max_iter=5",
        "rank_one_stops_only_after_meeting_grid_budget",
    ),
    (
        "barycentric",
        "err = float(sum(per_dim))",
        "err = float(max(per_dim))",
        "tail_budget_is_shared_across_axes",
    ),
    (
        "barycentric",
        "not capped and errors[dim] > worst",
        "not capped and errors[dim] >= worst",
        "tied_probes_keep_first_grid",
    ),
    (
        "barycentric",
        "min(auto_dims, key=self.n_nodes.__getitem__)",
        "max(auto_dims, key=self.n_nodes.__getitem__)",
        "mixed_probe_refines_smaller_grid_first",
    ),
    (
        "barycentric",
        "if err <= self.error_threshold:\n                    break",
        "if err < self.error_threshold:\n                    break",
        "validation_accepts_exact_threshold_hit",
    ),
    (
        "_calculus",
        "list(dict.fromkeys(dims))",
        "sorted(set(dims))",
        "bounds_follow_the_dimension_permutation",
    ),
    (
        "_sensitivity",
        "c.flat[0] -= mean",
        "c.flat[0] = 0",
        "symmetric_product_has_only_interaction_energy",
    ),
    (
        "_sensitivity",
        "(hi - lo) / widths[i]",
        "1.0",
        "piecewise_step_has_between_piece_variance",
    ),
    (
        "_sensitivity",
        "_, center = _orth_left_core(center, cores[j + 1])",
        "center = cores[j + 1]",
        "tt_sensitivity_does_not_depend_on_a_large_constant",
    ),
    (
        "tensor_train",
        "rank_cutoff = min(1e-12, tol)",
        "rank_cutoff = 1e-12",
        "weak_rank_two_mode_survives_tight_tolerance",
    ),
    (
        "tensor_train",
        "best_cores is None or error < best_error",
        "best_cores is None or error < 0.9 * best_error",
        "small_improvement_that_meets_tolerance_is_kept",
    ),
    (
        "tensor_train",
        "if np.abs(B[i, j]) <= tol:",
        "if True:",
        "row_swaps_recover_independent_directions",
    ),
    (
        "tensor_train",
        "value *= 2.0 / (b - a)",
        "value *= 1.0",
        "mixed_partials_use_both_domain_scales",
    ),
    (
        "barycentric",
        "axis = np.setdiff1d(axis[(lo < axis) & (axis < hi)], self.nodes[dim])",
        "axis = np.setdiff1d(axis, self.nodes[dim])",
        "adaptive_timestamp_probes_stay_inside_domain",
    ),
    (
        "barycentric",
        "if distance == 0:",
        "if distance < 1e-14:",
        "narrow_interval_resolves_distinct_coordinates",
    ),
    (
        "barycentric",
        "terms = weights * (distance / diff)",
        "terms = weights / diff",
        "slice_next_to_zero_node",
    ),
    (
        "barycentric",
        "(1 - t) * lo + t * hi",
        "hi",
        "adaptive_validation_stays_inside_open_domain",
    ),
    (
        "barycentric",
        "for shift in (0, 1):",
        "for shift in (0,):",
        "aliased_modes_are_not_accepted",
    ),
    (
        "tensor_train",
        "_raw_func(self._user_point(point), _data)",
        "_raw_func(point, _data)",
        "rebound_function_uses_the_callers_axis_order",
    ),
    (
        "barycentric",
        "if self.weights is not None:\n            self.weights,",
        "if False:\n            self.weights,",
        "loading_repairs_overflowed_weights",
    ),
    (
        "barycentric",
        'state["weights"] = state["diff_matrices"] = []',
        "pass",
        "saved_files_leave_out_what_loading_recomputes",
    ),
    (
        "tensor_train",
        "for i in range(j - 1):",
        "for i in range(k, j - 1):",
        "reorder_keeps_the_accuracy_of_the_fit",
    ),
    (
        "barycentric",
        "max(n - 2, min(1, n - 1))",
        "n - 1",
        "estimate_sees_the_error_of_an_even_function",
    ),
    (
        "_calculus",
        "1e-10 * (b - a)",
        "1e-10 * (b - a + 1)",
        "close_roots_on_a_narrow_domain_are_kept",
    ),
]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "pychebyshev"
        shutil.copytree(
            ROOT / "src/pychebyshev",
            package,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        for test in TESTS:
            shutil.copy(ROOT / f"tests/test_{test}.py", root)

        # Run from the copy. Disable bytecode caching between edits of equal size.
        cmd = [sys.executable, "-B", "-m", "pytest", "-q", "--junitxml=results.xml"]
        subprocess.run(cmd, cwd=root, check=True, umask=0o022)
        for module, old, new, test in MUTATIONS:
            path = package / f"{module}.py"
            source = path.read_text()
            if source.count(old) != 1:
                sys.exit(f"Update stale mutation in {module}: {old}")
            path.write_text(source.replace(old, new))
            run = subprocess.run(
                [*cmd, "-k", test],
                check=False,
                cwd=root,
                umask=0o022,
                capture_output=True,
                text=True,
            )
            path.write_text(source)
            if run.returncode == 0:
                sys.exit(f"Survived in {module}: {old} -> {new}")
            if run.returncode != 1:
                sys.exit(run.stdout + run.stderr)
            # Collection failures, fixture errors and unrelated exceptions do not count.
            failures = ElementTree.parse(root / "results.xml").iter("failure")
            if not any(
                f.get("message", "").startswith(("assert ", "AssertionError"))
                for f in failures
            ):
                sys.exit(run.stdout + run.stderr)
            print(f"Detected by {test}: {old} -> {new}")


if __name__ == "__main__":
    main()
