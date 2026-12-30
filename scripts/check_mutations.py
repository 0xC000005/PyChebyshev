"""Replay selected regressions against independent tests in a disposable copy."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "numerical_references",
    "numerical_contracts",
    "kernel_references",
    "cross_acceptance",
)

# Each edit must be unique and fail the named reference test.
MUTATIONS = [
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
        "4.0 * h1 * h2",
        "4.0 * h1 / h2",
        "mixed_partials_use_both_step_sizes",
    ),
    (
        "barycentric",
        "lo + (self.nodes[dim][0] - lo) / 2",
        "lo",
        "adaptive_validation_stays_inside_open_domain",
    ),
    (
        "barycentric",
        "0.25 * lo + 0.75 * hi",
        "hi",
        "adaptive_validation_stays_inside_open_domain",
    ),
    (
        "barycentric",
        "len(auto_dims) > 1",
        "len(auto_dims) > 2",
        "hidden_modes_refine_without_repeating_evaluations",
    ),
    (
        "_binary",
        "temp.replace(target)",
        "temp.replace(path)",
        "binary_save_follows_relative_link",
    ),
    (
        "_binary",
        "with stream:",
        "with stream:\n            temp.chmod(0o600)",
        "binary_save_respects_creation_mask_and_existing_mode",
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
