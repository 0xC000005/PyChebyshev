# Contributing to PyChebyshev

Use Python 3.11 or newer. Run these checks from the repository root.

```bash
uv sync --locked
uv run --locked pytest tests
uv run --locked ruff check src tests scripts
uv run --locked mkdocs build --strict
uv build
```

Review the edits that ruff suggests before applying them. For numerical fixes, include a regression test
and explain how you obtained the expected value. For benchmark changes,
record the dependency versions, input points and error metric. See the
[benchmark instructions](docs/benchmarks.md).

## Targeted mutation checks

On Linux, run `uv run --locked python scripts/check_mutations.py`. CI runs
this once on Python 3.13. A clean control must pass first. Each edit in a
temporary copy must then fail its designated numerical or file-handling
assertion. The script stops on a surviving mutation, an outdated source
match or a broken test run. The checkout remains untouched.

If a refactor changes a source match, update the edit to reproduce the same
fault. Favor errors with an independent expected result, such as a wrong
mixed derivative denominator or omitted interval weights. Removing division
by the total mass of a complete normalized partition is equivalent in exact
arithmetic. Avoid requiring an assertion to detect rounding differences.
These selected cases give no whole-library mutation percentage.

## Binary fixtures

Run `uv run --locked python scripts/generate_test_fixtures.py` only when
intentionally refreshing the examples. Inspect the binary diff and run the
[reader tests](readers/README.md). ChebyshevSharp uses separate examples
with the same filenames. In particular, its 2D fixture uses `x + y` on a
3×3 grid and ours uses `x * y` on a 4×4 grid.

## Pull requests and releases

Keep your branch current with `main`. Wait for the Python 3.11–3.15 matrix,
strict documentation build, wheel smoke test and Codecov patch check.
Review CodeQL results before merging. GitHub Actions deploys the documentation
from the tested build on `main`. To retry, run the Tests workflow on `main`.

For an approved release, update `src/pychebyshev/_version.py`, run `uv lock`
and update the changelog in a PR. After it merges, publish a GitHub release
tagged `vX.Y.Z` at the verified commit. The release workflow checks the tag,
runs the tests, builds the distributions and exercises the installed wheel
before publishing the verified artifacts to PyPI through trusted publishing.
