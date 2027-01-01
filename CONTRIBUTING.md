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

## Mutation tests

[mutmut](https://mutmut.readthedocs.io) makes small changes to the code and checks that a test
fails for each. On pull requests that touch the code or tests, CI runs it on algebra, calculus,
slicing and sensitivity, and needs 80% caught. Before a release, start the Mutation Tests workflow
by hand to run it on the whole package, in parallel jobs that each need 80%.

```bash
uv run --locked --group mutation mutmut run "pychebyshev._calculus.*"  # one module
uv run --locked --group mutation mutmut results                        # the changes no test caught
uv run --locked --group mutation mutmut show NAME
```

A change can make the code ask for a lot of memory. On Linux, run `ulimit -d 4000000` first to
stop any process at 4 GB.

A surviving change can be harmless, such as a reworded message. Add a test only when the
result would be wrong, and work out the expected value independently of the code.

## Binary fixtures

Run `uv run --locked python scripts/generate_test_fixtures.py` only when
intentionally refreshing the examples. Inspect the binary diff and run the
binary format and C reader tests. ChebyshevSharp uses separate examples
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
