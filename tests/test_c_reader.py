"""The C reference reader agrees with Python and rejects malformed files."""

import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from pychebyshev import ChebyshevApproximation

SOURCE = Path(__file__).parents[1] / "examples/binary_reader/reader.c"
CC = shutil.which("cc")
pytestmark = pytest.mark.skipif(CC is None, reason="no C compiler")


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    program = tmp_path_factory.mktemp("reader") / "reader"
    subprocess.run([CC, "-std=c99", "-Wall", "-Wextra", "-Werror", "-o", program, SOURCE, "-lm"], check=True)
    return program


def run(reader, path, *point):
    return subprocess.run(
        [reader, path, *map(repr, point)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("width, n", [(1.0, 1), (2.0, 20), (1000.0, 130), (1e6, 60), (1e-3, 90)])
def test_linear_function_on_narrow_and_wide_domains(reader, tmp_path, width, n):
    model = ChebyshevApproximation(lambda x, _: 1 + (x[0] - width / 2) / width, 1, [[0, width]], [n])
    model.build(verbose=False)
    path = tmp_path / "model.pcb"
    model.save(path, format="binary")
    expected = 1.0 if n == 1 else 0.87
    assert float(run(reader, path, 0.37 * width).stdout) == pytest.approx(expected, abs=1e-13)


def test_axes_are_read_in_order(reader, tmp_path):
    model = ChebyshevApproximation(lambda x, _: x[0] - 10 * x[1] ** 3, 2, [[0, 1], [2, 4]], [2, 5])
    model.build(verbose=False)
    path = tmp_path / "model.pcb"
    model.save(path, format="binary")
    assert float(run(reader, path, 0.25, 3.0).stdout) == pytest.approx(-269.75, abs=1e-11)


@pytest.mark.parametrize(
    "bounds, counts, message",
    [
        ((-1, 1), [2] * 64, "invalid n_nodes"),
        ((-1, 1), [2**32 - 1] * 2, "invalid n_nodes"),
        ((-1, 1), [0], "invalid n_nodes"),
        ((-1, 1), [3], "invalid n_nodes"),
        ((1, 1), [1], "invalid domain"),
        ((-1, float("nan")), [1], "invalid domain"),
    ],
)
def test_malformed_files_are_rejected(reader, tmp_path, bounds, counts, message):
    d = len(counts)
    path = tmp_path / "bad.pcb"
    path.write_bytes(
        b"PCB\0" + struct.pack("<BBHII", 1, 0, 1, 0, d)
        + struct.pack(f"<{2 * d}d", *[bounds[0]] * d, *[bounds[1]] * d)
        + struct.pack(f"<{d}I", *counts)
        + struct.pack("<d", 1.0)
    )
    result = run(reader, path, *[0.0] * d)
    assert (result.returncode, result.stdout) == (1, "")
    assert message in result.stderr
