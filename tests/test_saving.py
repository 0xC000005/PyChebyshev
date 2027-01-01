"""Saving and loading models."""
from __future__ import annotations

import math
import os
import pickle
import stat
import threading

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)
from pychebyshev.barycentric import compute_barycentric_weights


@pytest.mark.parametrize("spline", [False, True])
def test_failed_binary_save_preserves_previous_file(tmp_path, spline):
    args = (lambda p: p[0], [[-1, 1]], [5])
    a = ChebyshevSpline(*args, knots=[[0]]) if spline else ChebyshevApproximation(*args)
    a.build(verbose=False)
    path = tmp_path / "model.pcb"
    a.save(path, format="binary")
    original = path.read_bytes()
    (a._pieces[-1] if spline else a).tensor_values.flat[-1] = np.inf
    with pytest.raises(ValueError):
        a.save(path, format="binary")
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_failed_serialization_preserves_previous_file(tmp_path):
    from pychebyshev import _binary

    def fail(stream, _):
        stream.write(b"partial")
        raise OSError("Failed")

    path = tmp_path / "fit.pcb"
    path.write_bytes(b"previous")
    with pytest.raises(OSError, match="Failed"):
        _binary.write_file(path, fail, None)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name == "nt", reason="Creating links can require elevation")
@pytest.mark.parametrize("existing", [False, True])
def test_binary_save_follows_relative_link(tmp_path, existing):
    target = tmp_path / "models" / "fit.pcb"
    target.parent.mkdir()
    if existing:
        target.write_bytes(b"old")
    link = tmp_path / "alias.pcb"
    link.symlink_to("models/fit.pcb")
    a = ChebyshevApproximation(lambda p: p[0], [[0, 1]], [4])
    a.build(verbose=False)
    a.save(link, format="binary")
    assert link.is_symlink()
    assert ChebyshevApproximation.load(target).eval([0.25], [0]) == pytest.approx(0.25)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_binary_save_respects_creation_mask_and_existing_mode(tmp_path):
    a = ChebyshevApproximation(lambda p: p[0], [[0, 1]], [4])
    a.build(verbose=False)
    control = tmp_path / "regular"
    control.touch()
    path = tmp_path / "model.pcb"
    a.save(path, format="binary")
    assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(control.stat().st_mode)
    path.chmod(0o640)
    a.save(path, format="binary")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@pytest.mark.skipif(os.name == "nt", reason="Creating links can require elevation")
@pytest.mark.parametrize("decoy_exists", [False, True])
def test_binary_save_resolves_parent_relative_to_physical_directory(
    tmp_path, decoy_exists
):
    links = tmp_path / "real" / "links"
    links.mkdir(parents=True)
    target = tmp_path / "real" / "models" / "fit.pcb"
    target.parent.mkdir()
    target.write_bytes(b"old")
    alias = tmp_path / "alias"
    alias.symlink_to("real/links", target_is_directory=True)
    (links / "fit.pcb").symlink_to("../models/fit.pcb")
    decoy = tmp_path / "models" / "fit.pcb"
    if decoy_exists:
        decoy.parent.mkdir()
        decoy.write_bytes(b"unrelated")

    a = ChebyshevApproximation(lambda p: p[0], [[0, 1]], [4])
    a.build(verbose=False)
    path = alias / "fit.pcb"
    a.save(path, format="binary")

    if decoy_exists:
        assert decoy.read_bytes() == b"unrelated"
    else:
        assert not decoy.exists()
    assert os.readlink(alias) == "real/links"
    assert os.readlink(path) == "../models/fit.pcb"
    assert ChebyshevApproximation.load(target).eval([0.25], [0]) == pytest.approx(0.25)


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits")
@pytest.mark.parametrize("mode", [0o444, 0o664])
def test_binary_save_respects_existing_permissions(tmp_path, mode):
    path = tmp_path / "fit.pcb"
    path.write_bytes(b"old")
    path.chmod(mode)
    a = ChebyshevApproximation(lambda p: p[0], [[0, 1]], [3])
    a.build(verbose=False)
    if mode == 0o444:
        with pytest.raises(PermissionError):
            a.save(path, format="binary")
        assert path.read_bytes() == b"old"
    else:
        a.save(path, format="binary")
    assert stat.S_IMODE(path.stat().st_mode) == mode


def test_spline_pickle_retains_piece_validation_error(tmp_path):
    s = ChebyshevSpline(
        lambda p: 1 / (1 + 400 * p[0] ** 2),
        [[-1, 1]],
        [None],
        knots=[[]],
        error_threshold=1e-8,
        max_n=16,
    )
    with pytest.warns(RuntimeWarning, match="max_n"):
        s.build(verbose=False)
    observed = abs(1 - s.eval([0], [0]))
    assert observed > 0.7
    s.save(tmp_path / "fit")
    restored = ChebyshevSpline.load(tmp_path / "fit")
    assert restored.error_estimate() == pytest.approx(observed, abs=1e-12)


def make_fit(kind, function):
    args = (function, [[-1, 1], [-1, 1]], [4, 4])
    if kind == "dense":
        return ChebyshevApproximation(*args)
    if kind == "spline":
        return ChebyshevSpline(*args, knots=[[0], []])
    if kind == "slider":
        return ChebyshevSlider(*args, [[0], [1]], [0, 0])
    return ChebyshevTT(*args)


class _SingleUseMetadata:
    def __init__(self):
        self.calls = 0

    def __getstate__(self):
        self.calls += 1
        assert self.calls == 1, "metadata was serialized more than once"
        return {"calls": self.calls}


@pytest.mark.parametrize("kind", ["dense", "spline", "slider", "tt"])
def test_pickle_serializes_metadata_once(kind, tmp_path):
    fit = make_fit(kind, lambda p: sum(p))
    fit.build(verbose=False, **({"method": "svd"} if kind == "tt" else {}))
    path = tmp_path / "fit.pkl"
    fit.save(path)
    fit.descriptor = _SingleUseMetadata()
    fit.save(path)
    assert fit.descriptor.calls == 1
    assert type(fit).load(path).descriptor.calls == 1


@pytest.mark.parametrize("kind", ["dense", "spline", "slider", "tt"])
def test_failed_pickle_save_preserves_previous_fit(kind, tmp_path):
    fit = make_fit(kind, lambda p: sum(p))
    fit.build(verbose=False, **({"method": "svd"} if kind == "tt" else {}))
    path = tmp_path / "fit.pkl"
    fit.save(path)
    original = path.read_bytes()
    fit.descriptor = threading.Lock()  # Cannot be pickled.
    with pytest.raises(TypeError):
        fit.save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    restored = type(fit).load(path)
    point = [0.25, 0.5]
    value = restored.eval(point) if kind == "tt" else restored.eval(point, [0, 0])
    assert value == pytest.approx(0.75)


@pytest.mark.skipif(os.name != "posix", reason="Unix path traversal")
@pytest.mark.parametrize("route", ["fit/", "fit/.", "missing/../fit", "plain/../fit", "broken"])
def test_invalid_save_path_preserves_file(tmp_path, route):
    fit = make_fit("dense", lambda p: sum(p))
    fit.build(verbose=False)
    target = tmp_path / "fit"
    target.write_bytes(b"keep")
    (tmp_path / "plain").touch()
    (tmp_path / "broken").symlink_to("missing/../fit")
    # Passing a string retains the trailing separator.
    with pytest.raises(OSError):
        fit.save(os.path.join(tmp_path, route))
    assert target.read_bytes() == b"keep"


BOX = [[-1, 1], [0, 3]]


def smooth(x):
    return math.exp(0.5 * x[0]) + x[1] ** 2


def built(model, **options):
    model.build(verbose=False, **options)
    return model


@pytest.mark.parametrize("domain,n", [([0, 1e-6], 60), ([0, 1e30], 12), ([0, 1e6], 60)])
def test_loading_repairs_overflowed_weights(domain, n):
    lo, hi = domain
    model = built(
        ChebyshevApproximation(lambda x: math.exp((x[0] - lo) / (hi - lo)), [domain], [n])
    )
    # 0.21.1 stored the unscaled products, which leave the double range here.
    state = model.__getstate__()
    with np.errstate(all="ignore"):
        state["weights"] = [compute_barycentric_weights(model.node_arrays[0])]
    state["diff_matrices"] = [np.full((n, n), np.nan)]
    loaded = ChebyshevApproximation.__new__(ChebyshevApproximation)
    loaded.__setstate__(state)
    x = lo + 0.3 * (hi - lo)
    assert loaded.eval([x], [0]) == pytest.approx(math.exp(0.3), abs=1e-12)
    slope = loaded.eval([x], [1]) * (hi - lo)
    assert slope == pytest.approx(math.exp(0.3), rel=1e-9)


@pytest.mark.parametrize("kind", ["dense", "spline", "slider"])
def test_saved_files_leave_out_what_loading_recomputes(kind):
    def f(x):
        return math.sin(x[0])

    if kind == "dense":
        model = ChebyshevApproximation(f, [[-1, 1]], [200])
    elif kind == "spline":
        model = ChebyshevSpline(f, [[-1, 1]], [200], [[0.0]])
    else:
        model = ChebyshevSlider(f, [[-1, 1]] * 2, [200, 200], [[0], [1]], [0.0, 0.0])
    data = pickle.dumps(built(model))
    assert len(data) < 12_000  # One 200-node matrix alone is 320,000 bytes.
    point = [0.3] * model.num_dimensions
    loaded = pickle.loads(data)
    for order in ([0] * len(point), [1] + [0] * (len(point) - 1)):
        assert loaded.eval(point, order) == model.eval(point, order)


def test_saved_grid_without_values_keeps_its_matrices():
    grid = ChebyshevApproximation(None, [[-1, 1]], [8], defer_build=True)
    loaded = pickle.loads(pickle.dumps(grid))
    assert np.array_equal(loaded.diff_matrices[0], grid.diff_matrices[0])


def test_auto_sized_spline_saves_in_the_portable_format(tmp_path):
    spline = built(ChebyshevSpline(smooth, BOX, knots=[[0.0], []], error_threshold=1e-6))
    spline.save(tmp_path / "even", format="binary")
    loaded = ChebyshevSpline.load(tmp_path / "even")
    assert loaded.eval([0.3, 2.0], [0, 0]) == spline.eval([0.3, 2.0], [0, 0])

    uneven = built(
        ChebyshevSpline(
            lambda x: math.exp(8 * max(x[0], 0)), [[-1, 1]], knots=[[0.0]],
            error_threshold=1e-6,
        )
    )
    with pytest.raises(NotImplementedError, match="pickle"):
        uneven.save(tmp_path / "uneven", format="binary")


class TestPeekFormatVersion:
    def test_peek_returns_v1_for_current_format(self, cheb_sin_3d, tmp_path):
        path = tmp_path / "model.pcb"
        cheb_sin_3d.save(str(path), format="binary")
        assert ChebyshevApproximation.peek_format_version(str(path)) == 1

    def test_peek_returns_v1_for_spline_pcb(self, spline_abs_1d, tmp_path):
        path = tmp_path / "spline.pcb"
        spline_abs_1d.save(str(path), format="binary")
        assert ChebyshevApproximation.peek_format_version(str(path)) == 1

    def test_peek_invalid_magic_raises(self, tmp_path):
        path = tmp_path / "fake.pcb"
        path.write_bytes(b"NOTPCB\x00\x00\x01\x00\x00\x00")
        with pytest.raises(ValueError, match="not a .pcb file|magic"):
            ChebyshevApproximation.peek_format_version(str(path))

    def test_peek_truncated_file_raises(self, tmp_path):
        path = tmp_path / "trunc.pcb"
        path.write_bytes(b"PCB\x00\x01")  # only 5 bytes, header is 12
        with pytest.raises((ValueError, IOError)):
            ChebyshevApproximation.peek_format_version(str(path))

    def test_peek_nonexistent_file_raises(self, tmp_path):
        path = tmp_path / "missing.pcb"
        with pytest.raises((FileNotFoundError, IOError)):
            ChebyshevApproximation.peek_format_version(str(path))

    def test_peek_does_not_load_full_file(self, cheb_sin_3d, tmp_path):
        """Sanity: peek must not call full deserialize. Truncate after the
        header — peek returns the version, but full load fails."""
        path = tmp_path / "head_only.pcb"
        cheb_sin_3d.save(str(path), format="binary")
        with open(path, "rb") as f:
            full = f.read()
        path.write_bytes(full[:12])
        # peek succeeds
        assert ChebyshevApproximation.peek_format_version(str(path)) == 1
        # full load fails
        with pytest.raises((ValueError, IOError, EOFError)):
            ChebyshevApproximation.load(str(path))


class TestFixtures:
    def test_approx_2d_loads(self):
        from pathlib import Path
        path = Path(__file__).parent / "fixtures" / "approx_2d_simple.pcb"
        cheb = ChebyshevApproximation.load(str(path))
        assert cheb.num_dimensions == 2
        # f(x,y) = x*y; eval(0.5, 0.5) = 0.25
        assert cheb.eval([0.5, 0.5], [0, 0]) == pytest.approx(0.25, abs=1e-6)

    def test_approx_5d_loads(self):
        from pathlib import Path
        path = Path(__file__).parent / "fixtures" / "approx_5d_bs.pcb"
        cheb = ChebyshevApproximation.load(str(path))
        assert cheb.num_dimensions == 5

    def test_spline_kink_loads(self):
        from pathlib import Path
        path = Path(__file__).parent / "fixtures" / "spline_1d_kink.pcb"
        spl = ChebyshevSpline.load(str(path))
        assert spl.num_dimensions == 1
        assert spl.eval([0.5], [0]) == pytest.approx(0.5, abs=1e-3)
