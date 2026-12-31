"""Reference cases for rounded grids and persistence."""

import math
import os
import stat

import numpy as np
import pytest

from pychebyshev import ChebyshevApproximation, ChebyshevTT

EPOCH = 1.7e9


@pytest.mark.parametrize("route", ["build", "values", "binary", "pickle", "slice"])
def test_timestamp_grid_reproduces_exponential(route, tmp_path):
    domain = [[EPOCH, EPOCH + 1]]
    a = ChebyshevApproximation(
        lambda p, _: math.exp(-1.5 * (p[0] - EPOCH)), 1, domain, [16]
    )
    a.build(verbose=False)
    if route == "values":
        a = ChebyshevApproximation.from_values(a.tensor_values, 1, domain, [16])
    if route == "slice":
        a = a.extrude((1, (-1, 1), 3)).slice((1, 0.25))
    if route in ("pickle", "binary"):
        a.save(tmp_path / "fit", format=route)
        a = ChebyshevApproximation.load(tmp_path / "fit")
    for offset in (0, 0.125, 0.5, 0.87, 1):
        x = EPOCH + offset
        expected = math.exp(-1.5 * (x - EPOCH))
        assert a.eval([x], [0]) == pytest.approx(expected, abs=1e-13)
        assert a.eval([x], [2]) == pytest.approx(2.25 * expected, abs=2e-10)


def test_extruded_timestamp_weights_annihilate_linear_polynomial():
    a = ChebyshevApproximation(lambda p, _: p[0], 1, [[0, 1]], [3])
    a.build(verbose=False)
    b = a.extrude((1, (EPOCH, EPOCH + 1), 16))
    weights = b.weights[1]
    moment = weights @ (b.nodes[1] - EPOCH)
    assert abs(moment) <= 1e-13 * np.sum(np.abs(weights))


@pytest.mark.parametrize("scale", [1e-18, 1e-14, 1.0])
def test_tt_svd_preserves_scaled_polynomial(scale):
    t = ChebyshevTT(lambda p, _: scale * (1 + p[0] * p[1]), 2, [[-1, 1]] * 2, [6, 6])
    t.build(method="svd", verbose=False)
    assert t.eval([0.5, -0.5]) / scale == pytest.approx(0.75, abs=1e-12)


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits")
@pytest.mark.parametrize("mode", [0o444, 0o664])
def test_binary_save_respects_existing_permissions(tmp_path, mode):
    path = tmp_path / "fit.pcb"
    path.write_bytes(b"old")
    path.chmod(mode)
    a = ChebyshevApproximation(lambda p, _: p[0], 1, [[0, 1]], [3])
    a.build(verbose=False)
    if mode == 0o444:
        with pytest.raises(PermissionError):
            a.save(path, format="binary")
        assert path.read_bytes() == b"old"
    else:
        a.save(path, format="binary")
    assert stat.S_IMODE(path.stat().st_mode) == mode


@pytest.mark.parametrize("lo, hi", [(0, 1e-6), (-1e8, 1e8)])
def test_scaled_weights_keep_high_order_grids_finite(lo, hi):
    a = ChebyshevApproximation(
        lambda p, _: math.exp((p[0] - lo) / (hi - lo)), 1, [[lo, hi]], [150]
    )
    a.build(verbose=False)
    assert np.all(np.isfinite(a.weights[0]) & (a.weights[0] != 0))
    assert a.eval([lo + (hi - lo) / 4], [0]) == pytest.approx(math.exp(0.25), abs=1e-12)


def test_tensor_train_slice_uses_stored_timestamp_grid():
    t = ChebyshevTT(
        lambda p, _: math.exp(-1.5 * (p[0] - EPOCH)) + p[1],
        2,
        [[EPOCH, EPOCH + 1], [-1, 1]],
        [16, 4],
    )
    t.build(method="svd", verbose=False)
    assert t.slice((0, EPOCH)).eval([0.25]) == pytest.approx(1.25, abs=1e-12)
