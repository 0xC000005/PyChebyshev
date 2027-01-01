"""Reference cases for approximation, arithmetic and persistence."""

import math
import os
import stat

import numpy as np
import pytest

from pychebyshev import (
    ChebyshevApproximation,
    ChebyshevSlider,
    ChebyshevSpline,
    ChebyshevTT,
)


def t3(x):
    return x * (4 * x * x - 3)


def test_capped_grid_checks_off_node_values():
    # T3 vanishes at all three roots, but T3(1) = 1.
    a = ChebyshevApproximation(
        lambda p, _: t3(p[0]), 1, [[-1, 1]], error_threshold=1e-8, max_n=3
    )
    with pytest.warns(RuntimeWarning, match="max_n"):
        a.build(verbose=False)
    assert a.error_estimate() >= 0.99


@pytest.mark.parametrize("dim", [1, 2])
def test_hidden_modes_refine_without_repeating_evaluations(dim):
    seen = []

    def f(p, _):
        seen.append(tuple(p))
        return math.prod(t3(x) for x in p)

    a = ChebyshevApproximation(f, dim, [[-1, 1]] * dim, error_threshold=1e-8, max_n=12)
    a.build(verbose=False)
    assert a.eval([1.0] * dim, [0] * dim) == pytest.approx(1, abs=1e-10)
    assert len(seen) == a.n_evaluations
    if dim == 1:
        assert len(set(seen)) == len(seen)


def test_mixed_grid_rejects_invalid_count():
    with pytest.raises(ValueError):
        ChebyshevApproximation(
            lambda p, _: 0, 2, [[-1, 1]] * 2, [0, None], error_threshold=1e-4
        )


def test_weak_rank_two_mode_survives_tight_tolerance():
    # The signed corner contrast cancels the large constant exactly in real arithmetic.
    t = ChebyshevTT(
        lambda x, _: 1 + 8e-13 * x[0] * x[1],
        2,
        [[-1, 1]] * 2,
        [6, 6],
        max_rank=2,
        tolerance=1e-14,
    )
    t.build(seed=2, verbose=False)
    assert t.eval([1, 1]) - t.eval([1, -1]) == pytest.approx(1.6e-12, abs=2e-14)
    assert t.cross_diagnostics.stop_reason == "tolerance"


def test_reordered_metadata_and_rank():
    data = object()

    def model(r):
        t = ChebyshevTT(
            lambda x, _: sum(x),
            2,
            [[-1, 1]] * 2,
            [5, 5],
            max_rank=r,
            additional_data=data,
            max_derivative_order=1,
        )
        t.set_descriptor("sum")
        t.build(method="svd", verbose=False)
        return t.reorder([1, 0])

    a, b = model(2), model(5)
    for result in (a * 2, a + b, a - b, a.extrude((1, [0, 1], 3)), a.slice((0, 0.2))):
        assert result.get_descriptor() == "sum"
        assert result.additional_data is data
        assert result.max_derivative_order == 1
    assert (a + b).max_rank == (a - b).max_rank == 5
    for args in [
        (3, [0, 1], 3),
        (-1, [0, 1], 3),
        (0, [0, 1], 1),
        (0, [0, math.nan], 3),
    ]:
        with pytest.raises(ValueError):
            a.extrude(args)


@pytest.mark.parametrize(
    "kind", [ChebyshevApproximation, ChebyshevTT, ChebyshevSlider, ChebyshevSpline]
)
def test_domain_arithmetic(kind):
    def build(lo, hi):
        opts = {
            ChebyshevSpline: {"knots": [[], []]},
            ChebyshevSlider: {"partition": [[0], [1]], "pivot_point": [150.0, 0.5]},
        }
        a = kind(
            lambda x, _: sum(x), 2, [[lo, hi], [0, 1]], [4, 4], **opts.get(kind, {})
        )
        a.build(verbose=False, **({"method": "svd"} if kind is ChebyshevTT else {}))
        return a

    a = build(100, 200)
    assert a + build(100, math.nextafter(200, math.inf))
    with pytest.raises(ValueError, match="[Dd]omain"):
        _ = a + build(100, 200.001)


@pytest.mark.parametrize("spline", [False, True])
def test_failed_binary_save_preserves_previous_file(tmp_path, spline):
    args = (lambda p, _: p[0], 1, [[-1, 1]], [5])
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


def test_rectangular_factorization_reconstructs_polynomial(monkeypatch):
    original = np.linalg.svd

    def checked(a, *args, **kwargs):
        u, s, v = original(a, *args, **kwargs)
        assert u.shape[1] == v.shape[0] == len(s)
        return u, s, v

    monkeypatch.setattr(np.linalg, "svd", checked)
    n = [4, 8, 16]
    x, y, z = np.meshgrid(
        *(np.cos(np.pi * (np.arange(k) + 0.5) / k)[::-1] for k in n), indexing="ij"
    )
    t = ChebyshevTT.from_values(x + y * z, 3, [[-1, 1]] * 3, n, max_rank=3)
    assert t.eval([0.3, -0.2, 0.4]) == pytest.approx(0.22, abs=1e-12)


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


def test_adaptive_spline_counts_all_calls():
    calls = 0

    def f(x, _):
        nonlocal calls
        calls += 1
        return x[0]

    spline = ChebyshevSpline(f, 1, [[-1, 1]], [None], knots=[[0]], error_threshold=1e-6)
    spline.build(verbose=False)
    assert spline.total_build_evals == calls


def test_nonfinite_probe_does_not_leave_a_finished_fit():
    calls = 0

    def f(p, _):
        nonlocal calls
        calls += 1
        return p[0] if calls <= 3 else math.nan

    a = ChebyshevApproximation(f, 1, [[-1, 1]], error_threshold=1e-6)
    with pytest.raises(ValueError, match="finite"):
        a.build(verbose=False)
    assert not a.is_construction_finished()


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
            lambda p, _: sum(p),
            2,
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
    def f(p, _):
        assert all(0 < x < 1 for x in p)
        return sum(p)

    a = ChebyshevApproximation(
        f, dim, [[0, 1]] * dim, error_threshold=1e-6, max_n=3 if dim == 1 else 12
    )
    a.build(verbose=False)
    assert a.eval([0.25] * dim, [0] * dim) == pytest.approx(0.25 * dim)


@pytest.mark.skipif(os.name == "nt", reason="Creating links can require elevation")
@pytest.mark.parametrize("existing", [False, True])
def test_binary_save_follows_relative_link(tmp_path, existing):
    target = tmp_path / "models" / "fit.pcb"
    target.parent.mkdir()
    if existing:
        target.write_bytes(b"old")
    link = tmp_path / "alias.pcb"
    link.symlink_to("models/fit.pcb")
    a = ChebyshevApproximation(lambda p, _: p[0], 1, [[0, 1]], [4])
    a.build(verbose=False)
    a.save(link, format="binary")
    assert link.is_symlink()
    assert ChebyshevApproximation.load(target).eval([0.25], [0]) == pytest.approx(0.25)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_binary_save_respects_creation_mask_and_existing_mode(tmp_path):
    a = ChebyshevApproximation(lambda p, _: p[0], 1, [[0, 1]], [4])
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

    a = ChebyshevApproximation(lambda p, _: p[0], 1, [[0, 1]], [4])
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


@pytest.mark.parametrize(
    "kind", [ChebyshevApproximation, ChebyshevSpline, ChebyshevSlider, ChebyshevTT]
)
def test_derivative_orders_accept_a_generator(kind):
    opts = {
        ChebyshevSpline: {"knots": [[], []]},
        ChebyshevSlider: {"partition": [[0], [1]], "pivot_point": [0, 0]},
    }
    fit = kind(lambda p, _: p[0] ** 2 + p[1], 2, [[-1, 1]] * 2, [4, 4], **opts.get(kind, {}))
    fit.build(verbose=False)
    evaluate = getattr(fit, "eval_multi", None) or fit.vectorized_eval_multi
    orders = ([0, 0], [1, 0], [2, 0])
    actual = evaluate([0.5, 0.25], (order for order in orders))
    assert actual == pytest.approx([0.5, 1, 2])
