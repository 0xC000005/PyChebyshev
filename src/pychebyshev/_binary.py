"""Portable .pcb binary serialization format (v0.14).

This is a private module. Public access is via
``ChebyshevApproximation.save/load`` and ``ChebyshevSpline.save/load`` with
``format='binary'``.

The full format specification lives at
``docs/user-guide/binary-format.md``.

The layout uses fixed little-endian byte order, ``f64`` for all floats,
``uint32`` for all integers, and length-prefixed sections. No padding.

Reading uses ``numpy.frombuffer`` to map raw bytes to ``ndarray`` without
copying when possible. Writing uses ``ndarray.tobytes()`` after asserting
dtype and C-contiguity.
"""

from __future__ import annotations

import os
import pickle
import secrets
import stat
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np

# --- Format constants ----------------------------------------------------

MAGIC = b"PCB\x00"
MAJOR = 1
MINOR = 0
CLASS_TAG_APPROX = 1
CLASS_TAG_SPLINE = 2

_HEADER_SIZE = 12  # 4 magic + 1 major + 1 minor + 2 class_tag + 4 reserved


# --- Public header utility -----------------------------------------------


def peek_format_version(filename: str) -> int:
    """Read the .pcb file header and return the major format version.

    Does not deserialize the body. Useful for forward-compat tooling and
    cross-language readers that want to negotiate format support before
    committing to a full read.

    Parameters
    ----------
    filename : str
        Path to a .pcb file.

    Returns
    -------
    int
        The major format version (currently 1).

    Raises
    ------
    ValueError
        If the file's first 4 bytes do not match the .pcb magic
        ``b"PCB\\x00"``, or if the file is shorter than the 12-byte header.
    FileNotFoundError
        If the file does not exist.
    IOError
        If the file cannot be opened.
    """
    with open(filename, "rb") as f:
        header = f.read(_HEADER_SIZE)
    if len(header) < _HEADER_SIZE:
        raise ValueError(
            f"file {filename!r} is shorter than the {_HEADER_SIZE}-byte "
            f".pcb header"
        )
    if header[:4] != MAGIC:
        raise ValueError(
            f"file {filename!r} is not a .pcb file (magic mismatch: "
            f"got {header[:4]!r}, expected {MAGIC!r})"
        )
    return int(header[4])


# --- Low-level helpers ---------------------------------------------------


def _write_u32(f: BinaryIO, n: int) -> None:
    """Write a little-endian uint32."""
    f.write(struct.pack("<I", n))


def _read_u32(f: BinaryIO) -> int:
    """Read a little-endian uint32. Raises ValueError on EOF."""
    raw = f.read(4)
    if len(raw) != 4:
        raise ValueError("unexpected EOF reading uint32")
    return struct.unpack("<I", raw)[0]


def _write_u32_array(f: BinaryIO, arr) -> None:
    """Write a 1-D array as little-endian uint32 values.

    Raises TypeError if the array's dtype is not uint32 — silent dtype
    coercion would mask call-site bugs (e.g. an int64 array of node
    counts being truncated). Same policy as :func:`_write_f64_array`.
    """
    a = np.asarray(arr)
    if a.dtype != np.uint32:
        raise TypeError(
            f"binary format requires uint32 arrays, got dtype={a.dtype}"
        )
    a = np.ascontiguousarray(a, dtype="<u4")
    f.write(a.tobytes())


def _read_u32_array(f: BinaryIO, count: int) -> np.ndarray:
    """Read ``count`` little-endian uint32 values into a 1-D ndarray."""
    nbytes = count * 4
    raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError(
            f"unexpected EOF reading uint32 array (wanted {nbytes} bytes, "
            f"got {len(raw)})"
        )
    return np.frombuffer(raw, dtype="<u4").astype(np.uint32, copy=True)


def _write_f64_array(f: BinaryIO, arr) -> None:
    """Write a numeric array as little-endian f64 values, C-contiguous.

    Raises TypeError if the array's dtype is not f64. We do not silently
    upcast f32 -> f64 because the format spec is fixed at f64 and a
    silent cast would mask shape/dtype bugs at the call site.
    """
    a = np.asarray(arr)
    if a.dtype != np.float64:
        raise TypeError(
            f"binary format requires float64 arrays, got dtype={a.dtype}"
        )
    if not np.isfinite(a).all():
        raise ValueError("Binary values must be finite")
    a = np.ascontiguousarray(a, dtype="<f8")
    f.write(a.tobytes())


def _read_f64_array(f: BinaryIO, count: int) -> np.ndarray:
    """Read ``count`` little-endian f64 values into a 1-D ndarray (copy)."""
    nbytes = count * 8
    raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError(
            f"unexpected EOF reading f64 array (wanted {nbytes} bytes, "
            f"got {len(raw)})"
        )
    return np.frombuffer(raw, dtype="<f8").astype(np.float64, copy=True)


# --- Header --------------------------------------------------------------


def _write_header(f: BinaryIO, class_tag: int) -> None:
    """Write the 12-byte header."""
    f.write(MAGIC)
    f.write(struct.pack("<BB", MAJOR, MINOR))
    f.write(struct.pack("<H", class_tag))
    f.write(b"\x00\x00\x00\x00")  # reserved


def _read_header(f: BinaryIO) -> int:
    """Read and validate the header. Returns the class tag."""
    raw = f.read(_HEADER_SIZE)
    if len(raw) != _HEADER_SIZE:
        raise ValueError(
            f"unexpected EOF reading header (wanted {_HEADER_SIZE} bytes, "
            f"got {len(raw)})"
        )
    if raw[:4] != MAGIC:
        raise ValueError("not a PyChebyshev binary file (bad magic)")
    major, minor = struct.unpack("<BB", raw[4:6])
    if major != MAJOR:
        raise ValueError(
            f"unsupported .pcb major version {major} "
            f"(this build reads major {MAJOR})"
        )
    class_tag = struct.unpack("<H", raw[6:8])[0]
    reserved = raw[8:12]
    if reserved != b"\x00\x00\x00\x00":
        raise ValueError("reserved header bytes nonzero — file may be corrupt")
    return class_tag


# --- Format detection ----------------------------------------------------


def detect_format(path) -> str:
    """Return ``'binary'`` if the file starts with ``MAGIC``, else ``'pickle'``.

    Files shorter than 4 bytes are reported as ``'pickle'`` — the pickle
    loader will then raise its own clear error.
    """
    p = os.fspath(path)
    with open(p, "rb") as f:
        head = f.read(4)
    if head == MAGIC:
        return "binary"
    return "pickle"


def write_pickle(stream: BinaryIO, model) -> None:
    pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _new_file_target(path):
    # stat() has already checked for link cycles. Follow dangling final links
    # relative to their containing directory, preserving the raw path.
    while os.path.islink(path):
        path = os.path.join(os.path.dirname(path), os.readlink(path))
    parent, name = os.path.split(path)
    if name in ("", ".", "..") or not os.path.isdir(parent or "."):
        raise FileNotFoundError(path)
    return Path(parent or ".").resolve(strict=True) / name


def write_atomically(path, writer, model):
    """Close a complete sibling file before replacing the destination."""
    # Let the OS validate the raw path before any normalization can erase
    # a trailing separator or a missing directory followed by "..".
    try:
        info = os.stat(path)
    except FileNotFoundError:
        # Only the final filename may be missing, including behind a link.
        target = _new_file_target(os.fspath(path))
        mode = None
    else:
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"Expected a regular file: {path}")
        target = Path(path).resolve(strict=True)
        mode = stat.S_IMODE(info.st_mode) & 0o777
        if not mode & 0o222 or not os.access(target, os.W_OK):
            raise PermissionError(f"Read-only destination: {target}")
    temp = target.with_name(f".{secrets.token_hex(12)}.tmp")
    # Exclusive creation applies the process umask just like an ordinary save.
    stream = os.fdopen(
        os.open(
            temp,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600 if mode is not None else 0o666,
        ),
        "wb",
    )
    try:
        with stream:
            writer(stream, model)
        if mode is not None:
            temp.chmod(mode)
        temp.replace(target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


# --- ChebyshevApproximation ---------------------------------------------


def write_approx(f: BinaryIO, cheb) -> None:
    """Write a built ``ChebyshevApproximation`` to a binary stream.

    Raises RuntimeError if the interpolant has not been built.
    Raises NotImplementedError if ``additional_data`` is set (use pickle instead).
    """
    if getattr(cheb, "additional_data", None) is not None:
        raise NotImplementedError(
            "binary format cannot store additional_data; "
            "pass format='pickle' or set additional_data=None before saving"
        )
    if cheb.tensor_values is None:
        raise RuntimeError("Cannot save an unbuilt ChebyshevApproximation")

    _write_header(f, CLASS_TAG_APPROX)

    d = int(cheb.num_dimensions)
    _write_u32(f, d)

    domain_lo = np.array([cheb.domain[i][0] for i in range(d)], dtype=np.float64)
    domain_hi = np.array([cheb.domain[i][1] for i in range(d)], dtype=np.float64)
    _write_f64_array(f, domain_lo)
    _write_f64_array(f, domain_hi)

    n_nodes = np.array(cheb.n_nodes, dtype=np.uint32)
    _write_u32_array(f, n_nodes)

    if cheb.tensor_values.shape != tuple(cheb.n_nodes):
        raise ValueError("Tensor shape does not match n_nodes")
    tensor_values = np.ascontiguousarray(cheb.tensor_values, dtype=np.float64)
    _write_f64_array(f, tensor_values.ravel(order="C"))


def read_approx(f: BinaryIO):
    """Read a ``ChebyshevApproximation`` from a binary stream.

    Reconstructs the object via ``ChebyshevApproximation.from_values`` so
    weights, differentiation matrices, and the eval cache are recomputed
    consistently with every other code path.
    """
    from pychebyshev import ChebyshevApproximation

    tag = _read_header(f)
    if tag != CLASS_TAG_APPROX:
        raise ValueError(
            f"file contains class_tag {tag}, expected "
            f"{CLASS_TAG_APPROX} (ChebyshevApproximation)"
        )

    d = _read_u32(f)
    if d < 1:
        raise ValueError(f"num_dimensions must be >= 1, got {d}")

    domain_lo = _read_f64_array(f, count=d)
    domain_hi = _read_f64_array(f, count=d)
    domain = [[float(domain_lo[i]), float(domain_hi[i])] for i in range(d)]
    for i, (lo, hi) in enumerate(domain):
        if lo >= hi:
            raise ValueError(
                f"domain[{i}]: lo ({lo}) must be < hi ({hi})"
            )

    n_nodes_arr = _read_u32_array(f, count=d)
    n_nodes = [int(n) for n in n_nodes_arr]
    for i, n in enumerate(n_nodes):
        if n < 1:
            raise ValueError(f"n_nodes[{i}] must be >= 1, got {n}")

    total = int(np.prod(n_nodes))
    flat_vals = _read_f64_array(f, count=total)
    tensor_values = flat_vals.reshape(tuple(n_nodes), order="C")

    return ChebyshevApproximation.from_values(
        tensor_values=tensor_values,
        num_dimensions=d,
        domain=domain,
        n_nodes=n_nodes,
    )


# --- ChebyshevSpline -----------------------------------------------------


def write_spline(f: BinaryIO, spline) -> None:
    """Write a built ``ChebyshevSpline`` to a binary stream.

    Raises RuntimeError if the spline has not been built.
    Raises NotImplementedError if the spline uses nested per-piece n_nodes
    (the binary format requires shared n_nodes across pieces).
    """
    if any(p is None for p in spline._pieces):
        raise RuntimeError("Cannot save an unbuilt ChebyshevSpline")

    if getattr(spline, "additional_data", None) is not None:
        raise NotImplementedError(
            "binary format cannot store additional_data; "
            "pass format='pickle' or set additional_data=None before saving"
        )

    from pychebyshev.spline import _is_nested_n_nodes
    if _is_nested_n_nodes(spline.n_nodes):
        raise NotImplementedError(
            "binary format requires flat n_nodes (shared across pieces); "
            "use format='pickle' for nested-n_nodes splines"
        )

    _write_header(f, CLASS_TAG_SPLINE)

    d = int(spline.num_dimensions)
    _write_u32(f, d)

    domain_lo = np.array([spline.domain[i][0] for i in range(d)], dtype=np.float64)
    domain_hi = np.array([spline.domain[i][1] for i in range(d)], dtype=np.float64)
    _write_f64_array(f, domain_lo)
    _write_f64_array(f, domain_hi)

    n_nodes = np.array(spline.n_nodes, dtype=np.uint32)
    _write_u32_array(f, n_nodes)

    num_knots = np.array(
        [len(spline.knots[i]) for i in range(d)], dtype=np.uint32
    )
    _write_u32_array(f, num_knots)

    knots_concat_parts = []
    for i in range(d):
        if len(spline.knots[i]) > 0:
            knots_concat_parts.append(
                np.asarray(spline.knots[i], dtype=np.float64)
            )
    if knots_concat_parts:
        _write_f64_array(f, np.concatenate(knots_concat_parts))

    num_pieces = len(spline._pieces)
    _write_u32(f, num_pieces)

    for piece in spline._pieces:
        if piece.tensor_values.shape != tuple(spline.n_nodes):
            raise ValueError("Piece tensor shape does not match n_nodes")
        flat = np.ascontiguousarray(
            piece.tensor_values, dtype=np.float64
        ).ravel(order="C")
        _write_f64_array(f, flat)


def read_spline(f: BinaryIO):
    """Read a ``ChebyshevSpline`` from a binary stream.

    Reconstructs via ``ChebyshevSpline.from_values``.
    """
    from pychebyshev import ChebyshevSpline

    tag = _read_header(f)
    if tag != CLASS_TAG_SPLINE:
        raise ValueError(
            f"file contains class_tag {tag}, expected "
            f"{CLASS_TAG_SPLINE} (ChebyshevSpline)"
        )

    d = _read_u32(f)
    if d < 1:
        raise ValueError(f"num_dimensions must be >= 1, got {d}")

    domain_lo = _read_f64_array(f, count=d)
    domain_hi = _read_f64_array(f, count=d)
    domain = [[float(domain_lo[i]), float(domain_hi[i])] for i in range(d)]
    for i, (lo, hi) in enumerate(domain):
        if lo >= hi:
            raise ValueError(f"domain[{i}]: lo ({lo}) must be < hi ({hi})")

    n_nodes_arr = _read_u32_array(f, count=d)
    n_nodes = [int(n) for n in n_nodes_arr]
    for i, n in enumerate(n_nodes):
        if n < 1:
            raise ValueError(f"n_nodes[{i}] must be >= 1, got {n}")

    num_knots_arr = _read_u32_array(f, count=d)
    num_knots = [int(k) for k in num_knots_arr]
    total_knot_floats = sum(num_knots)
    if total_knot_floats > 0:
        flat_knots = _read_f64_array(f, count=total_knot_floats)
    else:
        flat_knots = np.array([], dtype=np.float64)
    knots: list[list[float]] = []
    offset = 0
    for i in range(d):
        k = num_knots[i]
        knots_i = [float(x) for x in flat_knots[offset : offset + k]]
        offset += k
        if k > 1 and any(
            knots_i[j] >= knots_i[j + 1] for j in range(k - 1)
        ):
            raise ValueError(f"knots in dim {i} not strictly ascending")
        knots.append(knots_i)

    num_pieces = _read_u32(f)
    expected_pieces = 1
    for k in num_knots:
        expected_pieces *= k + 1
    if num_pieces != expected_pieces:
        raise ValueError(
            f"num_pieces={num_pieces} does not match prod(num_knots+1)"
            f"={expected_pieces}"
        )

    per_piece_floats = int(np.prod(n_nodes))
    piece_values = []
    for _ in range(num_pieces):
        flat = _read_f64_array(f, count=per_piece_floats)
        piece_values.append(flat.reshape(tuple(n_nodes), order="C"))

    return ChebyshevSpline.from_values(
        piece_values=piece_values,
        num_dimensions=d,
        domain=domain,
        n_nodes=n_nodes,
        knots=knots,
    )
