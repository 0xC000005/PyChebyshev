---
title: Binary file format
description: The layout of a .pcb file, byte by byte, with two worked examples and advice for writing a reader in another language.
---

# Binary file format

The `.pcb` format lets C and other languages read a model without Python.

A file holds a fixed header, a few counts, and raw little-endian `f64` arrays. The C reader in
[`examples/binary_reader/`](https://github.com/0xC000005/PyChebyshev/tree/main/examples/binary_reader) has about
250 lines and reads `ChebyshevApproximation` files only. The C# page
[lists the byte offsets](https://0xc000005.github.io/ChebyshevSharp/docs/binary-format.html) of the two examples below.
To choose between this format and pickle, see
[Save and load](serialization.md#formats).

## Which models can be saved { #which-models-can-be-saved }

- `ChebyshevApproximation`: all.
- `ChebyshevSpline`: every piece must have the same node counts, given as one number per dimension or chosen
  automatically. Nested counts cannot be saved, even when they are equal. The C# version also refuses
  automatic counts.
- `ChebyshevSlider` and `ChebyshevTT`: pickle only.

`.pcb` saves reject non-finite values.

## Format specification (v1)

All multi-byte fields are **little-endian**. Numeric arrays are raw `f64`
blobs in C-order.

### Header (12 bytes)

```
offset  size  field
0       4     magic           = b"PCB\x00"
4       1     major_version   = 1
5       1     minor_version   = 0
6       2     class_tag       1 = ChebyshevApproximation, 2 = ChebyshevSpline
8       4     reserved        = 0x00000000
```

### `ChebyshevApproximation` body (`class_tag = 1`)

```
uint32     num_dimensions                            d
f64[d]     domain_lo                                 [a_0, ..., a_{d-1}]
f64[d]     domain_hi                                 [b_0, ..., b_{d-1}]
uint32[d]  n_nodes                                   [n_0, ..., n_{d-1}]
f64[prod(n_nodes)]  tensor_values                    C-order
```

`barycentric_weights` and `diff_matrices` are **not** stored; they are
recomputed from `(domain, n_nodes)` on load (they are pure functions of
those primitives).

`tensor_values` are the function values at the first-kind Chebyshev nodes in
**ascending** order. Axis $i$ has these nodes, for $j = 0, \dots, n_i - 1$:

$$
x_j = \frac{a_i + b_i}{2} - \frac{b_i - a_i}{2} \cos\left(\frac{(2j + 1)\pi}{2 n_i}\right)
$$

The usual formula, with a plus sign, runs from high to low. A reader that uses it
mirrors every axis without any error.

Valid files have $d \ge 1$, finite bounds with $a_i < b_i$, $n_i \ge 1$ and
finite values.

### `ChebyshevSpline` body (`class_tag = 2`)

```
uint32     num_dimensions                            d
f64[d]     domain_lo
f64[d]     domain_hi
uint32[d]  n_nodes                                   shared across pieces
uint32[d]  num_knots_per_dim                         [k_0, ..., k_{d-1}]
f64[k_0 + ... + k_{d-1}]   knots_concatenated        flat, dim-by-dim
uint32     num_pieces                                P = prod(k_i + 1)

# P piece blocks, in C-order over the piece grid:
for p in 0..P-1:
    f64[prod(n_nodes)]     tensor_values_p           C-order
```

The knots of one dimension are finite, strictly ascending and strictly inside
`(a_i, b_i)`. Together with the two bounds they split axis `i` into `k_i + 1`
intervals, numbered from low to high. A piece covers one interval per axis and has
its own ascending nodes, computed from the bounds of those intervals. The last
axis varies fastest in the piece order. PyChebyshev evaluates a point on a knot
with the piece on its right.

### Versioning policy

- New required fields raise the **major** version. v1 readers reject `major != 1`.
- New optional fields at the end raise the **minor** version. v1 readers ignore unknown
  data at the end.
- Reserved header bytes MUST be zero in v1.

## Worked example: `f(x,y) = x + y`

Python side:

```python
from pychebyshev import ChebyshevApproximation

cheb = ChebyshevApproximation(
    function=lambda pt: pt[0] + pt[1],
    domain=[(-1.0, 1.0), (-1.0, 1.0)],
    n_nodes=[3, 3],
).build()
cheb.save("xy.pcb", format='binary')
```

The resulting file is exactly **128 bytes**:

```
12  header
 4  num_dimensions = 2
16  domain_lo  = [-1.0, -1.0]
16  domain_hi  = [ 1.0,  1.0]
 8  n_nodes    = [3, 3]
72  tensor_values (3 × 3 f64)
```

C reader:

```bash
cd examples/binary_reader
make
./reader ../../xy.pcb 0.3 0.4
# 0.69999999999999996
```

Python prints fewer digits:

```python
cheb.eval([0.3, 0.4])  # 0.7
```

Both strings stand for the same `float64` here. At other points the two
can differ in the last digits, because they round in a different order.

### Spline worked example: `|x|` on `[-1, 1]`

```python
from pychebyshev import ChebyshevSpline

s = ChebyshevSpline(
    function=lambda pt: abs(pt[0]),
    domain=[(-1.0, 1.0)],
    n_nodes=[3],
    knots=[[0.0]],
).build()
s.save("abs.pcb", format='binary')
```

The resulting file is exactly **100 bytes**:

```
12  header
 4  num_dimensions = 1
 8  domain_lo  = [-1.0]
 8  domain_hi  = [ 1.0]
 4  n_nodes    = [3]
 4  num_knots  = [1]
 8  knots      = [0.0]
 4  num_pieces = 2
48  piece tensor values (2 pieces × 3 × f64)
```

Two pieces because one knot at `0.0` splits the domain `[-1, 1]` into `[-1, 0]`
and `[0, 1]`. Each piece carries its own 3-node Chebyshev grid.

## Writing a reader in another language

1. Read 4 bytes; verify equal to `b"PCB\x00"`.
2. Read major/minor version; reject unknown major.
3. Read class tag; dispatch.
4. For class 1: read `uint32 d`, then `d × f64` for `lo`, `d × f64` for `hi`,
   `d × uint32` for `n_nodes`, then `prod(n_nodes) × f64` for tensor values.
   Check `prod(n_nodes)` against the bytes left in the file before you allocate.
5. To evaluate, generate the ascending Chebyshev nodes per dim, compute
   barycentric weights from node positions, evaluate by dim-by-dim collapse.
   Multiply each node difference by `4 / (b - a)` in the weights. The factor
   cancels, and the products stay in range on any domain.

`examples/binary_reader/reader.c` is the reference. It uses only the standard C library and `libm`.

## What the format does not store

| Field | After loading |
|---|---|
| `function` | `None`, as with pickle |
| Weights and differentiation matrices | Calculated again |
| `error_estimate()` | Calculated again when you ask for it |
| `build_time`, `n_evaluations` | Zero |
| `max_derivative_order` | 2. Set it again if you need higher orders |
| `descriptor` | Empty |
| Derivative IDs | None |

Pickle keeps all of these except the function, or calculates them again.

## Security

Load only files you trust. `load()` looks at the contents, not the file name: a file without the
binary header is loaded with pickle, which can run code. So a file named `model.pcb` is not safe
just because of its name.
