# Cross-Language `.pcb` Readers

The repository has **reference readers** for PyChebyshev's `.pcb` format in Rust and Julia.

## Available readers

- **Rust** (`readers/rust/`) — `pcb_reader` crate
- **Julia** (`readers/julia/`) — `PCBReader.jl` package

Both parse the same `.pcb` files; both return a struct with the
deserialized interpolant data (tensor values, domain bounds, n_nodes per
dimension). Neither implements *evaluation* — that's left to the consumer
using the spec.

## Format spec

See [Binary Format](binary-format.md). The format is stable; pre-v0.20
`.pcb` files load unchanged.

## Use cases

- **Pricing without Python** — load a model in a Rust system and evaluate it with your own code
- **Scientific computing** — consume PyChebyshev models in Julia
  ecosystems (DifferentialEquations.jl, etc.)
- **Model versioning** — `.pcb` decouples model storage from runtime language,
  enabling polyglot toolchains

## Rust example

```rust
use pcb_reader::{read_pcb, PcbInterpolant};

let interp = read_pcb("model.pcb").expect("read failed");
match interp {
    PcbInterpolant::Approximation(a) => {
        println!("dims={} n_nodes={:?}", a.num_dimensions, a.n_nodes);
        println!("first value={}", a.tensor_values[0]);
    }
    PcbInterpolant::Spline(s) => {
        println!("dims={} pieces={}", s.num_dimensions, s.pieces.len());
    }
}
```

## Julia example

```julia
using PCBReader

interp = read_pcb("model.pcb")
if interp isa PCBReader.Approximation
    println("$(interp.num_dimensions) dimensions, $(prod(interp.n_nodes)) grid points")
elseif interp isa PCBReader.Spline
    println("$(interp.num_dimensions) dimensions, $(length(interp.pieces)) pieces")
end
```

Evaluate using your own BLAS.jl backend or spectral methods in the Julia
ecosystem. The `.pcb` format stores only `tensor_values` (not pre-computed
barycentric weights), so you compute the weights from the node positions.


## Building & testing readers

### Rust

```bash
cd readers/rust/
cargo build --release
cargo test
```

### Julia

```julia
# In Julia REPL
] dev readers/julia/
# Precompile and run tests
] test PCBReader
```

## Shared test fixtures

The readers are tested against golden `.pcb` files in `tests/fixtures/`. The Python tests
read `approx_2d_axes.pcb` with the C example too; the Rust and Julia tests do not use it yet:

```
tests/fixtures/
  ├── approx_2d_simple.pcb  # 2-D ChebyshevApproximation
  ├── approx_2d_axes.pcb    # 2-D, axes with different node counts and domains
  ├── approx_5d_bs.pcb      # 5-D ChebyshevApproximation (Black-Scholes)
  └── spline_1d_kink.pcb    # 1-D ChebyshevSpline with kink
```

Regenerate golden fixtures to test compatibility across reader versions:

```bash
uv run python scripts/generate_test_fixtures.py
```

## Reader specifications

### Rust `pcb_reader`

- **Parsing** — stdlib `std::io::Read` + `byteorder`
- **Validation** — header magic, version, dimension bounds, tensor shape
- **Output** — `PcbInterpolant`, either an `Approximation` or a `Spline`
- **Errors** — `Result<_, PcbError>`
- **Deps** — `byteorder` only (no numpy, scipy, or heavy deps)

### Julia `PCBReader.jl`

- **Parsing** — stdlib `read()` and `Base.open()`
- **Validation** — magic number, version, shape consistency
- **Output** — an `Approximation` or a `Spline`
- **Errors** — `PcbError`
- **Deps** — stdlib only

## Comparison with Python

The Python reader (`pychebyshev._binary`) does validation + full `.pcb` round-trip
(save/load). The Rust and Julia readers only load files. They accept format major version 1.

## Typical integration pattern

Save the model in the binary format. The default is pickle, which the readers reject:

```python
from pychebyshev import ChebyshevApproximation

def f(x, _):
    return x[0] * x[1]

cheb = ChebyshevApproximation(f, 2, [[-1, 1], [-1, 1]], [10, 10])
cheb.build()
cheb.save("model.pcb", format="binary")
```

Then load it as shown in the Rust and Julia examples above, and evaluate it with your own code.

## See Also

- [Binary Format](binary-format.md) — `.pcb` specification and Python round-trip
- [Saving & Loading](serialization.md) — Python save/load workflow

## References

- PyChebyshev GitHub: [readers/](https://github.com/0xC000005/PyChebyshev/tree/main/readers)
- `.pcb` format spec: `docs/user-guide/binary-format.md`
