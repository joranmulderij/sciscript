# Custom SciScript Packages

These examples demonstrate how to author custom SciScript packages (`.sci`) and link them into your scripts—both in pure SciScript and backed by compiled native Rust libraries.

## Automatic Package Discovery

When a `.sci` file imports a non-`std` module via `use a.b`, SciScript (both the CLI and LSP) automatically searches relative to the importing file's directory (and workspace root in the LSP) in order:

1. `<dir>/a/b.sci`
2. `<dir>/a/b/b.sci` (package-directory layout, e.g. `use packages.thermo` -> `packages/thermo/thermo.sci`)
3. `<dir>/a/b/mod.sci`

No `--pkg` flag is needed when packages live in the expected path; `--pkg` remains available as an explicit override for external locations or custom module paths (`--pkg my.alias=path/to/pkg.sci`).

## 1. Minimal Rust-Backed Package (`counter/`)

[`counter/`](counter/) is the smallest possible template for binding a Rust object to SciScript:

- [`counter/src/lib.rs`](counter/src/lib.rs): tiny `Counter` struct exporting `counter_new`, `counter_add`, `counter_reset`, `counter_value`, and `counter_free` via `#[unsafe(no_mangle)] pub extern "C"`
- [`counter/counter.sci`](counter/counter.sci): wraps it as an object-oriented `Counter` type (`extern type`, `@get`, `extern "C" fn`, and `impl Counter` with static `Counter.new`)
- [`counter/demo.sci`](counter/demo.sci): short demo creating, incrementing, reading, resetting, and freeing a `Counter`

Try it:

```bash
sciscript run  examples/packages/counter/demo.sci
sciscript test examples/packages/counter/counter.sci
cargo test --manifest-path examples/packages/counter/Cargo.toml
```

---

## 2. Pure SciScript Package (`thermo/`)

[`thermo/thermo.sci`](thermo/thermo.sci) defines an ideal-gas thermodynamics and compressible-flow API using only SciScript:

- `pub const` physical constants with SI units (`R_AIR`, `GAMMA_AIR`, `STD_PRESSURE`, `STD_TEMP`)
- Private helper functions (`isentropic_temp_ratio`)
- Public unit-checked functions (`ideal_gas_density`, `ideal_gas_pressure`, `speed_of_sound`, `mach_number`, `stagnation_temp`, `stagnation_pressure`, `dynamic_pressure`, `carnot_efficiency`) with default & named parameters

Try it:

```bash
# Static type, unit, and shape check
sciscript check examples/packages/thermo/demo.sci

# Run inline unit tests inside thermo.sci
sciscript test examples/packages/thermo/thermo.sci

# Run the public API test suite
sciscript test examples/packages/thermo/thermo_test.sci

# Run natively via Cranelift JIT
sciscript run examples/packages/thermo/demo.sci

# Compile to a standalone native executable
sciscript build examples/packages/thermo/demo.sci -o /tmp/thermo_demo
/tmp/thermo_demo
```

---

## 3. Rust-Backed Scientific Package (`kalman/`)

[`kalman/`](kalman/) shows how to write a native Rust crate compiled into a linkable binary (`staticlib` `.a` and `cdylib` `.dylib`/`.so`) and bind it from SciScript:

- [`kalman/Cargo.toml`](kalman/Cargo.toml) + [`kalman/src/lib.rs`](kalman/src/lib.rs): pure-Rust 1D constant-velocity Kalman filter exporting C-ABI symbols (`#[unsafe(no_mangle)] pub extern "C" fn ...`)
- [`kalman/kalman.sci`](kalman/kalman.sci): SciScript package wrapper defining:
  - an opaque handle (`pub extern type KalmanFilter`)
  - native property getters (`@get("kalman_position")`) and indexed getters (`@index_get("kalman_state_at")`)
  - C-ABI function imports (`extern "C" fn` and `@link_name(...)`)
  - ergonomic `impl KalmanFilter` methods with compile-time SI units (`[m]`, `[m/s]`, `[m^2]`, `[s]`)
- [`kalman/demo.sci`](kalman/demo.sci): tracks a moving vehicle from noisy position measurements
- [`kalman/kalman_test.sci`](kalman/kalman_test.sci): SciScript `@test` suite covering the public `kalman` package API

### Build, Test & Run

`sciscript` automatically discovers compiled native libraries in the package directory (and `target/release` / `target/debug`) and invokes `cargo build --release` when a package's `Cargo.toml` hasn't been built yet or its Rust sources changed—so you can run, test, and build directly with no extra flags:

```bash
# Run via Cranelift JIT (auto-builds & dynamically links libkalman_native.dylib / .so)
sciscript run examples/packages/kalman/demo.sci

# Run the SciScript @test suites (inline unit tests + public API tests)
sciscript test examples/packages/kalman/kalman.sci
sciscript test examples/packages/kalman/kalman_test.sci

# Compile to a standalone native AOT binary (statically links libkalman_native.a)
sciscript build examples/packages/kalman/demo.sci -o /tmp/kalman_demo
/tmp/kalman_demo

# Run the Rust crate's own unit & C-ABI test suite
cargo test --manifest-path examples/packages/kalman/Cargo.toml
```

You can also pre-build manually (`cargo build --manifest-path examples/packages/kalman/Cargo.toml --release`) and pass `--lib <path>` explicitly to override library discovery.
