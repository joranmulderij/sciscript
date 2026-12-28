---
title = "Packages & Native Rust FFI"
eyebrow = "Scientific Computing"
description = "Authoring pure-SciScript packages, wrapping Rust libraries with extern types (@drop, @get, @index_get), and automatic Cargo release builds."
lead = "Extend SciScript cleanly with pure `.sci` libraries or zero-boilerplate native Rust packages linked automatically in both JIT and AOT builds."
---

## Pure-SciScript Packages

Any `.sci` file exporting `pub fn`, `pub const`, `pub struct`, or `pub extern type` items can be imported directly without a manifest file.

When your code contains `use thermo` (or `use a.b`), the compiler searches relative to the entry file:

1. `<dir>/thermo.sci`
2. `<dir>/thermo/thermo.sci`
3. `<dir>/thermo/mod.sci`

For packages located elsewhere, pass `--pkg name=path/to/pkg.sci` on the CLI.

```sci title="examples/packages/thermo/demo.sci"
use thermo
use thermo.{STD_PRESSURE, STD_TEMP}

fn main() {
    let rho = thermo.ideal_gas_density(STD_PRESSURE, 20.0 [degC])
    let a   = thermo.speed_of_sound(STD_TEMP)
    let t0  = thermo.stagnation_temp(STD_TEMP, mach: 2.0)

    print("Air density at 20 C: ${rho:.4f} kg/m^3")
    print("Speed of sound:      ${a:.2f} m/s")
    print("Mach 2 stagnation T: ${t0 in [degC]:.2f} C")
}
```

## Native Rust Packages & Auto-Build

To back a SciScript package with compiled Rust code (for custom numerical kernels, stateful filters, or C/Rust crate bindings):

1. Place a `Cargo.toml` next to `<name>.sci` declaring `crate-type = ["staticlib", "cdylib"]`.
2. Export `#[unsafe(no_mangle)] pub extern "C" fn ...` symbols from `src/lib.rs`.
3. Declare the SciScript interface using `extern "C" fn` and `pub extern type`.

When you run `sciscript run`, `sciscript test`, or `sciscript build`, the compiler driver automatically detects the sibling `Cargo.toml`:

- Runs `cargo build --release` whenever Rust sources are newer than the compiled library.
- In **JIT mode** (`run`/`test`), dynamically loads the `.dylib`/`.so` via `dlopen`/`dlsym`.
- In **AOT mode** (`build`), links the `.a`/`.dylib`/`.so` directly into the output executable.
- You can also pass prebuilt libraries manually with `--lib path/to/libfoo.dylib`.

## FFI Declarations & Attributes

SciScript provides four attributes so opaque C/Rust pointers behave like idiomatic, memory-safe, unit-typed SciScript objects:

| Attribute | Meaning |
| :--- | :--- |
| `@drop("c_free")` | Wraps the raw pointer in a reference-counted `SciExtern` handle so `c_free(ptr)` runs automatically when the last reference drops |
| `@get("c_getter")` | Exposes a zero-argument C getter as a typed property (`obj.field`) — including SI unit types like `float[m]` |
| `@index_get("c_idx")` | Exposes an indexed C getter (`obj.state[i]`) |
| `@link_name("c_sym")` | Binds an `extern "C" fn` to a different C symbol name |

### Example: Stateful Rust Package (`examples/packages/counter`)

```toml title="examples/packages/counter/Cargo.toml"
[workspace]

[package]
name = "counter_native"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["staticlib", "cdylib"]
```

```rust title="examples/packages/counter/src/lib.rs"
#[repr(C)]
pub struct Counter { value: i64 }

#[unsafe(no_mangle)]
pub extern "C" fn counter_new(start: i64) -> *mut Counter {
    Box::into_raw(Box::new(Counter { value: start }))
}

#[unsafe(no_mangle)]
pub extern "C" fn counter_add(c: *mut Counter, by: i64) -> i64 {
    unsafe { (*c).value += by; (*c).value }
}

#[unsafe(no_mangle)]
pub extern "C" fn counter_value(c: *const Counter) -> i64 {
    unsafe { (*c).value }
}

#[unsafe(no_mangle)]
pub extern "C" fn counter_free(c: *mut Counter) {
    if !c.is_null() { unsafe { drop(Box::from_raw(c)); } }
}
```

```sci title="examples/packages/counter/counter.sci"
@drop("counter_free")
pub extern type Counter {
    @get("counter_value")
    pub value: int
}

extern "C" fn counter_new(start: int) -> Counter
extern "C" fn counter_add(c: Counter, by: int) -> int
extern "C" fn counter_reset(c: Counter)

impl Counter {
    pub fn new(start: int = 0) -> Self {
        counter_new(start)
    }

    pub fn increment(self, by: int = 1) -> int {
        counter_add(self, by)
    }

    pub fn reset(self) {
        counter_reset(self)
    }
}
```

And callers use it cleanly without touching raw pointers or manual frees:

```sci title="examples/packages/counter/demo.sci"
use counter

fn main() {
    let c: counter.Counter = counter.Counter.new(start: 10)
    let _ = c.increment(by: 5)
    print("Counter value = ${c.value}")
}
```

## Inline Package Tests (`@test`)

Packages can embed `@test` functions directly in their `.sci` file or in a companion `*_test.sci` file and run them with:

```bash
sciscript test examples/packages/kalman/kalman_test.sci
```

See `examples/packages/kalman/` in the repository for a full unit-typed 1D Kalman filter combining `@drop`, five `@get` SI-unit properties (`float[m]`, `float[m/s]`, `float[m^2]`), an `@index_get` state vector, and `@link_name`.
