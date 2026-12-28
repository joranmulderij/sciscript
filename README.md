<p align="center">
  <img alt="SciScript — Native Scientific Language" src="assets/images/github-social-preview.png" width="100%" />
</p>

<p align="center">
  <strong>A statically typed, Cranelift-compiled language for scientific computing &amp; engineering.</strong><br/>
  Compile-time SI units, shape-checked matrices, forward-mode autodiff, and adaptive ODE solvers — compiled to native code.
</p>

---

## At a Glance

```rust
// 3-Node Spring Truss — Linear Solve (`K \ f`) with Compile-Time SI Units
fn main() {
    let K = [
         200.0, -100.0,    0.0;
        -100.0,  200.0, -100.0;
           0.0, -100.0,  100.0
    ] [N/m]

    let f = [0.0, 50.0, 100.0] [N]

    // Solve K * u = f via LU factorization with partial pivoting
    let u = K \ f                      // inferred: Vec<float[m], 3>
    let energy = 0.5 * dot(f, u)       // inferred: float[J]

    print("Displacements [mm]: ${u in [mm]}")
    print("Strain energy:      ${energy:.2f} J")
}
```

SciScript checks physical dimensions, static container shapes, constant index bounds, and immutability before emitting machine code — then erases units completely into raw IEEE-754 doubles.

## Key Features

- **First-Class Physical Units (Zero Runtime Cost):** 8-axis rational exponent algebra (`m`, `kg`, `s`, `A`, `K`, `mol`, `cd`, `rad`), 14 SI prefixes, affine temperature scales (`degC`, `degF`), custom `dim`/`unit` declarations, and unit-preserving arithmetic, `A \ b`, and `ad.deriv`.
- **Shape-Safe Linear Algebra & Broadcasting:** Static and dynamic `Vec<T, N>` / `Mat<T, R, C>`, column-major matrices, native LU linear solve (`\`), transpose (`.T`), 0-based & negative indexing (`v[-1]`), slicing, and dotted elementwise operations (`.+`, `.*`, `.^`, `sin.`, `cos.`, ...).
- **Compiler-Native Forward-Mode Autodiff:** `ad.deriv(f, x)` synthesizes a dual-number tangent function directly in MIR with full unit propagation and zero heap allocation.
- **Built-In Scientific Stdlib:** Embedded `std.consts`, `std.linalg`, `std.ode` (adaptive Dormand-Prince RK45), `std.plot` (`ruviz` 2D plots exporting `.svg`, `.png`, `.pdf`, `.html` + interactive viewer), `std.signal` (DFT), `std.stats`, and `std.rng` (PCG32).
- **Safe Mutability & Deterministic RC:** Strict `let`/`var`/`mut` anti-aliasing (`E0206`), explicit `copy`/`deepcopy`, and intrusive deterministic reference counting with no GC pauses.
- **Native Rust Packages & FFI:** Auto-discovered `.sci` packages and `extern type` handles (`@drop`, `@get`, `@index_get`, `@link_name`) with automatic `cargo build --release` linking in both JIT and AOT modes.
- **Unified Cranelift JIT & AOT + Full LSP:** Instant `run`, `test`, and `repl`, standalone native binaries via `build`, and a 17-capability Language Server (`sciscript lsp`) with a VS Code extension.
