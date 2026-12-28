<p align="center">
  <a href="https://sciscript.org">
    <img alt="SciScript — Native Scientific Language" src="assets/images/github-social-preview.png" width="100%" />
  </a>
</p>

<p align="center">
  <strong>Write textbook equations. Compile to native code.</strong><br/>
  A statically typed, Cranelift-compiled language for mathematical modeling, physical simulation, and engineering computation.
</p>

<p align="center">
  <a href="https://sciscript.org"><strong>sciscript.org</strong></a> &nbsp;·&nbsp;
  <a href="https://sciscript.org/tour.html">Language Tour</a> &nbsp;·&nbsp;
  <a href="https://sciscript.org/units.html">Physical Units</a> &nbsp;·&nbsp;
  <a href="https://sciscript.org/tensors.html">Matrices &amp; Broadcasting</a> &nbsp;·&nbsp;
  <a href="https://sciscript.org/autodiff.html">Autodiff &amp; ODEs</a> &nbsp;·&nbsp;
  <a href="https://sciscript.org/stdlib.html">Standard Library</a> &nbsp;·&nbsp;
  <a href="https://sciscript.org/architecture.html">Architecture</a>
</p>

---

## Core Capabilities

<p align="center">
  <a href="https://sciscript.org/units.html">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/images/tiles/units-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="assets/images/tiles/units-light.svg" />
      <img alt="First-Class Physical Units" src="assets/images/tiles/units-light.svg" width="48.5%" />
    </picture>
  </a>
  &nbsp;
  <a href="https://sciscript.org/tensors.html">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/images/tiles/linalg-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="assets/images/tiles/linalg-light.svg" />
      <img alt="Linear Algebra &amp; Broadcasting" src="assets/images/tiles/linalg-light.svg" width="48.5%" />
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://sciscript.org/autodiff.html">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/images/tiles/autodiff-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="assets/images/tiles/autodiff-light.svg" />
      <img alt="Autodiff &amp; Adaptive ODEs" src="assets/images/tiles/autodiff-light.svg" width="48.5%" />
    </picture>
  </a>
  &nbsp;
  <a href="https://sciscript.org/types.html">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/images/tiles/memory-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="assets/images/tiles/memory-light.svg" />
      <img alt="Safe Mutability &amp; Memory" src="assets/images/tiles/memory-light.svg" width="48.5%" />
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://sciscript.org/packages-ffi.html">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/images/tiles/ffi-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="assets/images/tiles/ffi-light.svg" />
      <img alt="Pure &amp; Native Rust Packages" src="assets/images/tiles/ffi-light.svg" width="48.5%" />
    </picture>
  </a>
  &nbsp;
  <a href="https://sciscript.org/tooling.html">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/images/tiles/tooling-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="assets/images/tiles/tooling-light.svg" />
      <img alt="Fast JIT, Native AOT &amp; IDE" src="assets/images/tiles/tooling-light.svg" width="48.5%" />
    </picture>
  </a>
</p>

---

## Physical Units & Linear Algebra

Dimensions (`[m/s]`, `[N/m]`, `[Pa]`, `[degC]`) are checked across arithmetic, matrices, and native LU linear solves (`\`) at compile time — then erased completely to raw IEEE-754 `f64` doubles.

```rust
fn main() {
    let K = [
         200.0, -100.0,    0.0;
        -100.0,  200.0, -100.0;
           0.0, -100.0,  100.0
    ] [N/m]

    let f = [0.0, 50.0, 100.0] [N]

    let u = K \ f                      // Vec<float[m], 3>
    let energy = 0.5 * dot(f, u)       // float[J]

    print("Displacements [mm]: ${u in [mm]}")
    print("Strain energy:      ${energy:.2f} J")
}
```

Unit mismatches, invalid static shapes, and out-of-bounds constant indices are caught before execution:

```text
error[E0201]: incompatible physical dimensions in addition/subtraction
   ┌─ kinematics.sci:5:16
   │
 5 │     let bad  = vel + 9.81 [m/s^2]
   │                ^^^^^^^^^^^^^^^^^^ cannot combine `float[m/s]` and `float[m/s^2]`
```

---

## Compiler-Native Forward-Mode Autodiff

`ad.deriv(f, x)` synthesizes a dual-number tangent function directly in MIR — preserving physical units (`float[Y/X]`) with zero tape allocation and no finite-difference error.

```rust
fn f(x: float) -> float {
    cos(x) - x
}

fn main() {
    var x = 0.5
    for iter in 0..8 {
        x = x - f(x) / ad.deriv(f, x)
    }
    assert abs(cos(x) - x) < 1e-12
}
```

---

## Adaptive ODE Solvers & 2D Plotting

`std.ode` integrates initial-value problems with an adaptive Dormand-Prince RK45 solver, and `std.plot` (`ruviz`) exports `.svg`, `.png`, `.pdf`, and `.html` or opens an interactive viewer.

```rust
use std.ode
use std.plot

fn osc_rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> {
    let mass = 2.0; let k = 50.0; let c = 0.8
    [y[1], -(k * y[0] + c * y[1]) / mass]
}

fn main() {
    let sol = ode.solve(osc_rhs, y0: [0.25, 0.0], t_span: (0.0 [s], 6.0 [s]))

    let fig = plot.figure(title: "Damped Harmonic Oscillator")
    fig.line(sol.t in [s], sol.y[0] * 100.0, label: "x(t) [cm]")
    fig.xlabel("Time [s]")
    fig.ylabel("Displacement [cm]")
    fig.save("oscillator.svg")
}
```

---

## Broadcasting, Signals & Statistics

Prefix operators and math builtins with `.` to broadcast elementwise across vectors and matrices, then analyze results with `std.signal` and unit-preserving `std.stats`.

```rust
use std.signal
use std.stats

fn main() {
    let t = linspace(0.0 [s], 1.0 [s], 128)
    let wave = sin.(2.0 * PI * 8.0 [Hz] * t)
            .+ 0.5 * cos.(2.0 * PI * 20.0 [Hz] * t)

    let spec = signal.fft_mag(wave)
    print("Mean = ${stats.mean(wave):.4f}, peak FFT = ${max(spec):.2f}")
}
```
