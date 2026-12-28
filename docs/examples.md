---
title = "Examples Gallery"
eyebrow = "Examples & Patterns"
description = "Complete, verified SciScript programs from the repository: damped harmonic oscillator, 3-node spring truss, Newton-Raphson autodiff, FFT & statistics, and custom packages."
lead = "Every example below corresponds directly to working programs in the repository's `examples/` directory."
---

## 1. Damped Harmonic Oscillator (`std.ode` + `std.plot`)

Solves `m·x'' + c·x' + k·x = 0` (as a first-order 2-state system `[x, v]`) using Dormand-Prince RK45 and plots displacement in centimeters with `ruviz`:

```sci title="examples/harmonic_oscillator.sci"
use std.ode
use std.plot

/// Right-hand side for a damped harmonic oscillator with state `y = [x, v]`
/// (`y[0]` = displacement in m, `y[1]` = velocity in m/s).
fn osc_rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> {
    let mass      = 2.0
    let stiffness = 50.0
    let damping   = 0.8
    let x = y[0]
    let v = y[1]
    [v, -(stiffness * x + damping * v) / mass]
}

fn main() {
    let y0 = [0.25, 0.0]
    let sol = ode.solve(osc_rhs, y0: y0, t_span: (0.0 [s], 6.0 [s]))

    let xs_cm = sol.y[0] * 100.0
    print("Simulated ${sol.t.len()} adaptive RK45 steps")
    print("Final displacement: ${xs_cm[-1]:.4f} cm")

    let fig = plot.figure(title: "Damped Harmonic Oscillator")
    fig.line(sol.t in [s], xs_cm, label: "x(t) [cm]")
    fig.xlabel("Time [s]")
    fig.ylabel("Displacement [cm]")
    fig.size(1200, 720)
    fig.save("oscillator.svg")
}
```

```bash
sciscript run examples/harmonic_oscillator.sci
```

## 2. 3-Node Spring Truss (`A \ b` + Compile-Time SI Units)

Demonstrates unit-attached matrix literals (`[N/m]`), native LU left-division (`K \ f` inferring `Vec<float[m], 3>`), energy dot product (`[N] · [m] -> [J]`), and vector unit conversion (`u in [mm]`):

```sci title="examples/truss_solve.sci"
fn main() {
    let K = [
         200.0, -100.0,    0.0;
        -100.0,  200.0, -100.0;
           0.0, -100.0,  100.0
    ] [N/m]

    let f = [0.0, 50.0, 100.0] [N]

    // Solve K * u = f natively via LU factorization with partial pivoting
    let u = K \ f
    let energy = 0.5 * dot(f, u)

    print("Nodal displacements [m]:  ${u}")
    print("Nodal displacements [mm]: ${u in [mm]}")
    print("Total strain energy:      ${energy:.2f} J")
}
```

## 3. Newton-Raphson Root Finding (`ad.deriv`)

Finds the fixed point of `cos(x) = x` to `1e-12` in 8 iterations using compiler-synthesized forward-mode autodiff:

```sci title="examples/autodiff_newton.sci"
fn f(x: float) -> float {
    cos(x) - x
}

fn main() {
    var x = 0.5
    for iter in 0..8 {
        let fx  = f(x)
        let dfx = ad.deriv(f, x)
        x = x - fx / dfx
        print("iter ${iter}: x = ${x:.10f}, |f(x)| = ${abs(f(x)):.12e}")
    }
    assert abs(cos(x) - x) < 1e-12, "Newton solver did not converge"
}
```

## 4. Broadcasted Waveform, FFT & Statistics

Combines `linspace` over physical seconds, unit cancellation `[Hz] * [s] -> 1`, dotted trigonometric broadcasting (`sin.`, `cos.`, `.+`), DFT magnitude (`std.signal`), and summary stats (`std.stats`):

```sci title="examples/signal_fft_stats.sci"
use std.signal
use std.stats

fn main() {
    let t = linspace(0.0 [s], 1.0 [s], 128)
    let wave = sin.(2.0 * PI * 8.0 [Hz] * t)
            .+ 0.5 * cos.(2.0 * PI * 20.0 [Hz] * t)

    let spec = signal.fft_mag(wave)
    print("Signal mean = ${stats.mean(wave):.4f}, std = ${stats.std(wave):.4f}")
    print("FFT peak magnitude = ${max(spec):.2f}")
}
```

## 5. Multi-File & Native Rust Packages

The repository includes three complete package examples under `examples/packages/`:

| Package | Kind | Highlights |
| :--- | :--- | :--- |
| `examples/packages/thermo/` | Pure SciScript | Ideal gas & compressible flow library with `pub const` SI constants, affine `degC <-> K` conversions, default/named args, and `@test` suites |
| `examples/packages/counter/` | Rust `cdylib`/`staticlib` | Minimal `@drop` + `@get` `extern type Counter` with `impl Counter` static constructors and methods |
| `examples/packages/kalman/` | Rust + SI units + `std.rng` | 1D constant-velocity Kalman filter exposing unit-typed `@get` properties (`float[m]`, `float[m/s]`, `float[m^2]`), `@index_get` state vector, and `@link_name` |

```bash
sciscript run examples/packages/thermo/demo.sci
sciscript run examples/packages/kalman/demo.sci
sciscript test examples/packages/kalman/kalman_test.sci
```
