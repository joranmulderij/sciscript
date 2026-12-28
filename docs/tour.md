---
title = "Language Tour"
eyebrow = "Getting Started"
description = "A concise, hands-on tour of SciScript covering variables, SI units, linear algebra, broadcasting, autodiff, ODE solving, plotting, and CLI commands."
lead = "Walk through SciScript's core features in minutes. Every snippet below matches the current compiler and standard library."
---

## 1. Hello World & String Interpolation

Every executable SciScript program (`.sci`) defines a `fn main()` entry point. Strings use either double (`"..."`) or single (`'...'`) quotes and support `${expr}` interpolation with optional `:spec` float formatting (`.Nf` or `.Ne`):

```sci title="hello.sci"
fn main() {
    let planet = "Earth"
    let g = 9.80665 [m/s^2]
    print("Surface gravity on ${planet}: ${g:.3f} m/s^2")
}
```

Run it immediately with the Cranelift JIT:

```bash
sciscript run hello.sci
```

## 2. Bindings, Inference & Mutability

Use `let` for immutable bindings and `var` for mutable bindings. Types are inferred locally from the right-hand side, and `let` bindings support tuple destructuring:

```sci
fn main() {
    let x = 3.0                 // inferred: float
    let n = 10                  // inferred: int
    let (a, b) = (1.0, 2.0)

    var total = 0.0
    for i in 0..n {
        total += x * (i as float)
    }
    print("total = ${total:.1f}, pair = (${a}, ${b})")
}
```

SciScript enforces strict immutability: mutating elements of a `let` vector (`v[0] = 1.0`) or aliasing a `let` container into a `var` without `copy(...)` is caught at compile time (`E0206`).

## 3. Physical Units at Zero Runtime Cost

Attach units to values with a space before `[...]`, annotate types without a space (`float[m/s]`), and convert/strip units back to a dimensionless float with `in [unit]`:

```sci
use std.consts

fn escape_velocity(mass: float[kg], radius: float[m]) -> float[m/s] {
    sqrt(2.0 * consts.G * mass / radius)
}

fn main() {
    let m_earth = 5.972e24 [kg]
    let r_earth = 6371.0 [km]          // automatically scaled to 6.371e6 m
    let v_esc   = escape_velocity(m_earth, r_earth)

    print("Escape velocity: ${v_esc in [km/s]:.2f} km/s")

    // Affine temperature conversions work cleanly too:
    let room = 22.0 [degC]             // stored as 295.15 K
    print("Room temperature: ${room:.2f} K (${room in [degC]:.1f} C)")
}
```

:::tip Compile-time erasure
All physical dimensions are verified during type checking and completely erased to raw 64-bit IEEE-754 `f64` floats in MIR.
:::

## 4. Vectors, Matrices & Linear Systems

Vectors use `[a, b, c]` and matrices separate rows with semicolons `[a, b; c, d]`. Units attach directly to literals and propagate through `*`, `dot`, and native LU linear solve (`\`):

```sci title="truss_solve.sci"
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

Constant indices (including Python-style negative indices like `u[-1]`) are checked against static shapes at compile time, and vector slicing (`u[0..2]`) and matrix row/column slicing (`K[0, ..]`, `K[.., 1]`) work out of the box.

## 5. Broadcasting & Built-In Math

Core math functions (`sin`, `cos`, `exp`, `ln`, `sqrt`, `abs`, `log10`, ...) and vector builders (`linspace`, `zeros`, `ones`, `dot`, `cross`, `norm`, `sum`, `min`, `max`) are built into the global prelude—no import needed.

Prefix a call or operator with a dot (`.+`, `.*`, `.^`, `sin.`) to broadcast elementwise:

```sci title="signal_fft_stats.sci"
use std.signal
use std.stats

fn main() {
    let t = linspace(0.0 [s], 1.0 [s], 128)
    let wave = sin.(2.0 * PI * 8.0 [Hz] * t)
            .+ 0.5 * cos.(2.0 * PI * 20.0 [Hz] * t)

    let spec = signal.fft_mag(wave)
    print("Mean = ${stats.mean(wave):.4f}, std = ${stats.std(wave):.4f}")
    print("FFT peak magnitude = ${max(spec):.2f}")
}
```

## 6. Functions, Named Arguments, Pipes & `match`

Functions support default parameter values, named call arguments, expression-body shorthand (`= expr`), and left-to-right data pipelines with `|>`:

```sci
fn square(x: float) -> float = x * x

fn scale(x: float, factor: float = 2.0, offset: float = 0.0) -> float {
    x * factor + offset
}

fn classify(n: int) -> str {
    match n {
        0 => "zero"
        k if k < 0 => "negative"
        _ => "positive"
    }
}

fn main() {
    let y = 3.0 |> square |> scale(offset: 1.0, factor: 4.0)
    print("y = ${y}, sign = ${classify(-5)}")
}
```

## 7. Compiler-Native Forward-Mode Autodiff

`ad.deriv(f, x)` asks the compiler to synthesize a dual-number tangent function directly in MIR—no tape allocation, no finite-difference truncation error, and full unit propagation (`float[Y/X]`):

```sci title="autodiff_newton.sci"
fn f(x: float) -> float {
    cos(x) - x
}

fn main() {
    var x = 0.5
    for iter in 0..8 {
        let fx = f(x)
        let dfx = ad.deriv(f, x)
        x = x - fx / dfx
        print("iter ${iter}: x = ${x:.10f}, |f(x)| = ${abs(f(x)):.12e}")
    }
    assert abs(cos(x) - x) < 1e-12, "Newton solver did not converge"
}
```

## 8. Adaptive ODE Integration & Plotting

`std.ode` provides an adaptive Dormand-Prince RK45 solver, and `std.plot` (powered by `ruviz`) exports `.svg`, `.png`, `.pdf`, and `.html` or opens an interactive window via `.show()`:

```sci title="harmonic_oscillator.sci"
use std.ode
use std.plot

fn osc_rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> {
    let mass = 2.0; let stiffness = 50.0; let damping = 0.8
    let x = y[0]; let v = y[1]
    [v, -(stiffness * x + damping * v) / mass]
}

fn main() {
    let sol = ode.solve(osc_rhs, y0: [0.25, 0.0], t_span: (0.0 [s], 6.0 [s]))
    let xs_cm = sol.y[0] * 100.0
    print("Simulated ${sol.t.len()} adaptive RK45 steps")

    let fig = plot.figure(title: "Damped Harmonic Oscillator")
    fig.line(sol.t in [s], xs_cm, label: "x(t) [cm]")
    fig.xlabel("Time [s]")
    fig.ylabel("Displacement [cm]")
    fig.size(1200, 720)
    fig.save("oscillator.svg")
}
```

## 9. Testing & Building Native Executables

Mark zero-argument test functions with `@test` and run them with `sciscript test`, or compile any program to a standalone native binary with `sciscript build`:

```sci
@test
fn test_kinematics() {
    let d = 100.0 [m]
    let t = 10.0 [s]
    let v = d / t
    assert abs((v in [m/s]) - 10.0) < 1e-12
}
```

```bash
sciscript check model.sci          # Fast static syntax, type, unit & shape check
sciscript test model.sci           # JIT-run all @test functions
sciscript run model.sci            # Cranelift JIT execution
sciscript build model.sci -o model # Standalone AOT native executable
sciscript repl                     # Interactive JIT REPL (:type, :quit)
```
