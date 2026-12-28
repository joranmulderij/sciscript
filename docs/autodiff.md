---
title = "Autodiff & ODE Solvers"
eyebrow = "Scientific Computing"
description = "Compiler-synthesized forward-mode automatic differentiation (ad.deriv) and adaptive Dormand-Prince RK45 ODE integration in std.ode."
lead = "Exact compiler-synthesized derivatives and adaptive Runge-Kutta integration built directly into the language and standard library."
---

## Compiler-Native Forward-Mode Autodiff (`ad.deriv`)

Unlike library-based autodiff that relies on runtime operator overloading or heap-allocated expression tapes, SciScript performs **forward-mode automatic differentiation as a MIR compiler pass** (`synthesize_forward_ad`).

When you call `ad.deriv(f, x)`:

1. The type checker verifies that `f` is a scalar function `fn(float[X]) -> float[Y]` and infers the exact physical derivative unit `float[Y/X]`.
2. In MIR, the compiler clones `f`'s control-flow graph into a specialized tangent function `f__jvp(x: f64, dx: f64) -> f64`.
3. Every primal `f64` local receives a paired shadow tangent local; chain-rule arithmetic is emitted inline alongside primal instructions, and `ad.deriv(f, x)` calls `f__jvp(x, 1.0)`.

### Example: Newton-Raphson Root Finding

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

### Physical Unit Propagation Through Derivatives

Because `ad.deriv` participates directly in dimensional analysis, differentiating position `float[m]` with respect to time `float[s]` automatically yields velocity `float[m/s]`:

```sci
fn height(t: float[s]) -> float[m] {
    let v0 = 20.0 [m/s]
    let g  = 9.81 [m/s^2]
    v0 * t - 0.5 * g * t^2
}

fn main() {
    let v_at_1s = ad.deriv(height, 1.0 [s])   // inferred: float[m/s]
    print("v(1 s) = ${v_at_1s in [m/s]:.2f} m/s")
}
```

### Differentiated Operations & Current Scope

- **Supported primitives:** `+`, `-`, `*`, `/`, `^` (NaN-safe for constant exponents), unary `-`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `ln`, `log10`, `log2`, `sqrt`, `abs`, plus `if`/`while`/`for` control flow inside `f`.
- **Current v0.1 constraints:**
  - `f` must be a named top-level 1-argument scalar function (not a closure).
  - Nested user function calls inside `f` are not yet recursively differentiated.
  - `ad.grad` is registered in the type checker but not yet lowered in MIR; reverse-mode AD and `@custom_jvp` are not yet implemented.

---

## Adaptive ODE Integration (`std.ode`)

The `std.ode` module integrates first-order initial-value problems

```text
dy / dt = rhs(t, y),    y(t0) = y0,    t in [t0, t1]
```

using a pure-Rust **Dormand-Prince RK45** adaptive step-size integrator (5th-order Runge-Kutta with an embedded 4th-order error estimator).

### Signature & Return Type

```sci
use std.ode

// Generic over static state dimension N:
ode.solve<const N: int>(
    rhs: fn(float[s], Vec<float, N>) -> Vec<float, N>,
    y0: Vec<float, N>,
    t_span: (float[s], float[s]),
    rtol: float = 1e-8,
    atol: float = 1e-10
) -> OdeSolution
```

`OdeSolution` is a reference-counted `@drop` extern handle exposing:

- `sol.t: Vec<float[s], ?>` — Adaptive time grid in seconds.
- `sol.y[i]: Vec<float, ?>` — Trajectory vector for state component `i` (supports negative indexing like `sol.y[-1]`).

### Features & Behavior

- **Forward & backward integration:** `t_span` supports `t1 > t0`, `t1 < t0`, and zero-span `t1 == t0`.
- **Adaptive tolerances:** Default `rtol = 1e-8`, `atol = 1e-10` (non-positive tolerances fall back safely to `1e-6` / `1e-9`; step count is capped at 100,000 steps).
- **Direct C-ABI callback:** Passing a named SciScript function `osc_rhs` compiles to a direct native function pointer (`MirInst::FnAddr`) with zero boxing overhead per step.

### Complete Example: Damped Harmonic Oscillator

```sci title="examples/harmonic_oscillator.sci"
use std.ode
use std.plot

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
