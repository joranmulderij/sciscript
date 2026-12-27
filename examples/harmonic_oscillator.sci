// Damped Harmonic Oscillator — Adaptive RK45 ODE Integration + SVG Plot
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
    let sol = ode.solve(osc_rhs, y0: y0, t_span: (0.0 [s], 6.0 [s]))?

    let xs_cm = sol.y[0] * 100.0
    print("Simulated ${sol.t.len()} adaptive RK45 steps")
    print("Final displacement: ${xs_cm[-1]:.4f} cm")

    let fig = plot.figure(title: "Damped Harmonic Oscillator")
    fig.line(sol.t in [s], xs_cm, label: "x(t) [cm]")
    fig.xlabel("Time [s]")
    fig.ylabel("$test$")
    fig.size(1200, 720)
    fig.save("oscillator.html")
    fig.show()
    print("Saved plot to oscillator.svg ", 2)
}
