// Demo: using the Rust-backed custom package `kalman`.
// Both `kalman.sci` and its Rust native library (`Cargo.toml`) are discovered and built automatically.
//
// Run via Cranelift JIT:
//   sciscript run examples/packages/kalman/demo.sci
//
// Build a standalone AOT native binary (statically links `libkalman_native.a`):
//   sciscript build examples/packages/kalman/demo.sci -o /tmp/kalman_demo
//   /tmp/kalman_demo

use kalman
use std.rng

fn main() {
    let dt = 0.1 [s]
    let true_v = 12.0 [m/s]
    let n_steps = 60

    // Deterministic sensor noise (~0.5 m std dev)
    let gen = rng.new(seed: 42)
    let noise = gen.normal_vec(n_steps, mean: 0.0, std: 0.5)

    // Create the Rust-backed KalmanFilter with SI-typed initial parameters
    let kf: kalman.KalmanFilter = kalman.new(
        x0: 0.0 [m],
        v0: 0.0 [m/s],
        init_var: 25.0 [m^2],
        process_noise: kalman.DEFAULT_PROCESS_NOISE,
        meas_noise: kalman.DEFAULT_MEAS_NOISE,
    )

    for i in 0..n_steps {
        let t = ((i + 1) as float) * dt
        let z = true_v * t + noise[i] * 1.0 [m]
        let _ = kf.step(dt, z)
    }

    let true_final_pos = true_v * ((n_steps as float) * dt)
    let pos_err = abs(kf.position - true_final_pos)
    let vel_err = abs(kf.velocity - true_v)
    let sigma = kf.std_dev()
    let nis = kalman.normalized_innovation_sq(kf.last_innovation, kf.variance)

    print("Updates applied:    ${kf.steps}")
    print("Estimated position: ${kf.position in [m]:.2f} m (true: ${true_final_pos in [m]:.2f} m)")
    print("Estimated velocity: ${kf.velocity in [m/s]:.2f} m/s (true: ${true_v in [m/s]:.2f} m/s)")
    print("1-sigma uncertainty: ${sigma in [cm]:.2f} cm")
    print("State vector raw:   [${kf.state[0]:.2f}, ${kf.state[1]:.2f}]")
    print("Last NIS (chi^2):   ${nis:.4f}")

    assert kf.steps == n_steps, "step count mismatch"
    assert (pos_err in [m]) < 0.5, "position estimate diverged"
    assert (vel_err in [m/s]) < 0.5, "velocity estimate diverged"
    assert (sigma in [m]) < 0.35, "position uncertainty did not shrink"

    kf.free()
}
