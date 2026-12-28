// Public API test suite for the Rust-backed `kalman` package.
//
// Run with:
//   sciscript test examples/packages/kalman/kalman_test.sci

use kalman
use std.rng

@test
fn test_default_initialization_and_properties() {
    let kf: kalman.KalmanFilter = kalman.new()
    assert abs(kf.position in [m]) < 1e-12
    assert abs(kf.velocity in [m/s]) < 1e-12
    assert abs((kf.variance in [m^2]) - 25.0) < 1e-12
    assert abs((kf.std_dev() in [m]) - 5.0) < 1e-12
    assert kf.steps == 0
    assert abs(kf.last_innovation in [m]) < 1e-12
    kf.free()
}

@test
fn test_predict_constant_velocity_kinematics() {
    let kf = kalman.new(x0: 10.0 [m], v0: 5.0 [m/s], init_var: 1.0 [m^2])
    let var_before = kf.variance
    kf.predict(2.0 [s])

    assert abs((kf.position in [m]) - 20.0) < 1e-12
    assert abs((kf.velocity in [m/s]) - 5.0) < 1e-12
    assert (kf.variance in [m^2]) > (var_before in [m^2]), "variance should grow on predict"
    assert kf.steps == 0
    kf.free()
}

@test
fn test_update_reduces_uncertainty_and_records_innovation() {
    let kf = kalman.new(
        x0: 0.0 [m],
        v0: 0.0 [m/s],
        init_var: 4.0 [m^2],
        process_noise: 0.0,
        meas_noise: 1.0,
    )
    let est = kf.update(5.0 [m])
    // Exact scalar gain K0 = 4 / (4 + 1) = 0.8 => pos = 4.0 m, var = 0.8 m^2
    assert abs((est in [m]) - 4.0) < 1e-12
    assert abs((kf.position in [m]) - 4.0) < 1e-12
    assert abs((kf.variance in [m^2]) - 0.8) < 1e-12
    assert abs((kf.last_innovation in [m]) - 5.0) < 1e-12
    assert kf.steps == 1
    kf.free()
}

@test
fn test_step_tracks_noisy_constant_velocity_trajectory() {
    let dt = 0.1 [s]
    let true_v = 12.0 [m/s]
    let n_steps = 60
    let noise = rng.new(seed: 42).normal_vec(n_steps, mean: 0.0, std: 0.5)

    let kf = kalman.new(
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

    let true_pos = true_v * ((n_steps as float) * dt)
    assert kf.steps == n_steps
    assert abs((kf.position - true_pos) in [m]) < 0.5
    assert abs((kf.velocity - true_v) in [m/s]) < 0.5
    assert (kf.std_dev() in [m]) < 0.35
    kf.free()
}

@test
fn test_state_indexed_getter_and_normalized_innovation_sq() {
    let kf = kalman.new(x0: 3.5 [m], v0: -1.25 [m/s], init_var: 2.0 [m^2])
    assert abs(kf.state[0] - 3.5) < 1e-12
    assert abs(kf.state[1] - (-1.25)) < 1e-12

    let nis = kalman.normalized_innovation_sq(3.0 [m], 9.0 [m^2])
    assert abs(nis - 1.0) < 1e-12

    // Unit conversion on residual before NIS: 50 cm = 0.5 m => 0.25 / 0.25 = 1.0
    let nis_cm = kalman.normalized_innovation_sq(50.0 [cm], 0.25 [m^2])
    assert abs(nis_cm - 1.0) < 1e-12
    kf.free()
}
