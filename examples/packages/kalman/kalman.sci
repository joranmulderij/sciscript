// Native Rust-backed 1D constant-velocity Kalman filter package (`kalman`).
// Links against the compiled Rust binary (`libkalman_native.a` for AOT builds,
// or `libkalman_native.dylib`/`.so` for JIT execution) via C-ABI `extern "C" fn`,
// `pub extern type`, `@get`, `@index_get`, `@link_name`, and `impl` methods.

/// Opaque handle to a native Rust `KalmanFilter` instance.
pub extern type KalmanFilter {
    /// Current estimated position in meters.
    @get("kalman_position")
    pub position: float[m],
    /// Current estimated velocity in meters per second.
    @get("kalman_velocity")
    pub velocity: float[m/s],
    /// Current position error variance in m^2.
    @get("kalman_variance")
    pub variance: float[m^2],
    /// Total number of measurement updates applied.
    @get("kalman_steps")
    pub steps: int,
    /// Most recent measurement innovation residual (`z - x_pred`) in meters.
    @get("kalman_last_innovation")
    pub last_innovation: float[m],
    /// Raw 2-element state vector (`state[0]` = position, `state[1]` = velocity).
    @index_get("kalman_state_at")
    pub state: Vec<float, 2>,
}

/// Default process noise spectral density (`0.05`).
pub const DEFAULT_PROCESS_NOISE: float = 0.05

/// Default measurement variance (`0.25 m^2`, corresponding to `0.5 m` sensor noise).
pub const DEFAULT_MEAS_NOISE: float = 0.25

extern "C" fn kalman_new(
    x0: float[m],
    v0: float[m/s],
    init_var: float[m^2],
    process_noise: float,
    meas_noise: float,
) -> KalmanFilter

extern "C" fn kalman_predict(kf: KalmanFilter, dt: float[s])
extern "C" fn kalman_update(kf: KalmanFilter, z: float[m]) -> float[m]
extern "C" fn kalman_free(kf: KalmanFilter)

@link_name("kalman_chi_squared_1d")
extern "C" fn abi_chi_squared(residual: float[m], variance: float[m^2]) -> float

/// Creates a new native Rust-backed 1D constant-velocity Kalman filter.
pub fn new(
    x0: float[m] = 0.0 [m],
    v0: float[m/s] = 0.0 [m/s],
    init_var: float[m^2] = 25.0 [m^2],
    process_noise: float = 0.05,
    meas_noise: float = 0.25,
) -> KalmanFilter {
    kalman_new(x0, v0, init_var, process_noise, meas_noise)
}

/// Computes the dimensionless 1D Normalized Innovation Squared (`residual^2 / variance`).
pub fn normalized_innovation_sq(residual: float[m], variance: float[m^2]) -> float {
    abi_chi_squared(residual, variance)
}

impl KalmanFilter {
    /// Advances the filter state forward by `dt` using the constant-velocity motion model.
    pub fn predict(self, dt: float[s]) {
        kalman_predict(self, dt)
    }

    /// Incorporates a noisy position measurement `z` and returns the updated position estimate.
    pub fn update(self, measurement: float[m]) -> float[m] {
        kalman_update(self, measurement)
    }

    /// Convenience method: runs `predict(dt)` followed by `update(measurement)`.
    pub fn step(self, dt: float[s], measurement: float[m]) -> float[m] {
        kalman_predict(self, dt)
        kalman_update(self, measurement)
    }

    /// Returns the 1-sigma position uncertainty `sqrt(variance)` in meters.
    pub fn std_dev(self) -> float[m] {
        sqrt(self.variance)
    }

    /// Releases the underlying Rust heap allocation for this filter.
    pub fn free(self) {
        kalman_free(self)
    }
}

// ============================================================================
// Inline Unit Tests (`sciscript test examples/packages/kalman/kalman.sci`)
// ============================================================================

@test
fn test_kalman_inline_predict_and_update() {
    let kf = new(
        x0: 0.0 [m],
        v0: 4.0 [m/s],
        init_var: 4.0 [m^2],
        process_noise: 0.0,
        meas_noise: 1.0,
    )
    kf.predict(0.5 [s])
    assert abs((kf.position in [m]) - 2.0) < 1e-12
    assert abs((kf.velocity in [m/s]) - 4.0) < 1e-12

    let est = kf.update(3.0 [m])
    assert abs((est - kf.position) in [m]) < 1e-12
    assert kf.steps == 1
    assert abs((kf.last_innovation in [m]) - 1.0) < 1e-12
    assert (kf.std_dev() in [m]) < 2.0
    kf.free()
}

@test
fn test_kalman_inline_normalized_innovation_sq() {
    let nis = normalized_innovation_sq(2.0 [m], 4.0 [m^2])
    assert abs(nis - 1.0) < 1e-12
    assert abs(DEFAULT_PROCESS_NOISE - 0.05) < 1e-12
    assert abs(DEFAULT_MEAS_NOISE - 0.25) < 1e-12
}

