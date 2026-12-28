//! Pure-Rust 1D constant-velocity Kalman filter compiled to a native library
//! (`libkalman_native.a` + `libkalman_native.dylib`/`.so`) and linked by `kalman.sci`.

/// Stateful 1D constant-velocity Kalman filter with state `[position, velocity]`
/// and symmetric 2x2 covariance matrix `P`.
#[derive(Clone, Debug)]
pub struct KalmanFilter {
    /// Position estimate (meters).
    pub pos: f64,
    /// Velocity estimate (meters / second).
    pub vel: f64,
    /// 2x2 error covariance entries `[p00, p01, p10, p11]`.
    p00: f64,
    p01: f64,
    p10: f64,
    p11: f64,
    /// Continuous-time white-noise acceleration spectral density `q` (m^2 / s^3).
    process_noise: f64,
    /// Position measurement variance `R` (m^2).
    meas_noise: f64,
    /// Number of completed measurement updates.
    steps: i64,
    /// Most recent innovation residual `y = z - x_pred` (meters).
    last_innovation: f64,
}

impl KalmanFilter {
    pub fn new(x0: f64, v0: f64, init_var: f64, process_noise: f64, meas_noise: f64) -> Self {
        let var = init_var.max(1e-12);
        Self {
            pos: x0,
            vel: v0,
            p00: var,
            p01: 0.0,
            p10: 0.0,
            p11: var,
            process_noise: process_noise.max(0.0),
            meas_noise: meas_noise.max(1e-12),
            steps: 0,
            last_innovation: 0.0,
        }
    }

    /// Time-update (prediction) step over interval `dt` seconds.
    pub fn predict(&mut self, dt: f64) {
        // State transition: x_k = F * x_{k-1}, F = [[1, dt], [0, 1]]
        self.pos += self.vel * dt;

        // Covariance prediction: P = F * P * F^T + Q
        let p00 = self.p00 + dt * (self.p10 + self.p01) + dt * dt * self.p11;
        let p01 = self.p01 + dt * self.p11;
        let p10 = self.p10 + dt * self.p11;
        let p11 = self.p11;

        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt2 * dt2;
        let q = self.process_noise;

        self.p00 = p00 + q * (0.25 * dt4);
        self.p01 = p01 + q * (0.5 * dt3);
        self.p10 = p10 + q * (0.5 * dt3);
        self.p11 = p11 + q * dt2;
    }

    /// Measurement-update step with noisy position observation `z` (meters).
    /// Returns the updated position estimate.
    pub fn update(&mut self, z: f64) -> f64 {
        let innovation = z - self.pos;
        let s = (self.p00 + self.meas_noise).max(1e-15);
        let k0 = self.p00 / s;
        let k1 = self.p10 / s;

        self.pos += k0 * innovation;
        self.vel += k1 * innovation;

        let old_p00 = self.p00;
        let old_p01 = self.p01;
        self.p00 = (1.0 - k0) * old_p00;
        self.p01 = (1.0 - k0) * old_p01;
        self.p10 -= k1 * old_p00;
        self.p11 -= k1 * old_p01;

        self.last_innovation = innovation;
        self.steps += 1;
        self.pos
    }
}

// ============================================================================
// C ABI Exports (linked directly by `kalman.sci`)
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn kalman_new(
    x0: f64,
    v0: f64,
    init_var: f64,
    process_noise: f64,
    meas_noise: f64,
) -> *mut KalmanFilter {
    Box::into_raw(Box::new(KalmanFilter::new(
        x0,
        v0,
        init_var,
        process_noise,
        meas_noise,
    )))
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_predict(kf: *mut KalmanFilter, dt: f64) {
    if !kf.is_null() {
        unsafe { (*kf).predict(dt) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_update(kf: *mut KalmanFilter, z: f64) -> f64 {
    if kf.is_null() {
        return 0.0;
    }
    unsafe { (*kf).update(z) }
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_position(kf: *const KalmanFilter) -> f64 {
    if kf.is_null() {
        return 0.0;
    }
    unsafe { (*kf).pos }
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_velocity(kf: *const KalmanFilter) -> f64 {
    if kf.is_null() {
        return 0.0;
    }
    unsafe { (*kf).vel }
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_variance(kf: *const KalmanFilter) -> f64 {
    if kf.is_null() {
        return 0.0;
    }
    unsafe { (*kf).p00 }
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_steps(kf: *const KalmanFilter) -> i64 {
    if kf.is_null() {
        return 0;
    }
    unsafe { (*kf).steps }
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_last_innovation(kf: *const KalmanFilter) -> f64 {
    if kf.is_null() {
        return 0.0;
    }
    unsafe { (*kf).last_innovation }
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_state_at(kf: *const KalmanFilter, idx: i64) -> f64 {
    if kf.is_null() {
        return 0.0;
    }
    let f = unsafe { &*kf };
    match idx {
        0 => f.pos,
        1 => f.vel,
        _ => 0.0,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_chi_squared_1d(residual: f64, variance: f64) -> f64 {
    (residual * residual) / variance.max(1e-15)
}

#[unsafe(no_mangle)]
pub extern "C" fn kalman_free(kf: *mut KalmanFilter) {
    if !kf.is_null() {
        unsafe {
            drop(Box::from_raw(kf));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_constant_velocity_motion() {
        let mut kf = KalmanFilter::new(0.0, 0.0, 25.0, 0.05, 0.25);
        let dt = 0.1;
        for step in 1..=60 {
            let true_pos = 12.0 * (step as f64) * dt;
            kf.predict(dt);
            kf.update(true_pos);
        }
        assert!((kf.pos - 72.0).abs() < 0.05);
        assert!((kf.vel - 12.0).abs() < 0.05);
        assert_eq!(kf.steps, 60);
    }

    #[test]
    fn predict_advances_position_and_grows_variance() {
        let mut kf = KalmanFilter::new(10.0, 5.0, 1.0, 0.2, 0.5);
        let initial_var = kf.p00;
        kf.predict(2.0);
        assert!((kf.pos - 20.0).abs() < 1e-12);
        assert!((kf.vel - 5.0).abs() < 1e-12);
        assert!(kf.p00 > initial_var, "prediction must increase uncertainty");
        assert_eq!(kf.steps, 0);
    }

    #[test]
    fn update_shrinks_variance_and_records_innovation() {
        let mut kf = KalmanFilter::new(0.0, 0.0, 4.0, 0.0, 1.0);
        let updated = kf.update(5.0);
        // Kalman gain K0 = 4 / (4 + 1) = 0.8 -> x = 0.8 * 5 = 4.0, P00 = 0.2 * 4 = 0.8
        assert!((updated - 4.0).abs() < 1e-12);
        assert!((kf.pos - 4.0).abs() < 1e-12);
        assert!((kf.p00 - 0.8).abs() < 1e-12);
        assert!((kf.last_innovation - 5.0).abs() < 1e-12);
        assert_eq!(kf.steps, 1);
    }

    #[test]
    fn c_abi_lifecycle_and_accessors() {
        let ptr = kalman_new(1.5, 2.0, 4.0, 0.0, 1.0);
        assert!(!ptr.is_null());

        kalman_predict(ptr, 0.5);
        assert!((kalman_position(ptr) - 2.5).abs() < 1e-12);
        assert!((kalman_velocity(ptr) - 2.0).abs() < 1e-12);
        assert!((kalman_state_at(ptr, 0) - 2.5).abs() < 1e-12);
        assert!((kalman_state_at(ptr, 1) - 2.0).abs() < 1e-12);
        assert_eq!(kalman_state_at(ptr, 99), 0.0);

        let est = kalman_update(ptr, 3.5);
        assert!((est - kalman_position(ptr)).abs() < 1e-12);
        assert_eq!(kalman_steps(ptr), 1);
        assert!((kalman_last_innovation(ptr) - 1.0).abs() < 1e-12);
        assert!(kalman_variance(ptr) > 0.0);

        let nis = kalman_chi_squared_1d(kalman_last_innovation(ptr), kalman_variance(ptr));
        assert!(nis > 0.0 && nis.is_finite());

        kalman_free(ptr);
    }

    #[test]
    fn c_abi_handles_null_pointers_and_zero_variance() {
        let null_mut: *mut KalmanFilter = std::ptr::null_mut();
        let null_const: *const KalmanFilter = std::ptr::null();
        kalman_predict(null_mut, 1.0);
        assert_eq!(kalman_update(null_mut, 2.0), 0.0);
        assert_eq!(kalman_position(null_const), 0.0);
        assert_eq!(kalman_velocity(null_const), 0.0);
        assert_eq!(kalman_variance(null_const), 0.0);
        assert_eq!(kalman_steps(null_const), 0);
        assert_eq!(kalman_last_innovation(null_const), 0.0);
        assert_eq!(kalman_state_at(null_const, 0), 0.0);
        kalman_free(null_mut);

        assert!((kalman_chi_squared_1d(2.0, 4.0) - 1.0).abs() < 1e-12);
        assert!(kalman_chi_squared_1d(1.0, 0.0).is_finite());
    }
}
