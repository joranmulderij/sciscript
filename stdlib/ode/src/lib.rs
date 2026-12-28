//! Pure-Rust adaptive ODE integrators for SciScript (`std.ode`).

/// Solution returned by an ODE integrator.
#[derive(Clone, Debug)]
pub struct OdeSolution {
    /// Sampled time grid `t`.
    pub t: Vec<f64>,
    /// Number of state variables.
    pub n_vars: usize,
    /// Column-oriented state trajectories: `cols[var_idx][step_idx]`.
    pub cols: Vec<Vec<f64>>,
}

/// Integrates `dy/dt = rhs(t, y)` over `[t0, t1]` using an adaptive
/// Dormand-Prince RK45 (5th-order with embedded 4th-order error control) solver.
pub fn solve_rk45<F>(
    mut rhs: F,
    y0: &[f64],
    t0: f64,
    t1: f64,
    rtol: f64,
    atol: f64,
) -> OdeSolution
where
    F: FnMut(f64, &[f64]) -> Vec<f64>,
{
    let n = y0.len();
    let rtol = if rtol <= 0.0 { 1e-6 } else { rtol };
    let atol = if atol <= 0.0 { 1e-9 } else { atol };

    let mut t = t0;
    let mut y = y0.to_vec();
    let span = t1 - t0;
    let dir = if span >= 0.0 { 1.0 } else { -1.0 };
    let mut h = dir * (span.abs() / 100.0).min(0.05).max(1e-6);
    let mut ts = vec![t];
    let mut cols: Vec<Vec<f64>> = (0..n).map(|i| vec![y[i]]).collect();

    if span.abs() <= 1e-14 {
        return OdeSolution {
            t: ts,
            n_vars: n,
            cols,
        };
    }

    let mut k1 = rhs(t, &y);
    let mut tmp = vec![0.0; n];

    let max_steps = 100_000;
    for _ in 0..max_steps {
        if (t1 - t) * dir <= 1e-14 {
            break;
        }
        if (t + h - t1) * dir > 0.0 {
            h = t1 - t;
        }

        // Dormand-Prince 5(4) tableau
        for i in 0..n {
            tmp[i] = y[i] + h * (1.0 / 5.0) * k1[i];
        }
        let k2 = rhs(t + h / 5.0, &tmp);

        for i in 0..n {
            tmp[i] = y[i] + h * (3.0 / 40.0 * k1[i] + 9.0 / 40.0 * k2[i]);
        }
        let k3 = rhs(t + 3.0 * h / 10.0, &tmp);

        for i in 0..n {
            tmp[i] =
                y[i] + h * (44.0 / 45.0 * k1[i] - 56.0 / 15.0 * k2[i] + 32.0 / 9.0 * k3[i]);
        }
        let k4 = rhs(t + 4.0 * h / 5.0, &tmp);

        for i in 0..n {
            tmp[i] = y[i]
                + h * (19372.0 / 6561.0 * k1[i]
                    - 25360.0 / 2187.0 * k2[i]
                    + 64448.0 / 6561.0 * k3[i]
                    - 212.0 / 729.0 * k4[i]);
        }
        let k5 = rhs(t + 8.0 * h / 9.0, &tmp);

        for i in 0..n {
            tmp[i] = y[i]
                + h * (9017.0 / 3168.0 * k1[i]
                    - 355.0 / 33.0 * k2[i]
                    + 46732.0 / 5247.0 * k3[i]
                    + 49.0 / 176.0 * k4[i]
                    - 5103.0 / 18656.0 * k5[i]);
        }
        let k6 = rhs(t + h, &tmp);

        let mut y_next = vec![0.0; n];
        for i in 0..n {
            y_next[i] = y[i]
                + h * (35.0 / 384.0 * k1[i]
                    + 500.0 / 1113.0 * k3[i]
                    + 125.0 / 192.0 * k4[i]
                    - 2187.0 / 6784.0 * k5[i]
                    + 11.0 / 84.0 * k6[i]);
        }
        let k7 = rhs(t + h, &y_next);

        // Embedded 4th-order error estimate
        let mut err_sq = 0.0;
        for i in 0..n {
            let e = h
                * (71.0 / 57600.0 * k1[i]
                    - 71.0 / 16695.0 * k3[i]
                    + 71.0 / 1920.0 * k4[i]
                    - 17253.0 / 339200.0 * k5[i]
                    + 22.0 / 525.0 * k6[i]
                    - 1.0 / 40.0 * k7[i]);
            let sc = atol + rtol * y[i].abs().max(y_next[i].abs());
            err_sq += (e / sc) * (e / sc);
        }
        let err = (err_sq / (n.max(1) as f64)).sqrt();

        if !err.is_finite() {
            let next_h = h.abs() * 0.25;
            if next_h <= 1e-12 {
                break;
            }
            h = dir * next_h;
            continue;
        }

        if err <= 1.0 {
            t += h;
            y = y_next;
            k1 = k7;
            ts.push(t);
            for i in 0..n {
                cols[i].push(y[i]);
            }
        }

        let factor = if err == 0.0 {
            5.0
        } else {
            (0.9 * err.powf(-0.2)).clamp(0.2, 5.0)
        };
        h = dir * (h.abs() * factor).max(1e-12);
    }

    OdeSolution {
        t: ts,
        n_vars: n,
        cols,
    }
}

// ============================================================================
// C ABI Exports & JIT Symbol Table (`stdlib/ode/ode.sci`)
// ============================================================================

use sciscript_rt::{sci_release, sci_runtime_error, SciVec};

/// Callback signature matching any compiled SciScript `fn(float[s], Vec<float, N>) -> Vec<float, N>`.
pub type OdeRhsFn = extern "C" fn(t: f64, y: *mut SciVec) -> *mut SciVec;

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ode_solve_rk45(
    rhs: OdeRhsFn,
    y0_ptr: *mut SciVec,
    t0: f64,
    t1: f64,
    rtol: f64,
    atol: f64,
) -> *mut OdeSolution {
    if y0_ptr.is_null() {
        sci_runtime_error("null initial state vector `y0` in `ode.solve`");
        return Box::into_raw(Box::new(OdeSolution {
            t: Vec::new(),
            cols: Vec::new(),
            n_vars: 0,
        }));
    }
    let y0 = unsafe { (*y0_ptr).as_slice() };
    let sol = solve_rk45(
        |t_eval, state| {
            let y_box = SciVec::from_vec(state.to_vec());
            let dy_box = rhs(t_eval, y_box);
            let res = if dy_box.is_null() {
                vec![0.0; state.len()]
            } else {
                let s = unsafe { (*dy_box).as_slice() };
                if s.len() != state.len() {
                    sci_runtime_error(&format!(
                        "ODE rhs returned vector of length {}, expected {}",
                        s.len(),
                        state.len()
                    ));
                    vec![0.0; state.len()]
                } else {
                    s.to_vec()
                }
            };
            sci_release(dy_box as *mut u8);
            sci_release(y_box as *mut u8);
            res
        },
        y0,
        t0,
        t1,
        rtol,
        atol,
    );
    Box::into_raw(Box::new(sol))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ode_sol_free(sol: *mut OdeSolution) {
    if !sol.is_null() {
        unsafe { drop(Box::from_raw(sol)) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ode_sol_t(sol: *mut OdeSolution) -> *mut SciVec {
    if sol.is_null() {
        sci_runtime_error("null OdeSolution pointer in `.t`");
        return SciVec::from_vec(Vec::new());
    }
    let s = unsafe { &*sol };
    SciVec::from_vec(s.t.clone())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ode_sol_col(sol: *mut OdeSolution, col: i64) -> *mut SciVec {
    if sol.is_null() {
        sci_runtime_error("null OdeSolution pointer in `.y[col]`");
        return SciVec::from_vec(Vec::new());
    }
    let s = unsafe { &*sol };
    let idx = if col < 0 {
        s.n_vars as i64 + col
    } else {
        col
    };
    if idx < 0 || (idx as usize) >= s.n_vars {
        sci_runtime_error(&format!(
            "ODE state column {col} out of bounds for {} state variables",
            s.n_vars
        ));
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(s.cols[idx as usize].clone())
}

pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_ode_solve_rk45", sci_ode_solve_rk45 as *const u8),
        ("sci_ode_sol_free", sci_ode_sol_free as *const u8),
        ("sci_ode_sol_t", sci_ode_sol_t as *const u8),
        ("sci_ode_sol_col", sci_ode_sol_col as *const u8),
    ]
}
