//! Pure-Rust SLSQP constrained nonlinear optimization for SciScript (`std.optimization`).
//!
//! Uses the engineering sign convention:
//! - Inequality constraints: `g(x) <= 0`
//! - Equality constraints:   `h(x) == 0`
//! - Box bounds:             `lower <= x[i] <= upper`

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use sciscript_rt::{
    sci_obj_vec_new, sci_obj_vec_set, sci_release, sci_runtime_error, sci_tuple_get_f64,
    sci_tuple_get_i64, sci_tuple_get_ptr, sci_tuple_get_raw_ptr, sci_tuple_new, sci_tuple_set_f64,
    sci_tuple_set_i64, sci_tuple_set_ptr, SciObjVec, SciStr, SciTuple, SciVec,
};
use slsqp::{FailStatus, StopTols, SuccessStatus};

/// Pure-Rust SLSQP configuration.
#[derive(Clone, Debug)]
pub struct SlsqpConfig {
    pub ftol: f64,
    pub xtol: f64,
    pub max_iter: usize,
    pub fd_step: f64,
}

impl Default for SlsqpConfig {
    fn default() -> Self {
        Self {
            ftol: 1e-6,
            xtol: 1e-8,
            max_iter: 200,
            fd_step: 1e-7,
        }
    }
}

/// Pure-Rust constraint specification (`g(x) <= 0` for inequality, `h(x) == 0` for equality).
pub struct ConstraintSpec<'a> {
    pub func: Box<dyn Fn(&[f64]) -> f64 + 'a>,
    pub grad: Option<Box<dyn Fn(&[f64]) -> Result<Vec<f64>, String> + 'a>>,
    pub tol: f64,
}

/// Optimization result returned by [`solve_slsqp`] and exposed to SciScript as `OptResult`.
#[derive(Clone, Debug)]
pub struct OptResult {
    pub x: Vec<f64>,
    pub fun: f64,
    pub success: bool,
    pub iterations: i64,
    pub nfev: i64,
    pub message: String,
}

impl OptResult {
    fn failure(x: Vec<f64>, fun: f64, iterations: i64, nfev: i64, msg: impl Into<String>) -> Self {
        Self {
            x,
            fun,
            success: false,
            iterations,
            nfev,
            message: msg.into(),
        }
    }
}

/// Computes a bound-respecting finite-difference gradient of `f` at `x`:
/// - Central differences `(f(x + h e_i) - f(x - h e_i)) / (2h)` when interior.
/// - Forward difference when `x[i] - h < lb[i]`.
/// - Backward difference when `x[i] + h > ub[i]`.
/// - Shrinks `h` on narrow boxes; returns `0.0` for fixed variables (`lb[i] == ub[i]`).
fn finite_diff_grad(
    f: &dyn Fn(&[f64]) -> f64,
    x: &[f64],
    f_x: f64,
    bounds: &[(f64, f64)],
    fd_step: f64,
    out: &mut [f64],
) {
    let n = x.len();
    let mut x_pert = x.to_vec();
    for i in 0..n {
        let (lb, ub) = bounds[i];
        let span = ub - lb;
        if span == 0.0 {
            out[i] = 0.0;
            continue;
        }
        let mut h = fd_step * (1.0 + x[i].abs());
        if span.is_finite() && h > 0.25 * span {
            h = 0.25 * span;
        }
        if h <= 0.0 {
            out[i] = 0.0;
            continue;
        }

        let can_plus = !ub.is_finite() || x[i] + h <= ub;
        let can_minus = !lb.is_finite() || x[i] - h >= lb;

        if can_plus && can_minus {
            x_pert[i] = x[i] + h;
            let fp = f(&x_pert);
            x_pert[i] = x[i] - h;
            let fm = f(&x_pert);
            x_pert[i] = x[i];
            out[i] = (fp - fm) / (2.0 * h);
        } else if can_plus {
            x_pert[i] = x[i] + h;
            let fp = f(&x_pert);
            x_pert[i] = x[i];
            out[i] = (fp - f_x) / h;
        } else if can_minus {
            x_pert[i] = x[i] - h;
            let fm = f(&x_pert);
            x_pert[i] = x[i];
            out[i] = (f_x - fm) / h;
        } else {
            // Very narrow interval around x[i]: evaluate at the two endpoints.
            let dx = ub - lb;
            if dx > 0.0 {
                x_pert[i] = ub;
                let fp = f(&x_pert);
                x_pert[i] = lb;
                let fm = f(&x_pert);
                x_pert[i] = x[i];
                out[i] = (fp - fm) / dx;
            } else {
                out[i] = 0.0;
            }
        }
    }
}

fn make_constraint_fn<'a>(
    spec: &'a ConstraintSpec<'a>,
    bounds: &'a [(f64, f64)],
    fd_step: f64,
    sign: f64,
    shift: f64,
    error: Rc<RefCell<Option<String>>>,
) -> Box<dyn Fn(&[f64], Option<&mut [f64]>, &mut ()) -> f64 + 'a> {
    Box::new(move |x: &[f64], gradient: Option<&mut [f64]>, _user_data: &mut ()| -> f64 {
        let raw_val = (spec.func)(x);
        let val = sign * raw_val - shift;
        if let Some(g_out) = gradient {
            if let Some(grad_fn) = &spec.grad {
                match grad_fn(x) {
                    Ok(gv) => {
                        if gv.len() != g_out.len() {
                            let mut err = error.borrow_mut();
                            if err.is_none() {
                                *err = Some(format!(
                                    "constraint gradient returned length {}, expected {}",
                                    gv.len(),
                                    g_out.len()
                                ));
                            }
                            g_out.fill(0.0);
                        } else {
                            for (dst, &src) in g_out.iter_mut().zip(gv.iter()) {
                                *dst = sign * src;
                            }
                        }
                    }
                    Err(msg) => {
                        let mut err = error.borrow_mut();
                        if err.is_none() {
                            *err = Some(msg);
                        }
                        g_out.fill(0.0);
                    }
                }
            } else {
                let f_raw = |xp: &[f64]| (spec.func)(xp);
                finite_diff_grad(&f_raw, x, raw_val, bounds, fd_step, g_out);
                if sign < 0.0 {
                    for v in g_out.iter_mut() {
                        *v = -*v;
                    }
                }
            }
        }
        val
    })
}

/// Core pure-Rust SLSQP solver with comprehensive validation, bound-respecting finite differences,
/// equality constraint support, and post-solve feasibility verification.
pub fn solve_slsqp<'a, F, G>(
    objective: F,
    grad: Option<G>,
    x0: &[f64],
    bounds: Option<&[(f64, f64)]>,
    ineq: &[ConstraintSpec<'a>],
    eq: &[ConstraintSpec<'a>],
    cfg: SlsqpConfig,
) -> OptResult
where
    F: Fn(&[f64]) -> f64,
    G: Fn(&[f64]) -> Result<Vec<f64>, String>,
{
    let n = x0.len();
    if n == 0 {
        return OptResult::failure(Vec::new(), f64::NAN, 0, 0, "initial guess x0 must not be empty");
    }
    for (i, &v) in x0.iter().enumerate() {
        if !v.is_finite() {
            return OptResult::failure(
                x0.to_vec(),
                f64::NAN,
                0,
                0,
                format!("initial guess x0[{i}] is not finite ({v})"),
            );
        }
    }
    if cfg.max_iter == 0 {
        return OptResult::failure(x0.to_vec(), f64::NAN, 0, 0, "max_iter must be positive");
    }
    if !cfg.fd_step.is_finite() || cfg.fd_step <= 0.0 {
        return OptResult::failure(
            x0.to_vec(),
            f64::NAN,
            0,
            0,
            format!("fd_step must be positive and finite, got {}", cfg.fd_step),
        );
    }
    if !cfg.ftol.is_finite() || cfg.ftol < 0.0 {
        return OptResult::failure(
            x0.to_vec(),
            f64::NAN,
            0,
            0,
            format!("ftol must be non-negative and finite, got {}", cfg.ftol),
        );
    }
    if !cfg.xtol.is_finite() || cfg.xtol < 0.0 {
        return OptResult::failure(
            x0.to_vec(),
            f64::NAN,
            0,
            0,
            format!("xtol must be non-negative and finite, got {}", cfg.xtol),
        );
    }

    // Validate and normalize box bounds
    let eff_bounds: Vec<(f64, f64)> = match bounds {
        Some(bs) if !bs.is_empty() => {
            if bs.len() != n {
                return OptResult::failure(
                    x0.to_vec(),
                    f64::NAN,
                    0,
                    0,
                    format!(
                        "bounds length ({}) does not match x0 length ({n})",
                        bs.len()
                    ),
                );
            }
            for (i, &(lb, ub)) in bs.iter().enumerate() {
                if lb.is_nan() || ub.is_nan() {
                    return OptResult::failure(
                        x0.to_vec(),
                        f64::NAN,
                        0,
                        0,
                        format!("bounds[{i}] contains NaN"),
                    );
                }
                if lb > ub {
                    return OptResult::failure(
                        x0.to_vec(),
                        f64::NAN,
                        0,
                        0,
                        format!("invalid bounds at index {i}: lower ({lb}) > upper ({ub})"),
                    );
                }
            }
            bs.to_vec()
        }
        _ => vec![(f64::NEG_INFINITY, f64::INFINITY); n],
    };

    for (i, c) in ineq.iter().enumerate() {
        if !c.tol.is_finite() || c.tol < 0.0 {
            return OptResult::failure(
                x0.to_vec(),
                f64::NAN,
                0,
                0,
                format!("inequality constraint {i} has invalid tolerance {}", c.tol),
            );
        }
    }
    for (i, c) in eq.iter().enumerate() {
        if !c.tol.is_finite() || c.tol < 0.0 {
            return OptResult::failure(
                x0.to_vec(),
                f64::NAN,
                0,
                0,
                format!("equality constraint {i} has invalid tolerance {}", c.tol),
            );
        }
    }

    // Clamp starting point cleanly into box bounds
    let x_start: Vec<f64> = x0
        .iter()
        .zip(eff_bounds.iter())
        .map(|(&v, &(lb, ub))| v.clamp(lb, ub))
        .collect();

    let nfev = Rc::new(Cell::new(0i64));
    let iterations = Rc::new(Cell::new(0i64));
    let cb_error: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));

    // Special case: all variables are fixed (`lb[i] == ub[i]` for all i).
    // Evaluate directly without invoking SLSQP's QP subproblem on a 0-DOF box.
    if eff_bounds.iter().all(|&(lb, ub)| lb == ub) {
        let f_val = objective(&x_start);
        nfev.set(1);
        let (feasible, viol_msg) = check_feasibility(&x_start, &eff_bounds, ineq, eq);
        if !f_val.is_finite() {
            return OptResult::failure(x_start, f_val, 0, 1, "objective returned non-finite value");
        }
        if !feasible {
            return OptResult::failure(x_start, f_val, 0, 1, viol_msg);
        }
        return OptResult {
            x: x_start,
            fun: f_val,
            success: true,
            iterations: 0,
            nfev: 1,
            message: "all variables fixed within feasible bounds".into(),
        };
    }

    // Build compiled SLSQP inequality list:
    // - Each inequality constraint `g(x) <= 0` with tolerance `tol`: `g(x) - tol <= 0`.
    // - Each equality constraint `h(x) == 0` with tolerance `tol`:
    //   `h(x) - eff_tol <= 0` and `-h(x) - eff_tol <= 0` (`eff_tol = tol.max(1e-9)` avoids LICQ degeneracy).
    let mut compiled_cons = Vec::with_capacity(ineq.len() + 2 * eq.len());
    for c in ineq {
        compiled_cons.push(make_constraint_fn(
            c,
            &eff_bounds,
            cfg.fd_step,
            1.0,
            c.tol,
            Rc::clone(&cb_error),
        ));
    }
    for c in eq {
        let eff_tol = c.tol.max(1e-9);
        compiled_cons.push(make_constraint_fn(
            c,
            &eff_bounds,
            cfg.fd_step,
            1.0,
            eff_tol,
            Rc::clone(&cb_error),
        ));
        compiled_cons.push(make_constraint_fn(
            c,
            &eff_bounds,
            cfg.fd_step,
            -1.0,
            eff_tol,
            Rc::clone(&cb_error),
        ));
    }

    let nfev_obj = Rc::clone(&nfev);
    let iters_obj = Rc::clone(&iterations);
    let err_obj = Rc::clone(&cb_error);
    let bounds_ref = &eff_bounds;
    let fd_step = cfg.fd_step;

    let obj_eval = |x: &[f64], gradient: Option<&mut [f64]>, _user_data: &mut ()| -> f64 {
        let f_val = objective(x);
        nfev_obj.set(nfev_obj.get() + 1);
        if let Some(g_out) = gradient {
            iters_obj.set(iters_obj.get() + 1);
            if let Some(grad_fn) = &grad {
                match grad_fn(x) {
                    Ok(gv) => {
                        if gv.len() != g_out.len() {
                            let mut err = err_obj.borrow_mut();
                            if err.is_none() {
                                *err = Some(format!(
                                    "objective gradient returned length {}, expected {}",
                                    gv.len(),
                                    g_out.len()
                                ));
                            }
                            g_out.fill(0.0);
                        } else {
                            g_out.copy_from_slice(&gv);
                        }
                    }
                    Err(msg) => {
                        let mut err = err_obj.borrow_mut();
                        if err.is_none() {
                            *err = Some(msg);
                        }
                        g_out.fill(0.0);
                    }
                }
            } else {
                let f_counted = |xp: &[f64]| {
                    nfev_obj.set(nfev_obj.get() + 1);
                    objective(xp)
                };
                finite_diff_grad(&f_counted, x, f_val, bounds_ref, fd_step, g_out);
            }
        }
        f_val
    };

    let stop_tols = StopTols {
        ftol_rel: cfg.ftol,
        ftol_abs: cfg.ftol,
        xtol_rel: cfg.xtol,
        xtol_abs: if cfg.xtol > 0.0 {
            vec![cfg.xtol; n]
        } else {
            Vec::new()
        },
    };

    // IMPORTANT: `slsqp 1.0.2` casts constraint callback `f_data` (`NLoptConstraintCfg<&dyn Func<U>, U>`)
    // using `nlopt_constraint_raw_callback::<F, U>`. Passing `&obj_eval as &dyn Func<()>` guarantees
    // `F == &dyn Func<()>` so the objective and constraint callback layouts match identically!
    let obj_dyn: &dyn slsqp::Func<()> = &obj_eval;
    let outcome = slsqp::minimize(
        obj_dyn,
        &x_start,
        &eff_bounds,
        &compiled_cons,
        (),
        cfg.max_iter,
        Some(stop_tols),
    );

    let total_nfev = nfev.get();
    let total_iters = iterations.get();

    if let Some(err_msg) = cb_error.borrow().clone() {
        let (x_out, fun_out) = match outcome {
            Ok((_, x, f)) | Err((_, x, f)) => (x, f),
        };
        return OptResult::failure(x_out, fun_out, total_iters, total_nfev, err_msg);
    }

    let (raw_success, x_opt, fun_opt, raw_msg) = match outcome {
        Ok((status, x, f)) => match status {
            SuccessStatus::Success => (true, x, f, "optimization converged".to_string()),
            SuccessStatus::StopValReached => (true, x, f, "stop value reached".to_string()),
            SuccessStatus::FtolReached => (true, x, f, "converged (ftol reached)".to_string()),
            SuccessStatus::XtolReached => (true, x, f, "converged (xtol reached)".to_string()),
            SuccessStatus::MaxEvalReached => (
                false,
                x,
                f,
                format!("maximum evaluations ({}) reached without convergence", cfg.max_iter),
            ),
            SuccessStatus::MaxTimeReached => (false, x, f, "maximum time reached".to_string()),
        },
        Err((status, x, f)) => match status {
            FailStatus::RoundoffLimited => (
                true,
                x,
                f,
                "converged (roundoff limited)".to_string(),
            ),
            FailStatus::Failure => (false, x, f, "SLSQP failed to converge".to_string()),
            FailStatus::InvalidArgs => (false, x, f, "SLSQP invalid arguments".to_string()),
            FailStatus::OutOfMemory => (false, x, f, "SLSQP out of memory".to_string()),
            FailStatus::ForcedStop => (false, x, f, "SLSQP forced stop".to_string()),
            FailStatus::UnexpectedError => (false, x, f, "SLSQP unexpected error".to_string()),
        },
    };

    // Guard against non-finite outputs
    if !fun_opt.is_finite() || x_opt.iter().any(|v| !v.is_finite()) {
        return OptResult::failure(
            x_opt,
            fun_opt,
            total_iters,
            total_nfev,
            "solver terminated with non-finite objective or variables",
        );
    }

    // Verify feasibility of the returned point against box bounds and all constraints
    let (feasible, viol_msg) = check_feasibility(&x_opt, &eff_bounds, ineq, eq);
    if !feasible {
        return OptResult::failure(x_opt, fun_opt, total_iters, total_nfev, viol_msg);
    }

    OptResult {
        x: x_opt,
        fun: fun_opt,
        success: raw_success,
        iterations: total_iters,
        nfev: total_nfev,
        message: raw_msg,
    }
}

fn check_feasibility(
    x: &[f64],
    bounds: &[(f64, f64)],
    ineq: &[ConstraintSpec<'_>],
    eq: &[ConstraintSpec<'_>],
) -> (bool, String) {
    let bound_tol = 1e-6;
    for (i, (&xi, &(lb, ub))) in x.iter().zip(bounds.iter()).enumerate() {
        if lb.is_finite() && xi < lb - bound_tol {
            return (
                false,
                format!("infeasible: x[{i}] = {xi} violates lower bound {lb}"),
            );
        }
        if ub.is_finite() && xi > ub + bound_tol {
            return (
                false,
                format!("infeasible: x[{i}] = {xi} violates upper bound {ub}"),
            );
        }
    }
    for (i, c) in ineq.iter().enumerate() {
        let v = (c.func)(x);
        let tol = c.tol.max(1e-6);
        if !v.is_finite() || v > tol {
            return (
                false,
                format!("infeasible: inequality constraint {i} violated (g(x) = {v:.3e} > {tol:.3e})"),
            );
        }
    }
    for (i, c) in eq.iter().enumerate() {
        let v = (c.func)(x);
        let tol = c.tol.max(1e-6);
        if !v.is_finite() || v.abs() > tol {
            return (
                false,
                format!(
                    "infeasible: equality constraint {i} violated (|h(x)| = {:.3e} > {tol:.3e})",
                    v.abs()
                ),
            );
        }
    }
    (true, String::new())
}

// ============================================================================
// C ABI Exports & JIT Symbol Table (`stdlib/optimization/optimization.sci`)
// ============================================================================

/// SciScript scalar objective/constraint callback: `fn(Vec<float, ?>) -> float`.
pub type ScalarFn = extern "C" fn(x: *mut SciVec) -> f64;
/// SciScript vector gradient callback: `fn(Vec<float, ?>) -> Vec<float, ?>`.
pub type GradFn = extern "C" fn(x: *mut SciVec) -> *mut SciVec;

fn call_scalar_fn(f: ScalarFn, x: &[f64]) -> f64 {
    let x_box = SciVec::from_vec(x.to_vec());
    let val = f(x_box);
    sci_release(x_box as *mut u8);
    val
}

fn call_grad_fn(g: GradFn, x: &[f64]) -> Result<Vec<f64>, String> {
    let x_box = SciVec::from_vec(x.to_vec());
    let g_box = g(x_box);
    sci_release(x_box as *mut u8);
    if g_box.is_null() {
        return Err("gradient callback returned null vector".into());
    }
    let out = unsafe { (*g_box).as_slice().to_vec() };
    sci_release(g_box as *mut u8);
    Ok(out)
}

unsafe fn extract_option_grad(opt: *mut SciTuple) -> Option<GradFn> {
    if opt.is_null() {
        return None;
    }
    let tag = sci_tuple_get_i64(opt, 0);
    if tag == 0 {
        return None;
    }
    let raw = sci_tuple_get_raw_ptr(opt, 1);
    if raw.is_null() {
        return None;
    }
    Some(unsafe { std::mem::transmute::<*mut u8, GradFn>(raw) })
}

unsafe fn extract_bounds(bounds_ptr: *mut SciObjVec) -> Result<Vec<(f64, f64)>, String> {
    if bounds_ptr.is_null() {
        return Ok(Vec::new());
    }
    let elems = unsafe { (*bounds_ptr).as_slice() };
    let mut out = Vec::with_capacity(elems.len());
    for (i, &p) in elems.iter().enumerate() {
        if p.is_null() {
            return Err(format!("null bound tuple at index {i}"));
        }
        let tup = p as *mut SciTuple;
        let lb = sci_tuple_get_f64(tup, 0);
        let ub = sci_tuple_get_f64(tup, 1);
        out.push((lb, ub));
    }
    Ok(out)
}

unsafe fn extract_constraints(list_ptr: *mut SciObjVec) -> Result<Vec<ConstraintSpec<'static>>, String> {
    if list_ptr.is_null() {
        return Ok(Vec::new());
    }
    let elems = unsafe { (*list_ptr).as_slice() };
    let mut out = Vec::with_capacity(elems.len());
    for (i, &p) in elems.iter().enumerate() {
        if p.is_null() {
            return Err(format!("null Constraint struct at index {i}"));
        }
        let tup = p as *mut SciTuple;
        // Constraint layout: slot 0 = func (RawPtr), slot 1 = grad (Option<fn> Ptr), slot 2 = tol (F64)
        let func_raw = sci_tuple_get_raw_ptr(tup, 0);
        if func_raw.is_null() {
            return Err(format!("null function pointer in Constraint[{i}]"));
        }
        let func_fn: ScalarFn = unsafe { std::mem::transmute::<*mut u8, ScalarFn>(func_raw) };

        let grad_opt_ptr = sci_tuple_get_ptr(tup, 1) as *mut SciTuple;
        let grad_fn = unsafe { extract_option_grad(grad_opt_ptr) };
        sci_release(grad_opt_ptr as *mut u8);

        let tol = sci_tuple_get_f64(tup, 2);

        let grad_box: Option<Box<dyn Fn(&[f64]) -> Result<Vec<f64>, String>>> =
            grad_fn.map(|gf| {
                Box::new(move |x: &[f64]| call_grad_fn(gf, x))
                    as Box<dyn Fn(&[f64]) -> Result<Vec<f64>, String>>
            });

        out.push(ConstraintSpec {
            func: Box::new(move |x: &[f64]| call_scalar_fn(func_fn, x)),
            grad: grad_box,
            tol,
        });
    }
    Ok(out)
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_opt_slsqp(
    objective: ScalarFn,
    x0_ptr: *mut SciVec,
    grad_opt_ptr: *mut SciTuple,
    bounds_ptr: *mut SciObjVec,
    ineq_ptr: *mut SciObjVec,
    eq_ptr: *mut SciObjVec,
    ftol: f64,
    xtol: f64,
    max_iter: i64,
    fd_step: f64,
) -> *mut OptResult {
    if x0_ptr.is_null() {
        return Box::into_raw(Box::new(OptResult::failure(
            Vec::new(),
            f64::NAN,
            0,
            0,
            "null initial guess vector `x0` in `optimization.slsqp`",
        )));
    }
    let x0 = unsafe { (*x0_ptr).as_slice() };

    if max_iter <= 0 {
        return Box::into_raw(Box::new(OptResult::failure(
            x0.to_vec(),
            f64::NAN,
            0,
            0,
            format!("max_iter must be positive, got {max_iter}"),
        )));
    }

    let obj_grad_fn = unsafe { extract_option_grad(grad_opt_ptr) };

    let bounds = match unsafe { extract_bounds(bounds_ptr) } {
        Ok(b) => b,
        Err(msg) => {
            return Box::into_raw(Box::new(OptResult::failure(
                x0.to_vec(),
                f64::NAN,
                0,
                0,
                msg,
            )));
        }
    };

    let ineq_cons = match unsafe { extract_constraints(ineq_ptr) } {
        Ok(c) => c,
        Err(msg) => {
            return Box::into_raw(Box::new(OptResult::failure(
                x0.to_vec(),
                f64::NAN,
                0,
                0,
                msg,
            )));
        }
    };

    let eq_cons = match unsafe { extract_constraints(eq_ptr) } {
        Ok(c) => c,
        Err(msg) => {
            return Box::into_raw(Box::new(OptResult::failure(
                x0.to_vec(),
                f64::NAN,
                0,
                0,
                msg,
            )));
        }
    };

    let cfg = SlsqpConfig {
        ftol,
        xtol,
        max_iter: max_iter as usize,
        fd_step,
    };

    let grad_cb: Option<Box<dyn Fn(&[f64]) -> Result<Vec<f64>, String>>> =
        obj_grad_fn.map(|gf| {
            Box::new(move |x: &[f64]| call_grad_fn(gf, x))
                as Box<dyn Fn(&[f64]) -> Result<Vec<f64>, String>>
        });

    let bounds_opt = if bounds.is_empty() {
        None
    } else {
        Some(bounds.as_slice())
    };

    let res = solve_slsqp(
        |x| call_scalar_fn(objective, x),
        grad_cb,
        x0,
        bounds_opt,
        &ineq_cons,
        &eq_cons,
        cfg,
    );

    Box::into_raw(Box::new(res))
}

/// Bundled evaluation output (primal values + optional analytical derivatives) for `solve_slsqp_problem`.
#[derive(Clone, Debug)]
pub struct EvalData {
    pub fun: f64,
    pub grad: Option<Vec<f64>>,
    pub ineq: Vec<f64>,
    pub ineq_jac: Option<Vec<Vec<f64>>>,
    pub eq: Vec<f64>,
    pub eq_jac: Option<Vec<Vec<f64>>>,
}

#[derive(Clone, Debug)]
struct ResolvedGrads {
    grad: Vec<f64>,
    ineq_jac: Vec<Vec<f64>>,
    eq_jac: Vec<Vec<f64>>,
}

struct ProblemCache {
    last_x: Vec<f64>,
    last_eval: Option<EvalData>,
    last_grad_x: Vec<f64>,
    last_grad: Option<Result<ResolvedGrads, String>>,
    nfev: i64,
}

/// Coupled SLSQP solver that evaluates `eval(x) -> EvalData` at most once per unique `x`
/// and reuses its primal values and derivatives across the objective and all constraints.
pub fn solve_slsqp_problem<E>(
    eval: E,
    x0: &[f64],
    bounds: Option<&[(f64, f64)]>,
    ineq_tol: f64,
    eq_tol: f64,
    cfg: SlsqpConfig,
) -> OptResult
where
    E: Fn(&[f64]) -> Result<EvalData, String>,
{
    let n = x0.len();
    if n == 0 {
        return OptResult::failure(Vec::new(), f64::NAN, 0, 0, "initial guess x0 must not be empty");
    }
    for (i, &v) in x0.iter().enumerate() {
        if !v.is_finite() {
            return OptResult::failure(
                x0.to_vec(),
                f64::NAN,
                0,
                0,
                format!("initial guess x0[{i}] is not finite ({v})"),
            );
        }
    }
    if !ineq_tol.is_finite() || ineq_tol < 0.0 {
        return OptResult::failure(
            x0.to_vec(),
            f64::NAN,
            0,
            0,
            format!("ineq_tol must be finite and non-negative, got {ineq_tol}"),
        );
    }
    if !eq_tol.is_finite() || eq_tol < 0.0 {
        return OptResult::failure(
            x0.to_vec(),
            f64::NAN,
            0,
            0,
            format!("eq_tol must be finite and non-negative, got {eq_tol}"),
        );
    }

    let eff_bounds: Vec<(f64, f64)> = match bounds {
        Some(b) if !b.is_empty() => {
            if b.len() != n {
                return OptResult::failure(
                    x0.to_vec(),
                    f64::NAN,
                    0,
                    0,
                    format!("bounds length ({}) does not match x0 length ({n})", b.len()),
                );
            }
            for (i, &(lb, ub)) in b.iter().enumerate() {
                if lb.is_nan() || ub.is_nan() || lb > ub {
                    return OptResult::failure(
                        x0.to_vec(),
                        f64::NAN,
                        0,
                        0,
                        format!("invalid bounds at index {i}: ({lb}, {ub})"),
                    );
                }
            }
            b.to_vec()
        }
        _ => vec![(f64::NEG_INFINITY, f64::INFINITY); n],
    };

    // Initial evaluation discovers `m_ineq` and `m_eq` and seeds the primal cache.
    let init_eval = match eval(x0) {
        Ok(e) => e,
        Err(msg) => return OptResult::failure(x0.to_vec(), f64::NAN, 0, 1, msg),
    };
    let m_ineq = init_eval.ineq.len();
    let m_eq = init_eval.eq.len();

    let cache = Rc::new(RefCell::new(ProblemCache {
        last_x: x0.to_vec(),
        last_eval: Some(init_eval),
        last_grad_x: Vec::new(),
        last_grad: None,
        nfev: 1,
    }));

    let eval_rc = Rc::new(eval);

    let get_primal = Rc::new({
        let cache = Rc::clone(&cache);
        let eval_rc = Rc::clone(&eval_rc);
        move |x: &[f64]| -> Result<EvalData, String> {
            {
                let c = cache.borrow();
                if c.last_x == x {
                    if let Some(ref e) = c.last_eval {
                        return Ok(e.clone());
                    }
                }
            }
            let e = eval_rc(x)?;
            if e.ineq.len() != m_ineq {
                return Err(format!(
                    "problem eval returned {} inequality constraints, expected {m_ineq}",
                    e.ineq.len()
                ));
            }
            if e.eq.len() != m_eq {
                return Err(format!(
                    "problem eval returned {} equality constraints, expected {m_eq}",
                    e.eq.len()
                ));
            }
            let mut c = cache.borrow_mut();
            c.last_x.clear();
            c.last_x.extend_from_slice(x);
            c.last_eval = Some(e.clone());
            c.nfev += 1;
            Ok(e)
        }
    });

    let get_grad = Rc::new({
        let cache = Rc::clone(&cache);
        let eval_rc = Rc::clone(&eval_rc);
        let get_primal = Rc::clone(&get_primal);
        let eff_bounds = eff_bounds.clone();
        let fd_step = cfg.fd_step;
        move |x: &[f64]| -> Result<ResolvedGrads, String> {
            {
                let c = cache.borrow();
                if c.last_grad_x == x {
                    if let Some(ref g) = c.last_grad {
                        return g.clone();
                    }
                }
            }
            let base_eval = get_primal(x)?;
            let need_obj = base_eval.grad.is_none();
            let need_ineq = m_ineq > 0 && base_eval.ineq_jac.is_none();
            let need_eq = m_eq > 0 && base_eval.eq_jac.is_none();

            let res: Result<ResolvedGrads, String> = if !need_obj && !need_ineq && !need_eq {
                Ok(ResolvedGrads {
                    grad: base_eval.grad.unwrap_or_default(),
                    ineq_jac: base_eval.ineq_jac.unwrap_or_default(),
                    eq_jac: base_eval.eq_jac.unwrap_or_default(),
                })
            } else {
                // Bound-respecting finite differences of `eval(x)` for any omitted derivatives.
                let mut g_obj = base_eval.grad.clone().unwrap_or_else(|| vec![0.0; n]);
                let mut j_ineq = base_eval
                    .ineq_jac
                    .clone()
                    .unwrap_or_else(|| vec![vec![0.0; n]; m_ineq]);
                let mut j_eq = base_eval
                    .eq_jac
                    .clone()
                    .unwrap_or_else(|| vec![vec![0.0; n]; m_eq]);
                let mut x_pert = x.to_vec();
                let mut err: Option<String> = None;

                for i in 0..n {
                    let (lb, ub) = eff_bounds[i];
                    let span = ub - lb;
                    let mut h = fd_step * (1.0 + x[i].abs());
                    if span.is_finite() && h > 0.25 * span {
                        h = 0.25 * span;
                    }
                    if h <= 0.0 {
                        continue;
                    }
                    let can_plus = !ub.is_finite() || x[i] + h <= ub;
                    let can_minus = !lb.is_finite() || x[i] - h >= lb;

                    let eval_at = |xp: &[f64]| -> Result<EvalData, String> {
                        cache.borrow_mut().nfev += 1;
                        eval_rc(xp)
                    };

                    if can_plus && can_minus {
                        x_pert[i] = x[i] + h;
                        let ep = match eval_at(&x_pert) {
                            Ok(e) => e,
                            Err(m) => {
                                err = Some(m);
                                break;
                            }
                        };
                        x_pert[i] = x[i] - h;
                        let em = match eval_at(&x_pert) {
                            Ok(e) => e,
                            Err(m) => {
                                err = Some(m);
                                break;
                            }
                        };
                        x_pert[i] = x[i];
                        let inv = 1.0 / (2.0 * h);
                        if need_obj {
                            g_obj[i] = (ep.fun - em.fun) * inv;
                        }
                        if need_ineq {
                            for k in 0..m_ineq {
                                j_ineq[k][i] = (ep.ineq[k] - em.ineq[k]) * inv;
                            }
                        }
                        if need_eq {
                            for k in 0..m_eq {
                                j_eq[k][i] = (ep.eq[k] - em.eq[k]) * inv;
                            }
                        }
                    } else if can_plus {
                        x_pert[i] = x[i] + h;
                        let ep = match eval_at(&x_pert) {
                            Ok(e) => e,
                            Err(m) => {
                                err = Some(m);
                                break;
                            }
                        };
                        x_pert[i] = x[i];
                        let inv = 1.0 / h;
                        if need_obj {
                            g_obj[i] = (ep.fun - base_eval.fun) * inv;
                        }
                        if need_ineq {
                            for k in 0..m_ineq {
                                j_ineq[k][i] = (ep.ineq[k] - base_eval.ineq[k]) * inv;
                            }
                        }
                        if need_eq {
                            for k in 0..m_eq {
                                j_eq[k][i] = (ep.eq[k] - base_eval.eq[k]) * inv;
                            }
                        }
                    } else if can_minus {
                        x_pert[i] = x[i] - h;
                        let em = match eval_at(&x_pert) {
                            Ok(e) => e,
                            Err(m) => {
                                err = Some(m);
                                break;
                            }
                        };
                        x_pert[i] = x[i];
                        let inv = 1.0 / h;
                        if need_obj {
                            g_obj[i] = (base_eval.fun - em.fun) * inv;
                        }
                        if need_ineq {
                            for k in 0..m_ineq {
                                j_ineq[k][i] = (base_eval.ineq[k] - em.ineq[k]) * inv;
                            }
                        }
                        if need_eq {
                            for k in 0..m_eq {
                                j_eq[k][i] = (base_eval.eq[k] - em.eq[k]) * inv;
                            }
                        }
                    }
                }
                if let Some(m) = err {
                    Err(m)
                } else {
                    Ok(ResolvedGrads {
                        grad: g_obj,
                        ineq_jac: j_ineq,
                        eq_jac: j_eq,
                    })
                }
            };

            let mut c = cache.borrow_mut();
            c.last_grad_x.clear();
            c.last_grad_x.extend_from_slice(x);
            c.last_grad = Some(res.clone());
            res
        }
    });

    let get_primal_rc = get_primal;
    let get_grad_rc = get_grad;

    let obj_fn = {
        let gp = Rc::clone(&get_primal_rc);
        move |x: &[f64]| gp(x).map(|e| e.fun).unwrap_or(f64::NAN)
    };
    let obj_grad = {
        let gg = Rc::clone(&get_grad_rc);
        move |x: &[f64]| gg(x).map(|g| g.grad)
    };

    let mut ineq_specs: Vec<ConstraintSpec<'_>> = Vec::with_capacity(m_ineq);
    for k in 0..m_ineq {
        let gp = Rc::clone(&get_primal_rc);
        let gg = Rc::clone(&get_grad_rc);
        ineq_specs.push(ConstraintSpec {
            func: Box::new(move |x: &[f64]| gp(x).map(|e| e.ineq[k]).unwrap_or(f64::NAN)),
            grad: Some(Box::new(move |x: &[f64]| {
                gg(x).and_then(|g| {
                    g.ineq_jac.get(k).cloned().ok_or_else(|| {
                        format!("ineq_jac has {} rows, expected at least {}", g.ineq_jac.len(), k + 1)
                    })
                })
            })),
            tol: ineq_tol,
        });
    }

    let mut eq_specs: Vec<ConstraintSpec<'_>> = Vec::with_capacity(m_eq);
    for k in 0..m_eq {
        let gp = Rc::clone(&get_primal_rc);
        let gg = Rc::clone(&get_grad_rc);
        eq_specs.push(ConstraintSpec {
            func: Box::new(move |x: &[f64]| gp(x).map(|e| e.eq[k]).unwrap_or(f64::NAN)),
            grad: Some(Box::new(move |x: &[f64]| {
                gg(x).and_then(|g| {
                    g.eq_jac.get(k).cloned().ok_or_else(|| {
                        format!("eq_jac has {} rows, expected at least {}", g.eq_jac.len(), k + 1)
                    })
                })
            })),
            tol: eq_tol,
        });
    }

    let mut res = solve_slsqp(
        obj_fn,
        Some(obj_grad),
        x0,
        bounds,
        &ineq_specs,
        &eq_specs,
        cfg,
    );
    res.nfev = cache.borrow().nfev;
    res
}

/// SciScript coupled evaluation callback: `fn(Vec<float, ?>) -> Eval`.
pub type EvalFn = extern "C" fn(x: *mut SciVec) -> *mut SciTuple;

fn extract_jac_rows(obj_vec: *mut SciObjVec) -> Vec<Vec<f64>> {
    if obj_vec.is_null() {
        return Vec::new();
    }
    let elems = unsafe { (*obj_vec).as_slice() };
    let mut rows = Vec::with_capacity(elems.len());
    for &p in elems {
        if p.is_null() {
            rows.push(Vec::new());
        } else {
            let v = p as *mut SciVec;
            rows.push(unsafe { (*v).as_slice().to_vec() });
        }
    }
    rows
}

fn extract_option_vec(opt: *mut SciTuple) -> Option<Vec<f64>> {
    if opt.is_null() {
        return None;
    }
    if sci_tuple_get_i64(opt, 0) == 0 {
        return None;
    }
    let v_ptr = sci_tuple_get_ptr(opt, 1) as *mut SciVec;
    if v_ptr.is_null() {
        return None;
    }
    let out = unsafe { (*v_ptr).as_slice().to_vec() };
    sci_release(v_ptr as *mut u8);
    Some(out)
}

fn extract_option_jac(opt: *mut SciTuple) -> Option<Vec<Vec<f64>>> {
    if opt.is_null() {
        return None;
    }
    if sci_tuple_get_i64(opt, 0) == 0 {
        return None;
    }
    let v_ptr = sci_tuple_get_ptr(opt, 1) as *mut SciObjVec;
    if v_ptr.is_null() {
        return None;
    }
    let out = extract_jac_rows(v_ptr);
    sci_release(v_ptr as *mut u8);
    Some(out)
}

fn call_eval_fn(f: EvalFn, x: &[f64]) -> Result<EvalData, String> {
    let x_box = SciVec::from_vec(x.to_vec());
    let tup = f(x_box);
    sci_release(x_box as *mut u8);
    if tup.is_null() {
        return Err("problem eval callback returned null Eval".into());
    }
    // Eval layout (6 slots):
    // 0: fun (F64)
    // 1: grad (Option<Vec<float, ?>> Ptr)
    // 2: ineq (Vec<float, ?> Ptr)
    // 3: ineq_jac (Option<Vec<Vec<float, ?>, ?>> Ptr)
    // 4: eq (Vec<float, ?> Ptr)
    // 5: eq_jac (Option<Vec<Vec<float, ?>, ?>> Ptr)
    let fun = sci_tuple_get_f64(tup, 0);

    let grad_opt = sci_tuple_get_ptr(tup, 1) as *mut SciTuple;
    let grad = extract_option_vec(grad_opt);
    if !grad_opt.is_null() {
        sci_release(grad_opt as *mut u8);
    }

    let ineq_ptr = sci_tuple_get_ptr(tup, 2) as *mut SciVec;
    let ineq = if ineq_ptr.is_null() {
        Vec::new()
    } else {
        let v = unsafe { (*ineq_ptr).as_slice().to_vec() };
        sci_release(ineq_ptr as *mut u8);
        v
    };

    let ineq_jac_opt = sci_tuple_get_ptr(tup, 3) as *mut SciTuple;
    let ineq_jac = extract_option_jac(ineq_jac_opt);
    if !ineq_jac_opt.is_null() {
        sci_release(ineq_jac_opt as *mut u8);
    }

    let eq_ptr = sci_tuple_get_ptr(tup, 4) as *mut SciVec;
    let eq = if eq_ptr.is_null() {
        Vec::new()
    } else {
        let v = unsafe { (*eq_ptr).as_slice().to_vec() };
        sci_release(eq_ptr as *mut u8);
        v
    };

    let eq_jac_opt = sci_tuple_get_ptr(tup, 5) as *mut SciTuple;
    let eq_jac = extract_option_jac(eq_jac_opt);
    if !eq_jac_opt.is_null() {
        sci_release(eq_jac_opt as *mut u8);
    }

    sci_release(tup as *mut u8);
    Ok(EvalData {
        fun,
        grad,
        ineq,
        ineq_jac,
        eq,
        eq_jac,
    })
}

fn make_some_ptr(p: *mut u8) -> *mut SciTuple {
    let opt = sci_tuple_new(2);
    sci_tuple_set_i64(opt, 0, 1);
    sci_tuple_set_ptr(opt, 1, p);
    opt
}

/// Assembles a populated `Eval` (with primal `fun`/`ineq`/`eq` from `pairs[0].0` and
/// analytical `grad`/`ineq_jac`/`eq_jac` from `pairs[0..n].1`) from `n` `(primal, d_eval)`
/// JVP pair outputs produced by `eval__jvp_pair(x, e_i)`.
#[unsafe(no_mangle)]
pub extern "C" fn sci_opt_build_eval_with_grad(pairs: *mut SciObjVec) -> *mut SciTuple {
    let n = if pairs.is_null() {
        0
    } else {
        unsafe { (*pairs).as_slice().len() }
    };

    let mut fun = 0.0;
    let mut ineq_vals = Vec::new();
    let mut eq_vals = Vec::new();
    let mut grad = vec![0.0; n];

    if n > 0 {
        let pair0 = unsafe { (*pairs).as_slice()[0] } as *mut SciTuple;
        if !pair0.is_null() {
            let primal = sci_tuple_get_ptr(pair0, 0) as *mut SciTuple;
            if !primal.is_null() {
                fun = sci_tuple_get_f64(primal, 0);
                let ineq_p = sci_tuple_get_ptr(primal, 2) as *mut SciVec;
                if !ineq_p.is_null() {
                    ineq_vals = unsafe { (*ineq_p).as_slice().to_vec() };
                    sci_release(ineq_p as *mut u8);
                }
                let eq_p = sci_tuple_get_ptr(primal, 4) as *mut SciVec;
                if !eq_p.is_null() {
                    eq_vals = unsafe { (*eq_p).as_slice().to_vec() };
                    sci_release(eq_p as *mut u8);
                }
                sci_release(primal as *mut u8);
            }
        }
    }

    let m_ineq = ineq_vals.len();
    let m_eq = eq_vals.len();
    let mut ineq_rows = vec![vec![0.0; n]; m_ineq];
    let mut eq_rows = vec![vec![0.0; n]; m_eq];

    for i in 0..n {
        let pair_i = unsafe { (*pairs).as_slice()[i] } as *mut SciTuple;
        if pair_i.is_null() {
            continue;
        }
        let col = sci_tuple_get_ptr(pair_i, 1) as *mut SciTuple;
        if col.is_null() {
            continue;
        }
        grad[i] = sci_tuple_get_f64(col, 0);
        let ineq_p = sci_tuple_get_ptr(col, 2) as *mut SciVec;
        if !ineq_p.is_null() {
            let sl = unsafe { (*ineq_p).as_slice() };
            for k in 0..m_ineq.min(sl.len()) {
                ineq_rows[k][i] = sl[k];
            }
            sci_release(ineq_p as *mut u8);
        }
        let eq_p = sci_tuple_get_ptr(col, 4) as *mut SciVec;
        if !eq_p.is_null() {
            let sl = unsafe { (*eq_p).as_slice() };
            for k in 0..m_eq.min(sl.len()) {
                eq_rows[k][i] = sl[k];
            }
            sci_release(eq_p as *mut u8);
        }
        sci_release(col as *mut u8);
    }

    let grad_vec = SciVec::from_vec(grad);
    let grad_some = make_some_ptr(grad_vec as *mut u8);
    sci_release(grad_vec as *mut u8);

    let ineq_vec = SciVec::from_vec(ineq_vals);
    let ineq_jac_vec = sci_obj_vec_new(m_ineq as i64, 1);
    for (k, row) in ineq_rows.into_iter().enumerate() {
        let rv = SciVec::from_vec(row);
        sci_obj_vec_set(ineq_jac_vec, k as i64, rv as *mut u8);
        sci_release(rv as *mut u8);
    }
    let ineq_jac_some = make_some_ptr(ineq_jac_vec as *mut u8);
    sci_release(ineq_jac_vec as *mut u8);

    let eq_vec = SciVec::from_vec(eq_vals);
    let eq_jac_vec = sci_obj_vec_new(m_eq as i64, 1);
    for (k, row) in eq_rows.into_iter().enumerate() {
        let rv = SciVec::from_vec(row);
        sci_obj_vec_set(eq_jac_vec, k as i64, rv as *mut u8);
        sci_release(rv as *mut u8);
    }
    let eq_jac_some = make_some_ptr(eq_jac_vec as *mut u8);
    sci_release(eq_jac_vec as *mut u8);

    let out = sci_tuple_new(6);
    sci_tuple_set_f64(out, 0, fun);
    sci_tuple_set_ptr(out, 1, grad_some as *mut u8);
    sci_release(grad_some as *mut u8);
    sci_tuple_set_ptr(out, 2, ineq_vec as *mut u8);
    sci_release(ineq_vec as *mut u8);
    sci_tuple_set_ptr(out, 3, ineq_jac_some as *mut u8);
    sci_release(ineq_jac_some as *mut u8);
    sci_tuple_set_ptr(out, 4, eq_vec as *mut u8);
    sci_release(eq_vec as *mut u8);
    sci_tuple_set_ptr(out, 5, eq_jac_some as *mut u8);
    sci_release(eq_jac_some as *mut u8);
    out
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_opt_slsqp_problem(
    eval: EvalFn,
    x0_ptr: *mut SciVec,
    bounds_ptr: *mut SciObjVec,
    ineq_tol: f64,
    eq_tol: f64,
    ftol: f64,
    xtol: f64,
    max_iter: i64,
    fd_step: f64,
) -> *mut OptResult {
    if x0_ptr.is_null() {
        return Box::into_raw(Box::new(OptResult::failure(
            Vec::new(),
            f64::NAN,
            0,
            0,
            "null initial guess vector `x0` in `optimization.slsqp_problem`",
        )));
    }
    let x0 = unsafe { (*x0_ptr).as_slice() };

    if max_iter <= 0 {
        return Box::into_raw(Box::new(OptResult::failure(
            x0.to_vec(),
            f64::NAN,
            0,
            0,
            format!("max_iter must be positive, got {max_iter}"),
        )));
    }

    let bounds = match unsafe { extract_bounds(bounds_ptr) } {
        Ok(b) => b,
        Err(msg) => {
            return Box::into_raw(Box::new(OptResult::failure(
                x0.to_vec(),
                f64::NAN,
                0,
                0,
                msg,
            )));
        }
    };

    let cfg = SlsqpConfig {
        ftol,
        xtol,
        max_iter: max_iter as usize,
        fd_step,
    };

    let bounds_opt = if bounds.is_empty() {
        None
    } else {
        Some(bounds.as_slice())
    };

    let res = solve_slsqp_problem(
        |x| call_eval_fn(eval, x),
        x0,
        bounds_opt,
        ineq_tol,
        eq_tol,
        cfg,
    );

    Box::into_raw(Box::new(res))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_opt_result_free(res: *mut OptResult) {
    if !res.is_null() {
        unsafe { drop(Box::from_raw(res)) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_opt_res_x(res: *mut OptResult) -> *mut SciVec {
    if res.is_null() {
        sci_runtime_error("null OptResult pointer in `.x`");
        return SciVec::from_vec(Vec::new());
    }
    let r = unsafe { &*res };
    SciVec::from_vec(r.x.clone())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_opt_res_fun(res: *mut OptResult) -> f64 {
    if res.is_null() {
        sci_runtime_error("null OptResult pointer in `.fun`");
        return f64::NAN;
    }
    unsafe { (*res).fun }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_opt_res_success(res: *mut OptResult) -> i8 {
    if res.is_null() {
        sci_runtime_error("null OptResult pointer in `.success`");
        return 0;
    }
    i8::from(unsafe { (*res).success })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_opt_res_iterations(res: *mut OptResult) -> i64 {
    if res.is_null() {
        sci_runtime_error("null OptResult pointer in `.iterations`");
        return 0;
    }
    unsafe { (*res).iterations }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_opt_res_nfev(res: *mut OptResult) -> i64 {
    if res.is_null() {
        sci_runtime_error("null OptResult pointer in `.nfev`");
        return 0;
    }
    unsafe { (*res).nfev }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_opt_res_message(res: *mut OptResult) -> *mut SciStr {
    if res.is_null() {
        sci_runtime_error("null OptResult pointer in `.message`");
        return SciStr::from_string(String::new());
    }
    let r = unsafe { &*res };
    SciStr::from_string(r.message.clone())
}

pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_opt_slsqp", sci_opt_slsqp as *const u8),
        ("sci_opt_slsqp_problem", sci_opt_slsqp_problem as *const u8),
        (
            "sci_opt_build_eval_with_grad",
            sci_opt_build_eval_with_grad as *const u8,
        ),
        ("sci_opt_result_free", sci_opt_result_free as *const u8),
        ("sci_opt_res_x", sci_opt_res_x as *const u8),
        ("sci_opt_res_fun", sci_opt_res_fun as *const u8),
        ("sci_opt_res_success", sci_opt_res_success as *const u8),
        ("sci_opt_res_iterations", sci_opt_res_iterations as *const u8),
        ("sci_opt_res_nfev", sci_opt_res_nfev as *const u8),
        ("sci_opt_res_message", sci_opt_res_message as *const u8),
    ]
}
