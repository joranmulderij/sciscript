//! Comprehensive unit, edge-case, and C-ABI tests for `sciscript-optimization` (`std.optimization`).

use std::ptr;

use sciscript_optimization::{
    check_problem_gradients, sci_opt_check_gradients, sci_opt_gc_eq_jac_analytical,
    sci_opt_gc_eq_jac_fd, sci_opt_gc_grad_analytical, sci_opt_gc_grad_fd,
    sci_opt_gc_ineq_jac_analytical, sci_opt_gc_ineq_jac_fd, sci_opt_gc_max_abs_err,
    sci_opt_gc_max_rel_err, sci_opt_gc_message, sci_opt_gc_nfev, sci_opt_gc_passed,
    sci_opt_grad_check_free, sci_opt_res_fun, sci_opt_res_iterations, sci_opt_res_message,
    sci_opt_res_nfev, sci_opt_res_success, sci_opt_res_x, sci_opt_result_free, sci_opt_slsqp,
    solve_slsqp, ConstraintSpec, EvalData, GradCheckConfig, SlsqpConfig,
};
use sciscript_rt::{
    reset_live_objects, sci_live_objects, sci_obj_vec_new, sci_obj_vec_set, sci_release,
    sci_tuple_new, sci_tuple_set_f64, sci_tuple_set_i64, sci_tuple_set_ptr, sci_tuple_set_raw_ptr,
    SciTuple, SciVec,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: expected {expected}, got {actual} (diff = {}, tol = {tol})",
        (actual - expected).abs()
    );
}

// ============================================================================
// 1. Unconstrained Optimization (Analytical & Finite-Difference Gradients)
// ============================================================================

#[test]
fn unconstrained_quadratic_analytical_and_fd() {
    let f = |x: &[f64]| (x[0] - 3.0).powi(2) + 4.0 * (x[1] + 2.0).powi(2) + 5.0;
    let g = |x: &[f64]| Ok(vec![2.0 * (x[0] - 3.0), 8.0 * (x[1] + 2.0)]);

    let res_ad = solve_slsqp(f, Some(g), &[0.0, 0.0], None, &[], &[], SlsqpConfig::default());
    assert!(res_ad.success, "analytical failed: {}", res_ad.message);
    assert_close(res_ad.x[0], 3.0, 1e-6, "x0 (analytical)");
    assert_close(res_ad.x[1], -2.0, 1e-6, "x1 (analytical)");
    assert_close(res_ad.fun, 5.0, 1e-9, "fun (analytical)");
    assert!(res_ad.iterations >= 1 && res_ad.nfev >= res_ad.iterations);

    let res_fd = solve_slsqp(
        f,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[0.0, 0.0],
        None,
        &[],
        &[],
        SlsqpConfig::default(),
    );
    assert!(res_fd.success, "FD failed: {}", res_fd.message);
    assert_close(res_fd.x[0], 3.0, 1e-5, "x0 (FD)");
    assert_close(res_fd.x[1], -2.0, 1e-5, "x1 (FD)");
    assert_close(res_fd.fun, 5.0, 1e-8, "fun (FD)");
    assert!(res_fd.nfev > res_ad.nfev, "FD should perform more evaluations than analytical");
}

#[test]
fn unconstrained_rosenbrock_2d() {
    let f = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
    let g = |x: &[f64]| {
        Ok(vec![
            -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]),
            200.0 * (x[1] - x[0] * x[0]),
        ])
    };
    let cfg = SlsqpConfig {
        ftol: 1e-10,
        xtol: 1e-10,
        max_iter: 300,
        ..Default::default()
    };
    let res = solve_slsqp(f, Some(g), &[-1.2, 1.0], None, &[], &[], cfg);
    assert!(res.success, "Rosenbrock failed: {}", res.message);
    assert_close(res.x[0], 1.0, 1e-4, "rosenbrock x0");
    assert_close(res.x[1], 1.0, 1e-4, "rosenbrock x1");
    assert_close(res.fun, 0.0, 1e-7, "rosenbrock fun");
}

#[test]
fn scalar_1d_and_high_dim_10d_problems() {
    // 1D: min (x - 2.5)^2 + sin(x) on [0, 5]
    let f1 = |x: &[f64]| (x[0] - 2.5).powi(2);
    let r1 = solve_slsqp(
        f1,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[0.1],
        Some(&[(0.0, 5.0)]),
        &[],
        &[],
        SlsqpConfig::default(),
    );
    assert!(r1.success, "1D failed: {}", r1.message);
    assert_close(r1.x[0], 2.5, 1e-6, "1D x0");

    // 10D sphere with linear inequality sum(x) >= 10 <=> 10 - sum(x) <= 0 => x_i = 1.0
    let n = 10;
    let f10 = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    let g10 = |x: &[f64]| Ok(x.iter().map(|v| 2.0 * v).collect());
    let ineq = [ConstraintSpec {
        func: Box::new(|x: &[f64]| 10.0 - x.iter().sum::<f64>()),
        grad: Some(Box::new(|x: &[f64]| Ok(vec![-1.0; x.len()]))),
        tol: 1e-8,
    }];
    let r10 = solve_slsqp(
        f10,
        Some(g10),
        &vec![2.0; n],
        None,
        &ineq,
        &[],
        SlsqpConfig {
            ftol: 1e-9,
            xtol: 1e-9,
            max_iter: 200,
            ..Default::default()
        },
    );
    assert!(r10.success, "10D failed: {}", r10.message);
    for (i, &xi) in r10.x.iter().enumerate() {
        assert_close(xi, 1.0, 1e-4, &format!("10D x[{i}]"));
    }
    assert_close(r10.fun, 10.0, 1e-5, "10D fun");
}

// ============================================================================
// 2. Box Bounds, Half-Bounds, Clamping x0, Fixed Variables, Boundary FD Safety
// ============================================================================

#[test]
fn box_bounds_active_lower_upper_half_bounded_and_out_of_bounds_x0() {
    // Unconstrained min is (5, -5, 2); bounds clamp to (3, -1, 2)
    let f = |x: &[f64]| (x[0] - 5.0).powi(2) + (x[1] + 5.0).powi(2) + (x[2] - 2.0).powi(2);
    let bounds = [
        (f64::NEG_INFINITY, 3.0), // half-bounded above (active at 3.0)
        (-1.0, f64::INFINITY),    // half-bounded below (active at -1.0)
        (-10.0, 10.0),            // interior at 2.0
    ];
    // Start outside bounds to test auto-clamping
    let res = solve_slsqp(
        f,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[100.0, -50.0, 0.0],
        Some(&bounds),
        &[],
        &[],
        SlsqpConfig::default(),
    );
    assert!(res.success, "bounds test failed: {}", res.message);
    assert_close(res.x[0], 3.0, 1e-5, "x0 upper bound");
    assert_close(res.x[1], -1.0, 1e-5, "x1 lower bound");
    assert_close(res.x[2], 2.0, 1e-5, "x2 interior");
}

#[test]
fn fixed_variables_partial_and_all_fixed() {
    let f = |x: &[f64]| (x[0] - 10.0).powi(2) + (x[1] - 4.0).powi(2);

    // Partial fixed: x[0] fixed at 2.0, x[1] free on [0, 10] -> (2.0, 4.0)
    let r_part = solve_slsqp(
        f,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[5.0, 0.0],
        Some(&[(2.0, 2.0), (0.0, 10.0)]),
        &[],
        &[],
        SlsqpConfig::default(),
    );
    assert!(r_part.success, "partial fixed failed: {}", r_part.message);
    assert_close(r_part.x[0], 2.0, 1e-9, "fixed x0");
    assert_close(r_part.x[1], 4.0, 1e-5, "free x1");

    // All fixed & feasible: x = (2.0, 3.0) with constraint x[0] + x[1] - 6 <= 0
    let feas_ineq = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0] + x[1] - 6.0),
        grad: None,
        tol: 1e-8,
    }];
    let r_all = solve_slsqp(
        f,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[0.0, 0.0],
        Some(&[(2.0, 2.0), (3.0, 3.0)]),
        &feas_ineq,
        &[],
        SlsqpConfig::default(),
    );
    assert!(r_all.success, "all fixed feasible failed: {}", r_all.message);
    assert_close(r_all.x[0], 2.0, 1e-12, "all-fixed x0");
    assert_close(r_all.x[1], 3.0, 1e-12, "all-fixed x1");
    assert_close(r_all.fun, 65.0, 1e-12, "all-fixed fun");

    // All fixed & infeasible: x = (2.0, 3.0) violates x[0] + x[1] <= 4
    let infeas_ineq = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0] + x[1] - 4.0),
        grad: None,
        tol: 1e-8,
    }];
    let r_infeas = solve_slsqp(
        f,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[2.0, 3.0],
        Some(&[(2.0, 2.0), (3.0, 3.0)]),
        &infeas_ineq,
        &[],
        SlsqpConfig::default(),
    );
    assert!(!r_infeas.success, "all-fixed infeasible must fail");
    assert!(r_infeas.message.contains("infeasible"));
}

#[test]
fn finite_diff_never_steps_outside_box_bounds() {
    // Objective panics if evaluated outside [0.0, 1.0] — proves bound-respecting FD stencil!
    let f = |x: &[f64]| {
        assert!(
            x[0] >= 0.0 && x[0] <= 1.0 && x[1] >= 0.0 && x[1] <= 1.0,
            "FD stepped outside bounds: x = {x:?}"
        );
        (x[0] - 0.0).powi(2) + (x[1] - 1.0).powi(2) + x[0].sqrt()
    };
    let ineq = [ConstraintSpec {
        func: Box::new(|x: &[f64]| {
            assert!(
                x[0] >= 0.0 && x[0] <= 1.0 && x[1] >= 0.0 && x[1] <= 1.0,
                "constraint FD stepped outside bounds: x = {x:?}"
            );
            0.25 - x[0] - x[1]
        }),
        grad: None,
        tol: 1e-8,
    }];
    // Start directly ON the corners (x0 = 0.0 = lb, x1 = 1.0 = ub)
    let res = solve_slsqp(
        f,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[0.0, 1.0],
        Some(&[(0.0, 1.0), (0.0, 1.0)]),
        &ineq,
        &[],
        SlsqpConfig::default(),
    );
    assert!(res.success, "boundary FD failed: {}", res.message);
    assert_close(res.x[0], 0.0, 1e-5, "corner x0");
    assert_close(res.x[1], 1.0, 1e-5, "corner x1");
}

#[test]
fn narrow_box_smaller_than_fd_step() {
    let f = |x: &[f64]| (x[0] - 0.5).powi(2);
    let res = solve_slsqp(
        f,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[1.0 + 1e-9],
        Some(&[(1.0, 1.0 + 1e-8)]),
        &[],
        &[],
        SlsqpConfig {
            fd_step: 1e-4, // much larger than box width 1e-8
            ..Default::default()
        },
    );
    assert!(res.success, "narrow box failed: {}", res.message);
    assert!(res.x[0] >= 1.0 - 1e-10 && res.x[0] <= 1.0 + 1e-8 + 1e-10);
}

// ============================================================================
// 3. Nonlinear Inequality & Equality Constraints (Mixed Analytical + FD)
// ============================================================================

#[test]
fn multiple_nonlinear_inequality_constraints_engineering_sign_convention() {
    // Classic Hock-Schittkowski / NLopt tutorial problem:
    // min sqrt(x1)
    // s.t. x1 >= 0
    //      (a1*x0 + b1)^3 - x1 <= 0   (a1=2, b1=0)
    //      (a2*x0 + b2)^3 - x1 <= 0   (a2=-1, b2=1)
    // Exact optimum: x0 = 1/3, x1 = 8/27, fun = sqrt(8/27) = 0.54433105395
    let f = |x: &[f64]| x[1].sqrt();
    let g = |x: &[f64]| Ok(vec![0.0, 0.5 / x[1].sqrt()]);

    let ineq_analytical = [
        ConstraintSpec {
            func: Box::new(|x: &[f64]| (2.0 * x[0]).powi(3) - x[1]),
            grad: Some(Box::new(|x: &[f64]| {
                Ok(vec![6.0 * (2.0 * x[0]).powi(2), -1.0])
            })),
            tol: 1e-9,
        },
        ConstraintSpec {
            func: Box::new(|x: &[f64]| (-x[0] + 1.0).powi(3) - x[1]),
            grad: Some(Box::new(|x: &[f64]| {
                Ok(vec![-3.0 * (-x[0] + 1.0).powi(2), -1.0])
            })),
            tol: 1e-9,
        },
    ];

    let cfg = SlsqpConfig {
        ftol: 1e-10,
        xtol: 1e-10,
        max_iter: 200,
        fd_step: 1e-7,
    };
    let res = solve_slsqp(
        f,
        Some(g),
        &[1.234, 5.678],
        Some(&[(f64::NEG_INFINITY, f64::INFINITY), (1e-6, f64::INFINITY)]),
        &ineq_analytical,
        &[],
        cfg.clone(),
    );
    assert!(res.success, "NLopt tutorial problem failed: {}", res.message);
    assert_close(res.x[0], 1.0 / 3.0, 1e-5, &format!("nlopt x0 ({res:?})"));
    assert_close(res.x[1], 8.0 / 27.0, 1e-5, "nlopt x1");
    assert_close(res.fun, (8.0_f64 / 27.0).sqrt(), 1e-5, "nlopt fun");

    // Also test mixed analytical + FD constraints on two intersecting circles/halfspaces:
    // min (x0 - 2)^2 + (x1 - 2)^2  s.t.  x0^2 + x1^2 - 2 <= 0 (analytical) and x0 - 0.5 <= 0 (FD)
    // Optimum: x0 = 0.5, x1 = sqrt(2 - 0.25) = sqrt(1.75)
    let f_mix = |x: &[f64]| (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2);
    let g_mix = |x: &[f64]| Ok(vec![2.0 * (x[0] - 2.0), 2.0 * (x[1] - 2.0)]);
    let ineq_mix = [
        ConstraintSpec {
            func: Box::new(|x: &[f64]| x[0] * x[0] + x[1] * x[1] - 2.0),
            grad: Some(Box::new(|x: &[f64]| Ok(vec![2.0 * x[0], 2.0 * x[1]]))),
            tol: 1e-8,
        },
        ConstraintSpec {
            func: Box::new(|x: &[f64]| x[0] - 0.5),
            grad: None, // FD mixed with analytical!
            tol: 1e-8,
        },
    ];
    let res_mix = solve_slsqp(f_mix, Some(g_mix), &[0.0, 0.0], None, &ineq_mix, &[], cfg);
    assert!(res_mix.success, "mixed analytical+FD failed: {}", res_mix.message);
    assert_close(res_mix.x[0], 0.5, 1e-5, "mixed x0");
    assert_close(res_mix.x[1], 1.75_f64.sqrt(), 1e-5, "mixed x1");
}

#[test]
fn equality_and_mixed_eq_ineq_constraints() {
    // min x0^2 + x1^2  s.t.  x0 + x1 - 2 == 0  =>  x = (1, 1), fun = 2
    let f = |x: &[f64]| x[0] * x[0] + x[1] * x[1];
    let g = |x: &[f64]| Ok(vec![2.0 * x[0], 2.0 * x[1]]);
    let eq = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0] + x[1] - 2.0),
        grad: Some(Box::new(|_: &[f64]| Ok(vec![1.0, 1.0]))),
        tol: 1e-7,
    }];
    let res = solve_slsqp(
        f,
        Some(g),
        &[0.0, 3.0],
        None,
        &[],
        &eq,
        SlsqpConfig {
            ftol: 1e-9,
            xtol: 1e-9,
            max_iter: 200,
            ..Default::default()
        },
    );
    assert!(res.success, "equality failed: {}", res.message);
    assert_close(res.x[0], 1.0, 1e-4, "eq x0");
    assert_close(res.x[1], 1.0, 1e-4, "eq x1");
    assert_close(res.fun, 2.0, 1e-4, "eq fun");

    // Combined nonlinear equality + inequality:
    // min -x0 - x1  s.t.  x0^2 + x1^2 - 1 == 0  and  x0 - 0.6 <= 0
    // Max of x0 + x1 on unit circle with x0 <= 0.6 is at (0.6, 0.8), fun = -1.4!
    let f2 = |x: &[f64]| -(x[0] + x[1]);
    let g2 = |_: &[f64]| Ok(vec![-1.0, -1.0]);
    let eq2 = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0] * x[0] + x[1] * x[1] - 1.0),
        grad: Some(Box::new(|x: &[f64]| Ok(vec![2.0 * x[0], 2.0 * x[1]]))),
        tol: 1e-7,
    }];
    let ineq2 = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0] - 0.6),
        grad: Some(Box::new(|_: &[f64]| Ok(vec![1.0, 0.0]))),
        tol: 1e-7,
    }];
    let res2 = solve_slsqp(
        f2,
        Some(g2),
        &[0.5, 0.5],
        Some(&[(0.0, 2.0), (0.0, 2.0)]),
        &ineq2,
        &eq2,
        SlsqpConfig {
            ftol: 1e-9,
            xtol: 1e-9,
            max_iter: 200,
            ..Default::default()
        },
    );
    assert!(res2.success, "combined eq+ineq failed: {}", res2.message);
    assert_close(res2.x[0], 0.6, 1e-4, "eq+ineq x0");
    assert_close(res2.x[1], 0.8, 1e-4, "eq+ineq x1");
    assert_close(res2.fun, -1.4, 1e-4, "eq+ineq fun");
}

#[test]
fn already_optimal_initial_guess_and_inactive_constraints() {
    let f = |x: &[f64]| (x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2);
    let ineq = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0] + x[1] - 100.0), // strictly inactive at (1, 2)
        grad: None,
        tol: 1e-8,
    }];
    let res = solve_slsqp(
        f,
        None::<fn(&[f64]) -> Result<Vec<f64>, String>>,
        &[1.0, 2.0],
        None,
        &ineq,
        &[],
        SlsqpConfig::default(),
    );
    assert!(res.success, "already optimal failed: {}", res.message);
    assert_close(res.x[0], 1.0, 1e-6, "already optimal x0");
    assert_close(res.x[1], 2.0, 1e-6, "already optimal x1");
    assert_close(res.fun, 0.0, 1e-10, "already optimal fun");
}

// ============================================================================
// 4. Failure Modes & Edge-Case Validation
// ============================================================================

#[test]
fn infeasible_constraints_are_detected_and_marked_unsuccessful() {
    let f = |x: &[f64]| x[0] * x[0];
    // Contradictory inequalities: x <= -1 and x >= 1
    let ineq = [
        ConstraintSpec {
            func: Box::new(|x: &[f64]| x[0] + 1.0), // x <= -1
            grad: Some(Box::new(|_: &[f64]| Ok(vec![1.0]))),
            tol: 1e-8,
        },
        ConstraintSpec {
            func: Box::new(|x: &[f64]| 1.0 - x[0]), // x >= 1
            grad: Some(Box::new(|_: &[f64]| Ok(vec![-1.0]))),
            tol: 1e-8,
        },
    ];
    let res = solve_slsqp(
        f,
        Some(|x: &[f64]| Ok(vec![2.0 * x[0]])),
        &[0.0],
        None,
        &ineq,
        &[],
        SlsqpConfig::default(),
    );
    assert!(!res.success, "contradictory constraints must return success=false");
    assert!(
        res.message.contains("infeasible") || res.message.contains("failed"),
        "unexpected message: {}",
        res.message
    );

    // Inequality incompatible with box bounds: x in [2, 5] but x <= 1
    let ineq_box = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0] - 1.0),
        grad: Some(Box::new(|_: &[f64]| Ok(vec![1.0]))),
        tol: 1e-8,
    }];
    let res2 = solve_slsqp(
        f,
        Some(|x: &[f64]| Ok(vec![2.0 * x[0]])),
        &[3.0],
        Some(&[(2.0, 5.0)]),
        &ineq_box,
        &[],
        SlsqpConfig::default(),
    );
    assert!(!res2.success, "box-infeasible problem must return success=false");
}

#[test]
fn max_iter_limit_exhaustion_returns_success_false() {
    let f = |x: &[f64]| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
    let g = |x: &[f64]| {
        Ok(vec![
            -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]),
            200.0 * (x[1] - x[0] * x[0]),
        ])
    };
    let res = solve_slsqp(
        f,
        Some(g),
        &[-1.2, 1.0],
        None,
        &[],
        &[],
        SlsqpConfig {
            ftol: 1e-12,
            xtol: 1e-12,
            max_iter: 2,
            ..Default::default()
        },
    );
    assert!(!res.success, "max_iter=2 on Rosenbrock should not claim convergence");
    assert!(
        res.message.contains("maximum evaluations"),
        "expected max evals message, got: {}",
        res.message
    );
}

#[test]
fn invalid_inputs_and_callback_errors_fail_cleanly_without_panicking() {
    let f = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    let no_g = None::<fn(&[f64]) -> Result<Vec<f64>, String>>;

    // Empty x0
    let r = solve_slsqp(f, no_g, &[], None, &[], &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("empty"));

    // NaN / Inf in x0
    let r = solve_slsqp(f, no_g, &[f64::NAN, 1.0], None, &[], &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("not finite"));
    let r = solve_slsqp(f, no_g, &[f64::INFINITY], None, &[], &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("not finite"));

    // Bounds length mismatch
    let r = solve_slsqp(f, no_g, &[1.0, 2.0], Some(&[(0.0, 1.0)]), &[], &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("bounds length"));

    // Inverted bounds & NaN bounds
    let r = solve_slsqp(f, no_g, &[1.0], Some(&[(5.0, 2.0)]), &[], &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("invalid bounds"));
    let r = solve_slsqp(f, no_g, &[1.0], Some(&[(f64::NAN, 2.0)]), &[], &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("NaN"));

    // Invalid options
    let r = solve_slsqp(f, no_g, &[1.0], None, &[], &[], SlsqpConfig { max_iter: 0, ..Default::default() });
    assert!(!r.success && r.message.contains("max_iter"));
    let r = solve_slsqp(f, no_g, &[1.0], None, &[], &[], SlsqpConfig { fd_step: 0.0, ..Default::default() });
    assert!(!r.success && r.message.contains("fd_step"));
    let r = solve_slsqp(f, no_g, &[1.0], None, &[], &[], SlsqpConfig { ftol: -1.0, ..Default::default() });
    assert!(!r.success && r.message.contains("ftol"));
    let r = solve_slsqp(f, no_g, &[1.0], None, &[], &[], SlsqpConfig { xtol: f64::NAN, ..Default::default() });
    assert!(!r.success && r.message.contains("xtol"));

    // Negative constraint tolerance
    let bad_c = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0]),
        grad: None,
        tol: -1e-4,
    }];
    let r = solve_slsqp(f, no_g, &[1.0], None, &bad_c, &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("tolerance"));

    // Objective gradient wrong length
    let r = solve_slsqp(f, Some(|_: &[f64]| Ok(vec![1.0])), &[1.0, 2.0], None, &[], &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("objective gradient returned length 1, expected 2"));

    // Constraint gradient wrong length
    let bad_cg = [ConstraintSpec {
        func: Box::new(|x: &[f64]| x[0] - 1.0),
        grad: Some(Box::new(|_: &[f64]| Ok(vec![1.0, 2.0, 3.0]))),
        tol: 1e-8,
    }];
    let r = solve_slsqp(f, no_g, &[1.0, 2.0], None, &bad_cg, &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("constraint gradient returned length 3, expected 2"));

    // Non-finite objective
    let r = solve_slsqp(|_: &[f64]| f64::NAN, no_g, &[1.0], None, &[], &[], SlsqpConfig::default());
    assert!(!r.success && r.message.contains("non-finite"));
}

// ============================================================================
// 5. Direct C-ABI & Zero-RC-Leak Verification
// ============================================================================

extern "C" fn abi_obj(x: *mut SciVec) -> f64 {
    let s = unsafe { (*x).as_slice() };
    (s[0] - 2.0).powi(2) + (s[1] - 3.0).powi(2)
}

extern "C" fn abi_obj_grad(x: *mut SciVec) -> *mut SciVec {
    let s = unsafe { (*x).as_slice() };
    SciVec::from_vec(vec![2.0 * (s[0] - 2.0), 2.0 * (s[1] - 3.0)])
}

extern "C" fn abi_ineq(x: *mut SciVec) -> f64 {
    let s = unsafe { (*x).as_slice() };
    s[0] + s[1] - 4.0 // x0 + x1 <= 4  => optimum at (1.5, 2.5), fun = 0.5
}

extern "C" fn abi_ineq_grad(_x: *mut SciVec) -> *mut SciVec {
    SciVec::from_vec(vec![1.0, 1.0])
}

#[test]
fn c_abi_slsqp_getters_and_zero_rc_leaks() {
    reset_live_objects();

    let x0 = SciVec::from_vec(vec![0.0, 0.0]);
    let grad_opt = sci_tuple_new(2);
    sci_tuple_set_i64(grad_opt, 0, 1);
    sci_tuple_set_raw_ptr(grad_opt, 1, abi_obj_grad as *mut u8);

    // Build Constraint struct tuple: [func, Some(grad), tol]
    let c_grad_opt = sci_tuple_new(2);
    sci_tuple_set_i64(c_grad_opt, 0, 1);
    sci_tuple_set_raw_ptr(c_grad_opt, 1, abi_ineq_grad as *mut u8);

    let c_tup = sci_tuple_new(3);
    sci_tuple_set_raw_ptr(c_tup, 0, abi_ineq as *mut u8);
    sci_tuple_set_ptr(c_tup, 1, c_grad_opt as *mut u8);
    sci_tuple_set_f64(c_tup, 2, 1e-8);
    sci_release(c_grad_opt as *mut u8);

    let ineq_vec = sciscript_rt::sci_obj_vec_new(1, 1);
    sciscript_rt::sci_obj_vec_set(ineq_vec, 0, c_tup as *mut u8);
    sci_release(c_tup as *mut u8);

    let res = sci_opt_slsqp(
        abi_obj,
        x0,
        grad_opt,
        ptr::null_mut(),
        ineq_vec,
        ptr::null_mut(),
        1e-9,
        1e-9,
        100,
        1e-7,
    );

    assert_eq!(sci_opt_res_success(res), 1);
    let x_out = sci_opt_res_x(res);
    let xs = unsafe { (*x_out).as_slice() };
    assert_close(xs[0], 1.5, 1e-5, "ABI x0");
    assert_close(xs[1], 2.5, 1e-5, "ABI x1");
    assert_close(sci_opt_res_fun(res), 0.5, 1e-5, "ABI fun");
    assert!(sci_opt_res_iterations(res) >= 1);
    assert!(sci_opt_res_nfev(res) >= 1);
    let msg = sci_opt_res_message(res);
    assert!(!unsafe { (*msg).as_str() }.is_empty());

    sci_release(msg as *mut u8);
    sci_release(x_out as *mut u8);
    sci_opt_result_free(res);
    sci_release(ineq_vec as *mut u8);
    sci_release(grad_opt as *mut u8);
    sci_release(x0 as *mut u8);

    // Null x0 returns clean failure result
    let null_res = sci_opt_slsqp(
        abi_obj,
        ptr::null_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
        1e-6,
        1e-8,
        50,
        1e-7,
    );
    assert_eq!(sci_opt_res_success(null_res), 0);
    sci_opt_result_free(null_res);

    assert_eq!(
        sci_live_objects(),
        0,
        "C-ABI SLSQP execution must have zero RC object leaks"
    );
}

// ============================================================================
// 6. Gradient Checker (`check_problem_gradients` & C-ABI `sci_opt_check_gradients`)
// ============================================================================

#[test]
fn grad_check_passes_for_exact_coupled_nonlinear_problem() {
    let eval = |x: &[f64]| -> Result<EvalData, String> {
        let (x0, x1, x2) = (x[0], x[1], x[2]);
        let fun = (x0 * x1).sin() + x2.exp() * x0 * x0;
        let grad = vec![
            (x0 * x1).cos() * x1 + 2.0 * x0 * x2.exp(),
            (x0 * x1).cos() * x0,
            x2.exp() * x0 * x0,
        ];
        let ineq = vec![x0 * x0 + x1 * x1 - 4.0, x1 - x2 * x2];
        let ineq_jac = vec![vec![2.0 * x0, 2.0 * x1, 0.0], vec![0.0, 1.0, -2.0 * x2]];
        let eq = vec![x0 * x1 * x2 - 1.0];
        let eq_jac = vec![vec![x1 * x2, x0 * x2, x0 * x1]];
        Ok(EvalData {
            fun,
            grad: Some(grad),
            ineq,
            ineq_jac: Some(ineq_jac),
            eq,
            eq_jac: Some(eq_jac),
        })
    };

    let res = check_problem_gradients(eval, &[1.2, -0.7, 0.5], None, GradCheckConfig::default());
    assert!(res.passed, "expected pass, got: {}", res.message);
    assert!(res.max_abs_err < 1e-7, "max_abs_err too large: {}", res.max_abs_err);
    assert!(res.max_rel_err < 1e-7, "max_rel_err too large: {}", res.max_rel_err);
    assert_eq!(res.nfev, 1 + 2 * 3);
    assert_eq!(res.grad_analytical.len(), 3);
    assert_eq!(res.grad_fd.len(), 3);
    assert_eq!(res.ineq_jac_analytical.len(), 2);
    assert_eq!(res.ineq_jac_fd.len(), 2);
    assert_eq!(res.eq_jac_analytical.len(), 1);
    assert_eq!(res.eq_jac_fd.len(), 1);
    for i in 0..3 {
        assert_close(res.grad_analytical[i], res.grad_fd[i], 1e-7, "grad");
    }
}

#[test]
fn grad_check_detects_wrong_obj_ineq_and_eq_derivatives() {
    // 1. Wrong objective gradient (sign error on grad[1])
    let bad_obj = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0] * x[0] + 3.0 * x[1] * x[1],
            grad: Some(vec![2.0 * x[0], -6.0 * x[1]]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r1 = check_problem_gradients(bad_obj, &[1.0, 2.0], None, GradCheckConfig::default());
    assert!(!r1.passed, "wrong obj grad must fail");
    assert!(r1.message.contains("grad[1]"), "unexpected msg: {}", r1.message);
    assert_close(r1.max_abs_err, 24.0, 1e-4, "wrong obj grad max_abs_err");

    // 2. Wrong inequality Jacobian entry ineq_jac[1][0]
    let bad_ineq = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0] + x[1],
            grad: Some(vec![1.0, 1.0]),
            ineq: vec![x[0] * x[0], x[0] * x[1]],
            ineq_jac: Some(vec![vec![2.0 * x[0], 0.0], vec![x[1] + 0.5, x[0]]]),
            eq: vec![],
            eq_jac: None,
        })
    };
    let r2 = check_problem_gradients(bad_ineq, &[2.0, 3.0], None, GradCheckConfig::default());
    assert!(!r2.passed, "wrong ineq_jac must fail");
    assert!(
        r2.message.contains("ineq_jac[1][0]"),
        "unexpected msg: {}",
        r2.message
    );
    assert_close(r2.max_abs_err, 0.5, 1e-4, "wrong ineq_jac max_abs_err");

    // 3. Wrong equality Jacobian entry eq_jac[0][1]
    let bad_eq = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0] * x[0],
            grad: Some(vec![2.0 * x[0], 0.0]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![x[0] + x[1] * x[1] * x[1]],
            eq_jac: Some(vec![vec![1.0, 2.0 * x[1] * x[1]]]), // should be 3*x1^2
        })
    };
    let r3 = check_problem_gradients(bad_eq, &[1.0, 2.0], None, GradCheckConfig::default());
    assert!(!r3.passed, "wrong eq_jac must fail");
    assert!(
        r3.message.contains("eq_jac[0][1]"),
        "unexpected msg: {}",
        r3.message
    );
    assert_close(r3.max_abs_err, 4.0, 1e-4, "wrong eq_jac max_abs_err");
}

#[test]
fn grad_check_partial_and_missing_analytical_derivatives() {
    // Only ineq_jac supplied (grad = None, eq_jac = None)
    let only_ineq = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0] * x[0],
            grad: None,
            ineq: vec![x[0] * x[1]],
            ineq_jac: Some(vec![vec![x[1], x[0]]]),
            eq: vec![x[0] - x[1]],
            eq_jac: None,
        })
    };
    let r1 = check_problem_gradients(only_ineq, &[2.0, 3.0], None, GradCheckConfig::default());
    assert!(r1.passed, "only ineq_jac should pass: {}", r1.message);
    assert!(r1.grad_analytical.is_empty() && r1.grad_fd.is_empty());
    assert_eq!(r1.ineq_jac_analytical.len(), 1);
    assert!(r1.eq_jac_analytical.is_empty() && r1.eq_jac_fd.is_empty());

    // Only eq_jac supplied
    let only_eq = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0],
            grad: None,
            ineq: vec![],
            ineq_jac: None,
            eq: vec![x[0].powi(2) + x[1]],
            eq_jac: Some(vec![vec![2.0 * x[0], 1.0]]),
        })
    };
    let r2 = check_problem_gradients(only_eq, &[2.0, 3.0], None, GradCheckConfig::default());
    assert!(r2.passed, "only eq_jac should pass: {}", r2.message);
    assert_eq!(r2.eq_jac_analytical.len(), 1);

    // No analytical derivatives at all -> must fail (not vacuously pass!)
    let none_supplied = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0] * x[0],
            grad: None,
            ineq: vec![x[0] - 1.0],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r3 = check_problem_gradients(none_supplied, &[2.0], None, GradCheckConfig::default());
    assert!(!r3.passed);
    assert!(r3.message.contains("no analytical gradients"));

    // Empty ineq with Some([]) and grad = None -> still no analytical derivatives
    let empty_jac = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0],
            grad: None,
            ineq: vec![],
            ineq_jac: Some(vec![]),
            eq: vec![],
            eq_jac: Some(vec![]),
        })
    };
    let r4 = check_problem_gradients(empty_jac, &[2.0], None, GradCheckConfig::default());
    assert!(!r4.passed);
    assert!(r4.message.contains("no analytical gradients"));
}

#[test]
fn grad_check_bounds_corners_half_bounds_narrow_box_and_fixed_vars() {
    // Strictly enforces x in [0.0, 1.0] x [0.0, 1.0] — panics if FD steps outside!
    let bounded_eval = |x: &[f64]| -> Result<EvalData, String> {
        assert!(
            x[0] >= 0.0 && x[0] <= 1.0 && x[1] >= 0.0 && x[1] <= 1.0,
            "FD stepped outside bounds: {x:?}"
        );
        Ok(EvalData {
            fun: (x[0] + 1.0).powi(2) + (x[1] + 2.0).powi(3),
            grad: Some(vec![2.0 * (x[0] + 1.0), 3.0 * (x[1] + 2.0).powi(2)]),
            ineq: vec![x[0] * x[1]],
            ineq_jac: Some(vec![vec![x[1], x[0]]]),
            eq: vec![],
            eq_jac: None,
        })
    };

    // At corner (lb, ub) = (0.0, 1.0): forward diff on x[0], backward diff on x[1] -> nfev = 1 + 2
    let r_corner = check_problem_gradients(
        bounded_eval,
        &[0.0, 1.0],
        Some(&[(0.0, 1.0), (0.0, 1.0)]),
        GradCheckConfig::default(),
    );
    assert!(r_corner.passed, "corner failed: {}", r_corner.message);
    assert_eq!(r_corner.nfev, 3, "one-sided FD at both corners should take 1 + 2 evals");

    // Half-bounded intervals: (-inf, 1.0) at x0=1.0 and (0.0, +inf) at x1=0.0
    let r_half = check_problem_gradients(
        bounded_eval,
        &[1.0, 0.0],
        Some(&[(f64::NEG_INFINITY, 1.0), (0.0, f64::INFINITY)]),
        GradCheckConfig::default(),
    );
    assert!(r_half.passed, "half-bounded failed: {}", r_half.message);
    assert_eq!(r_half.nfev, 3);

    // Narrow box smaller than fd_step (width = 1e-6, fd_step = 1e-2)
    let narrow_eval = |x: &[f64]| -> Result<EvalData, String> {
        assert!(x[0] >= 1.0 && x[0] <= 1.0 + 1e-6, "stepped outside narrow box: {}", x[0]);
        Ok(EvalData {
            fun: x[0] * x[0],
            grad: Some(vec![2.0 * x[0]]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r_narrow = check_problem_gradients(
        narrow_eval,
        &[1.0],
        Some(&[(1.0, 1.0 + 1e-6)]),
        GradCheckConfig {
            fd_step: 1e-2,
            ..Default::default()
        },
    );
    assert!(r_narrow.passed, "narrow box failed: {}", r_narrow.message);

    // Partial fixed variable: x[0] fixed at 2.0 (analytical partial = 999.0 is skipped), x[1] free
    let partial_fixed = |x: &[f64]| -> Result<EvalData, String> {
        assert_eq!(x[0], 2.0, "fixed variable must never be perturbed");
        Ok(EvalData {
            fun: 5.0 * x[0] + x[1] * x[1],
            grad: Some(vec![999.0, 2.0 * x[1]]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r_pfix = check_problem_gradients(
        partial_fixed,
        &[2.0, 3.0],
        Some(&[(2.0, 2.0), (0.0, 10.0)]),
        GradCheckConfig::default(),
    );
    assert!(r_pfix.passed, "partial fixed failed: {}", r_pfix.message);
    assert_eq!(r_pfix.nfev, 3, "only x[1] should be perturbed (1 + 2)");

    // All fixed variables -> fails cleanly
    let r_afix = check_problem_gradients(
        partial_fixed,
        &[2.0, 3.0],
        Some(&[(2.0, 2.0), (3.0, 3.0)]),
        GradCheckConfig::default(),
    );
    assert!(!r_afix.passed && r_afix.message.contains("all variables are fixed"));
}

#[test]
fn grad_check_scales_zero_grad_and_tight_tolerances() {
    // Zero gradient (constant function)
    let const_eval = |_x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: 42.0,
            grad: Some(vec![0.0, 0.0]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r_zero = check_problem_gradients(const_eval, &[0.0, 5.0], None, GradCheckConfig::default());
    assert!(r_zero.passed);
    assert_eq!(r_zero.max_abs_err, 0.0);
    assert_eq!(r_zero.max_rel_err, 0.0);

    // Very large scale (1e8): passes via rtol
    let big_eval = |x: &[f64]| -> Result<EvalData, String> {
        let s = 1e8;
        Ok(EvalData {
            fun: s * (x[0] * x[0] + x[1] * x[1]),
            grad: Some(vec![2.0 * s * x[0], 2.0 * s * x[1]]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r_big = check_problem_gradients(big_eval, &[3.0, -4.0], None, GradCheckConfig::default());
    assert!(r_big.passed, "large scale failed: {}", r_big.message);

    // Very small scale (1e-8): passes via atol
    let small_eval = |x: &[f64]| -> Result<EvalData, String> {
        let s = 1e-8;
        Ok(EvalData {
            fun: s * (x[0] * x[0] + x[1] * x[1]),
            grad: Some(vec![2.0 * s * x[0], 2.0 * s * x[1]]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r_small =
        check_problem_gradients(small_eval, &[3.0, -4.0], None, GradCheckConfig::default());
    assert!(r_small.passed, "small scale failed: {}", r_small.message);

    // Large coordinate values (x ~ 1e5)
    let r_large_x =
        check_problem_gradients(small_eval, &[1e5, -2e5], None, GradCheckConfig::default());
    assert!(r_large_x.passed, "large x failed: {}", r_large_x.message);

    // Tight tolerance (atol=0, rtol=1e-15) fails on cubic due to O(h^2) truncation error
    let cubic = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0].powi(3),
            grad: Some(vec![3.0 * x[0] * x[0]]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r_tight = check_problem_gradients(
        cubic,
        &[2.0],
        None,
        GradCheckConfig {
            fd_step: 1e-2,
            atol: 0.0,
            rtol: 1e-12,
        },
    );
    assert!(!r_tight.passed, "cubic with h=1e-2 and rtol=1e-12 should fail");
}

#[test]
fn grad_check_invalid_inputs_shape_mismatches_and_non_finite_values() {
    let ok_eval = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x.iter().map(|v| v * v).sum(),
            grad: Some(x.iter().map(|v| 2.0 * v).collect()),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };

    // Empty x
    let r = check_problem_gradients(ok_eval, &[], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("empty"));

    // Non-finite x
    let r = check_problem_gradients(ok_eval, &[f64::NAN], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("not finite"));
    let r = check_problem_gradients(ok_eval, &[f64::INFINITY], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("not finite"));

    // Invalid options
    let r = check_problem_gradients(
        ok_eval,
        &[1.0],
        None,
        GradCheckConfig { fd_step: 0.0, ..Default::default() },
    );
    assert!(!r.passed && r.message.contains("fd_step"));
    let r = check_problem_gradients(
        ok_eval,
        &[1.0],
        None,
        GradCheckConfig { fd_step: -1e-6, ..Default::default() },
    );
    assert!(!r.passed && r.message.contains("fd_step"));
    let r = check_problem_gradients(
        ok_eval,
        &[1.0],
        None,
        GradCheckConfig { atol: -1.0, ..Default::default() },
    );
    assert!(!r.passed && r.message.contains("atol"));
    let r = check_problem_gradients(
        ok_eval,
        &[1.0],
        None,
        GradCheckConfig { rtol: f64::NAN, ..Default::default() },
    );
    assert!(!r.passed && r.message.contains("rtol"));

    // Bounds validation
    let r = check_problem_gradients(
        ok_eval,
        &[1.0, 2.0],
        Some(&[(0.0, 3.0)]),
        GradCheckConfig::default(),
    );
    assert!(!r.passed && r.message.contains("bounds length"));
    let r = check_problem_gradients(
        ok_eval,
        &[1.0],
        Some(&[(f64::NAN, 3.0)]),
        GradCheckConfig::default(),
    );
    assert!(!r.passed && r.message.contains("NaN"));
    let r = check_problem_gradients(
        ok_eval,
        &[1.0],
        Some(&[(5.0, 2.0)]),
        GradCheckConfig::default(),
    );
    assert!(!r.passed && r.message.contains("invalid bounds"));
    let r = check_problem_gradients(
        ok_eval,
        &[5.0],
        Some(&[(0.0, 3.0)]),
        GradCheckConfig::default(),
    );
    assert!(!r.passed && r.message.contains("outside bounds"));

    // Shape mismatches
    let bad_grad_len = |_: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: 1.0,
            grad: Some(vec![1.0]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r = check_problem_gradients(bad_grad_len, &[1.0, 2.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("objective gradient returned length 1, expected 2"));

    let bad_ineq_rows = |_: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: 1.0,
            grad: Some(vec![0.0, 0.0]),
            ineq: vec![1.0, 2.0],
            ineq_jac: Some(vec![vec![0.0, 0.0]]),
            eq: vec![],
            eq_jac: None,
        })
    };
    let r = check_problem_gradients(bad_ineq_rows, &[1.0, 2.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("ineq_jac returned 1 rows, expected 2"));

    let bad_ineq_cols = |_: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: 1.0,
            grad: Some(vec![0.0, 0.0]),
            ineq: vec![1.0],
            ineq_jac: Some(vec![vec![0.0, 0.0, 0.0]]),
            eq: vec![],
            eq_jac: None,
        })
    };
    let r = check_problem_gradients(bad_ineq_cols, &[1.0, 2.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("ineq_jac[0] returned length 3, expected 2"));

    let bad_eq_rows = |_: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: 1.0,
            grad: Some(vec![0.0]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![1.0],
            eq_jac: Some(vec![]),
        })
    };
    let r = check_problem_gradients(bad_eq_rows, &[1.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("eq_jac returned 0 rows, expected 1"));

    // Non-finite base objective
    let nan_base = |_: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: f64::NAN,
            grad: Some(vec![0.0]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r = check_problem_gradients(nan_base, &[1.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("not finite"));

    // Non-finite analytical gradient
    let nan_grad = |x: &[f64]| -> Result<EvalData, String> {
        Ok(EvalData {
            fun: x[0] * x[0],
            grad: Some(vec![f64::NAN]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r = check_problem_gradients(nan_grad, &[1.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("non-finite derivative"));

    // Non-finite perturbed evaluation
    let nan_pert = |x: &[f64]| -> Result<EvalData, String> {
        let f = if (x[0] - 1.0).abs() > 0.0 { f64::INFINITY } else { 1.0 };
        Ok(EvalData {
            fun: f,
            grad: Some(vec![2.0]),
            ineq: vec![],
            ineq_jac: None,
            eq: vec![],
            eq_jac: None,
        })
    };
    let r = check_problem_gradients(nan_pert, &[1.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("perturbed objective value"));

    // Perturbed eval changing constraint count
    let changing_len = |x: &[f64]| -> Result<EvalData, String> {
        let ineq = if (x[0] - 1.0).abs() > 0.0 { vec![1.0, 2.0] } else { vec![1.0] };
        Ok(EvalData {
            fun: x[0],
            grad: Some(vec![1.0]),
            ineq,
            ineq_jac: Some(vec![vec![0.0]]),
            eq: vec![],
            eq_jac: None,
        })
    };
    let r = check_problem_gradients(changing_len, &[1.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("perturbed eval returned 2 inequality constraints"));

    // Eval callback error
    let err_eval = |_: &[f64]| -> Result<EvalData, String> { Err("boom".into()) };
    let r = check_problem_gradients(err_eval, &[1.0], None, GradCheckConfig::default());
    assert!(!r.passed && r.message.contains("boom"));

    // Step underflow (h smaller than ULP of x)
    let r = check_problem_gradients(
        ok_eval,
        &[1.0],
        None,
        GradCheckConfig {
            fd_step: 1e-20,
            ..Default::default()
        },
    );
    assert!(!r.passed && r.message.contains("underflowed"));
}

extern "C" fn abi_coupled_eval(x: *mut SciVec) -> *mut SciTuple {
    let s = unsafe { (*x).as_slice() };
    let (x0, x1) = (s[0], s[1]);

    let fun = x0 * x0 + 3.0 * x0 * x1;
    let grad_v = SciVec::from_vec(vec![2.0 * x0 + 3.0 * x1, 3.0 * x0]);
    let grad_opt = sci_tuple_new(2);
    sci_tuple_set_i64(grad_opt, 0, 1);
    sci_tuple_set_ptr(grad_opt, 1, grad_v as *mut u8);
    sci_release(grad_v as *mut u8);

    let ineq_v = SciVec::from_vec(vec![x0 - 2.0 * x1]);
    let ineq_row = SciVec::from_vec(vec![1.0, -2.0]);
    let ineq_jac_v = sci_obj_vec_new(1, 1);
    sci_obj_vec_set(ineq_jac_v, 0, ineq_row as *mut u8);
    sci_release(ineq_row as *mut u8);
    let ineq_jac_opt = sci_tuple_new(2);
    sci_tuple_set_i64(ineq_jac_opt, 0, 1);
    sci_tuple_set_ptr(ineq_jac_opt, 1, ineq_jac_v as *mut u8);
    sci_release(ineq_jac_v as *mut u8);

    let eq_v = SciVec::from_vec(vec![x0 * x0 + x1 * x1 - 1.0]);
    let eq_row = SciVec::from_vec(vec![2.0 * x0, 2.0 * x1]);
    let eq_jac_v = sci_obj_vec_new(1, 1);
    sci_obj_vec_set(eq_jac_v, 0, eq_row as *mut u8);
    sci_release(eq_row as *mut u8);
    let eq_jac_opt = sci_tuple_new(2);
    sci_tuple_set_i64(eq_jac_opt, 0, 1);
    sci_tuple_set_ptr(eq_jac_opt, 1, eq_jac_v as *mut u8);
    sci_release(eq_jac_v as *mut u8);

    let out = sci_tuple_new(6);
    sci_tuple_set_f64(out, 0, fun);
    sci_tuple_set_ptr(out, 1, grad_opt as *mut u8);
    sci_release(grad_opt as *mut u8);
    sci_tuple_set_ptr(out, 2, ineq_v as *mut u8);
    sci_release(ineq_v as *mut u8);
    sci_tuple_set_ptr(out, 3, ineq_jac_opt as *mut u8);
    sci_release(ineq_jac_opt as *mut u8);
    sci_tuple_set_ptr(out, 4, eq_v as *mut u8);
    sci_release(eq_v as *mut u8);
    sci_tuple_set_ptr(out, 5, eq_jac_opt as *mut u8);
    sci_release(eq_jac_opt as *mut u8);
    out
}

#[test]
fn c_abi_check_gradients_getters_and_zero_rc_leaks() {
    reset_live_objects();

    let x = SciVec::from_vec(vec![1.5, -0.5]);
    let res = sci_opt_check_gradients(abi_coupled_eval, x, ptr::null_mut(), 1e-6, 1e-5, 1e-4);

    assert_eq!(sci_opt_gc_passed(res), 1);
    assert!(sci_opt_gc_max_abs_err(res) < 1e-7);
    assert!(sci_opt_gc_max_rel_err(res) < 1e-7);
    assert_eq!(sci_opt_gc_nfev(res), 5);

    let ga = sci_opt_gc_grad_analytical(res);
    let gf = sci_opt_gc_grad_fd(res);
    let ia = sci_opt_gc_ineq_jac_analytical(res);
    let ifd = sci_opt_gc_ineq_jac_fd(res);
    let ea = sci_opt_gc_eq_jac_analytical(res);
    let efd = sci_opt_gc_eq_jac_fd(res);
    let msg = sci_opt_gc_message(res);

    assert_eq!(unsafe { (*ga).as_slice().len() }, 2);
    assert_eq!(unsafe { (*gf).as_slice().len() }, 2);
    assert_eq!(unsafe { (*ia).as_slice().len() }, 1);
    assert_eq!(unsafe { (*ifd).as_slice().len() }, 1);
    assert_eq!(unsafe { (*ea).as_slice().len() }, 1);
    assert_eq!(unsafe { (*efd).as_slice().len() }, 1);
    assert!(unsafe { (*msg).as_str() }.contains("passed"));

    sci_release(ga as *mut u8);
    sci_release(gf as *mut u8);
    sci_release(ia as *mut u8);
    sci_release(ifd as *mut u8);
    sci_release(ea as *mut u8);
    sci_release(efd as *mut u8);
    sci_release(msg as *mut u8);
    sci_opt_grad_check_free(res);
    sci_release(x as *mut u8);

    // Null x returns clean failure without leaking
    let null_res = sci_opt_check_gradients(
        abi_coupled_eval,
        ptr::null_mut(),
        ptr::null_mut(),
        1e-6,
        1e-5,
        1e-4,
    );
    assert_eq!(sci_opt_gc_passed(null_res), 0);
    sci_opt_grad_check_free(null_res);

    assert_eq!(
        sci_live_objects(),
        0,
        "C-ABI check_gradients execution must have zero RC object leaks"
    );
}
