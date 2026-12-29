//! Comprehensive unit, edge-case, and C-ABI tests for `sciscript-optimization` (`std.optimization`).

use std::ptr;

use sciscript_optimization::{
    sci_opt_res_fun, sci_opt_res_iterations, sci_opt_res_message, sci_opt_res_nfev,
    sci_opt_res_success, sci_opt_res_x, sci_opt_result_free, sci_opt_slsqp, solve_slsqp,
    ConstraintSpec, SlsqpConfig,
};
use sciscript_rt::{
    reset_live_objects, sci_live_objects, sci_release, sci_tuple_new, sci_tuple_set_f64,
    sci_tuple_set_i64, sci_tuple_set_ptr, sci_tuple_set_raw_ptr, SciVec,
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
