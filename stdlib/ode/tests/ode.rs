use sciscript_ode::{sci_ode_sol_col, sci_ode_sol_t, sci_ode_solve_rk45, solve_rk45};
use sciscript_rt::SciVec;

#[test]
fn rk45_exponential_decay_accuracy() {
    let sol = solve_rk45(|_t, y| vec![-0.5 * y[0]], &[1.0], 0.0, 4.0, 1e-9, 1e-11);
    let y_end = *sol.cols[0].last().unwrap();
    let exact = (-2.0_f64).exp();
    assert!((y_end - exact).abs() < 1e-8, "got {y_end}, expected {exact}");
}

#[test]
fn rk45_time_dependent_and_multivariable_system() {
    let sol = solve_rk45(
        |t, y| vec![t.cos(), y[0]],
        &[0.0, 0.0],
        0.0,
        std::f64::consts::PI,
        1e-9,
        1e-11,
    );
    let y0_end = *sol.cols[0].last().unwrap();
    let y1_end = *sol.cols[1].last().unwrap();
    assert!(y0_end.abs() < 1e-8, "expected sin(pi)=0, got {y0_end}");
    assert!((y1_end - 2.0).abs() < 1e-8, "expected 1-cos(pi)=2, got {y1_end}");
}

#[test]
fn rk45_backward_zero_span_and_default_tolerances() {
    let zero = solve_rk45(|_t, y| vec![-y[0]], &[3.0], 1.0, 1.0, 0.0, 0.0);
    assert_eq!(zero.t, vec![1.0]);
    assert_eq!(zero.cols[0], vec![3.0]);

    let back = solve_rk45(
        |_t, y| vec![y[0]],
        &[2.0_f64.exp()],
        2.0,
        0.0,
        -1.0,
        0.0,
    );
    let y_end = *back.cols[0].last().unwrap();
    assert!((*back.t.last().unwrap() - 0.0).abs() < 1e-12);
    assert!((y_end - 1.0).abs() < 1e-5, "got {y_end}, expected 1.0");
}

#[test]
fn rk45_c_abi_and_negative_column_index() {
    extern "C" fn harmonic_rhs(_t: f64, y: *mut SciVec) -> *mut SciVec {
        let s = unsafe { (*y).as_slice() };
        SciVec::from_vec(vec![s[1], -s[0]])
    }
    let y0 = SciVec::from_vec(vec![1.0, 0.0]);
    let sol = sci_ode_solve_rk45(harmonic_rhs, y0, 0.0, std::f64::consts::FRAC_PI_2, 1e-8, 1e-10);
    let ts = sci_ode_sol_t(sol);
    let c0 = sci_ode_sol_col(sol, 0);
    let c_last = sci_ode_sol_col(sol, -1);
    unsafe {
        assert!(((*ts).as_slice().last().unwrap() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!((*c0).as_slice().last().unwrap().abs() < 1e-6);
        assert!(((*c_last).as_slice().last().unwrap() + 1.0).abs() < 1e-6);
        for p in [y0, ts, c0, c_last] {
            drop(Box::from_raw(p));
        }
        drop(Box::from_raw(sol));
    }
}

#[test]
#[should_panic(expected = "out of bounds")]
fn sci_ode_sol_col_oob_panics() {
    let sol = Box::into_raw(Box::new(solve_rk45(
        |_, y| vec![-y[0]],
        &[1.0],
        0.0,
        0.1,
        1e-6,
        1e-9,
    )));
    let res = std::panic::catch_unwind(|| sci_ode_sol_col(sol, 2));
    unsafe { drop(Box::from_raw(sol)); }
    if let Err(e) = res {
        std::panic::resume_unwind(e);
    }
}
