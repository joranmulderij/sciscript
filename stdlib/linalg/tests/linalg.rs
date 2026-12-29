use sciscript_linalg::*;
use sciscript_rt::{SciMat, SciVec};

#[test]
fn lu_linear_solve_exact() {
    let k = vec![
        200.0, -100.0, 0.0,
        -100.0, 200.0, -100.0,
        0.0, -100.0, 100.0,
    ];
    let f = vec![0.0, 50.0, 100.0];
    let u = solve_lu(3, &k, &f).unwrap();
    assert!((u[0] - 1.5).abs() < 1e-12);
    assert!((u[1] - 3.0).abs() < 1e-12);
    assert!((u[2] - 4.0).abs() < 1e-12);
}

#[test]
fn singular_matrix_returns_err() {
    let a = vec![1.0, 2.0, 2.0, 4.0];
    assert!(solve_lu(2, &a, &[1.0, 2.0]).is_err());
}

#[test]
fn dot_and_norm_accuracy() {
    assert!((dot(&[1.0, 2.0, 3.0], &[4.0, -5.0, 6.0]) - 12.0).abs() < 1e-12);
    assert_eq!(dot(&[], &[]), 0.0);
    assert!((norm(&[3.0, 4.0]) - 5.0).abs() < 1e-12);
    assert_eq!(norm(&[]), 0.0);
}

#[test]
#[should_panic(expected = "dot product length mismatch")]
fn dot_length_mismatch_panics() {
    let _ = dot(&[1.0, 2.0], &[1.0]);
}

#[test]
fn transpose_rectangular_matrix() {
    let a = vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let at = transpose(2, 3, &a);
    assert_eq!(at, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(transpose(3, 2, &at), a);
}

#[test]
fn mat_mul_vec_and_mat_mul_mat_non_square() {
    let a = vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let v = vec![10.0, 20.0, 30.0];
    assert_eq!(mat_mul_vec(2, 3, &a, &v), vec![140.0, 320.0]);

    let b = vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0];
    assert_eq!(mat_mul_mat(2, 3, &a, 3, 2, &b), vec![58.0, 139.0, 64.0, 154.0]);
}

#[test]
fn solve_lu_partial_pivoting_and_error_cases() {
    let p = vec![0.0, 1.0, 1.0, 0.0];
    let x = solve_lu(2, &p, &[7.0, 3.0]).unwrap();
    assert!((x[0] - 3.0).abs() < 1e-12);
    assert!((x[1] - 7.0).abs() < 1e-12);

    assert!(solve_lu(2, &[1.0, 2.0, 3.0], &[1.0, 2.0]).is_err());
    assert!(solve_lu(2, &[1.0, 0.0, 0.0, 1.0], &[1.0]).is_err());
}

#[test]
fn c_abi_linalg_exports_roundtrip() {
    let a = SciMat::from_col_major(2, 2, vec![2.0, 1.0, 1.0, 3.0]);
    let b = SciVec::from_vec(vec![5.0, 5.0]);
    let x = sci_mat_solve(a, b);
    let ax = sci_mat_mul_vec(a, x);
    let at = sci_mat_transpose(a);
    let a2 = sci_mat_mul_mat(a, at);
    let d = sci_vec_dot(x, b);
    let n = sci_vec_norm(x);
    unsafe {
        assert!(((*x).as_slice()[0] - 2.0).abs() < 1e-12);
        assert!(((*x).as_slice()[1] - 1.0).abs() < 1e-12);
        assert!(((*ax).as_slice()[0] - 5.0).abs() < 1e-12);
        assert!(((*ax).as_slice()[1] - 5.0).abs() < 1e-12);
        assert_eq!(((*a2).rows, (*a2).cols), (2, 2));
        assert!((d - 15.0).abs() < 1e-12);
        assert!((n - 5.0_f64.sqrt()).abs() < 1e-12);
        for p in [b, x, ax] {
            drop(Box::from_raw(p));
        }
        for m in [a, at, a2] {
            drop(Box::from_raw(m));
        }
    }
}


#[test]
fn trace_det_inv_accuracy_and_edge_cases() {
    // 3x3 matrix (column-major): [[2, 1, 1], [1, 3, 2], [1, 0, 0]]
    // det = 1*(2 - 3) = -1, trace = 2 + 3 + 0 = 5
    let a = vec![2.0, 1.0, 1.0, 1.0, 3.0, 0.0, 1.0, 2.0, 0.0];
    assert!((trace(3, 3, &a).unwrap() - 5.0).abs() < 1e-12);
    assert!(trace(2, 3, &a[..6]).is_err());

    let d = det(3, &a).unwrap();
    assert!((d - (-1.0)).abs() < 1e-12, "got det = {d}");
    assert_eq!(det(0, &[]).unwrap(), 1.0);
    assert_eq!(det(1, &[7.5]).unwrap(), 7.5);

    let inv_a = inv(3, &a).unwrap();
    let prod = mat_mul_mat(3, 3, &a, 3, 3, &inv_a);
    for r in 0..3 {
        for c in 0..3 {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!(
                (prod[c * 3 + r] - expected).abs() < 1e-11,
                "A*inv(A)[{r},{c}] = {}",
                prod[c * 3 + r]
            );
        }
    }

    // Singular matrix: det == 0.0, inv returns Err
    let sing = vec![1.0, 2.0, 2.0, 4.0];
    assert_eq!(det(2, &sing).unwrap(), 0.0);
    assert!(inv(2, &sing).is_err());

    // C ABI exports
    let ma = SciMat::from_col_major(3, 3, a);
    assert!((sci_mat_trace(ma) - 5.0).abs() < 1e-12);
    assert!((sci_mat_det(ma) - (-1.0)).abs() < 1e-12);
    let minv = sci_mat_inv(ma);
    let mprod = sci_mat_mul_mat(ma, minv);
    unsafe {
        assert!(((*mprod).get(0, 0) - 1.0).abs() < 1e-11);
        assert!(((*mprod).get(1, 2)).abs() < 1e-11);
        for m in [ma, minv, mprod] {
            drop(Box::from_raw(m));
        }
    }
}
