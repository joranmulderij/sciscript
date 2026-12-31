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

#[test]
fn vectorized_ad_linalg_multi_rhs_solve_det_inv_and_zero_leaks() {
    use sciscript_linalg::{
        sci_mat_inv, sci_mat_solve, sci_vad_mat_det, sci_vad_mat_inv, sci_vad_mat_mul_mat,
        sci_vad_mat_mul_vec, sci_vad_mat_solve, sci_vad_mat_trace, sci_vad_mat_transpose,
        sci_vad_vec_dot, sci_vad_vec_norm,
    };
    use sciscript_rt::{
        reset_live_objects, sci_live_objects, sci_obj_vec_new, sci_obj_vec_set, sci_release,
        SciVec,
    };

    reset_live_objects();

    // 2x2 matrix A = [[3, 1], [2, 4]] (col-major: [3, 2, 1, 4]), b = [5, 6]
    // det(A) = 10, A^{-1} = [[0.4, -0.1], [-0.2, 0.3]], x = A\b = [1.4, 0.8]
    let a = SciMat::from_col_major(2, 2, vec![3.0, 2.0, 1.0, 4.0]);
    let b = SciVec::from_vec(vec![5.0, 6.0]);
    let x = sci_mat_solve(a, b);
    let a_inv = sci_mat_inv(a);

    // 4 simultaneous tangent directions:
    // lane 0: dA = [[1, 0], [0, 0]], db = [0, 0]
    // lane 1: dA = [[0, 0], [0, 1]], db = [0, 0]
    // lane 2: dA = null,              db = [1, 0]
    // lane 3: dA = [[0, 1], [1, 0]], db = [0, 2]
    let k = 4i64;
    let da = sci_obj_vec_new(k, 1);
    let db = sci_obj_vec_new(k, 1);

    let da0 = SciMat::from_col_major(2, 2, vec![1.0, 0.0, 0.0, 0.0]);
    let da1 = SciMat::from_col_major(2, 2, vec![0.0, 0.0, 0.0, 1.0]);
    let da3 = SciMat::from_col_major(2, 2, vec![0.0, 1.0, 1.0, 0.0]);
    sci_obj_vec_set(da, 0, da0 as *mut u8);
    sci_obj_vec_set(da, 1, da1 as *mut u8);
    sci_obj_vec_set(da, 3, da3 as *mut u8);
    sci_release(da0 as *mut u8);
    sci_release(da1 as *mut u8);
    sci_release(da3 as *mut u8);

    let db2 = SciVec::from_vec(vec![1.0, 0.0]);
    let db3 = SciVec::from_vec(vec![0.0, 2.0]);
    sci_obj_vec_set(db, 2, db2 as *mut u8);
    sci_obj_vec_set(db, 3, db3 as *mut u8);
    sci_release(db2 as *mut u8);
    sci_release(db3 as *mut u8);

    // Multi-RHS vectorized solve: A * dx_j = db_j - dA_j * x
    let dx = sci_vad_mat_solve(a, da, b, db, x, k);
    unsafe {
        let sx = (*x).as_slice();
        assert!((sx[0] - 1.4).abs() < 1e-12 && (sx[1] - 0.8).abs() < 1e-12);
        let lanes = (*dx).as_slice();
        assert_eq!(lanes.len(), 4);
        // Lane 0: rhs = -[1.4, 0] -> A^{-1} rhs = [-0.56, 0.28]
        let l0 = (*(lanes[0] as *const SciVec)).as_slice();
        assert!((l0[0] + 0.56).abs() < 1e-12 && (l0[1] - 0.28).abs() < 1e-12);
        // Lane 1: rhs = -[0, 0.8] -> A^{-1} rhs = [0.08, -0.24]
        let l1 = (*(lanes[1] as *const SciVec)).as_slice();
        assert!((l1[0] - 0.08).abs() < 1e-12 && (l1[1] + 0.24).abs() < 1e-12);
        // Lane 2: rhs = [1, 0] -> A^{-1} rhs = [0.4, -0.2]
        let l2 = (*(lanes[2] as *const SciVec)).as_slice();
        assert!((l2[0] - 0.4).abs() < 1e-12 && (l2[1] + 0.2).abs() < 1e-12);
        // Lane 3: rhs = [0, 2] - [0.8, 1.4] = [-0.8, 0.6] -> A^{-1} rhs = [-0.38, 0.34]
        let l3 = (*(lanes[3] as *const SciVec)).as_slice();
        assert!((l3[0] + 0.38).abs() < 1e-12 && (l3[1] - 0.34).abs() < 1e-12);
    }

    // Vectorized det: d(det(A)) = [4, 3, 0, -3]
    let ddet = sci_vad_mat_det(a, da, k);
    unsafe {
        let s = (*ddet).as_slice();
        assert!((s[0] - 4.0).abs() < 1e-11);
        assert!((s[1] - 3.0).abs() < 1e-11);
        assert!(s[2].abs() < 1e-12);
        assert!((s[3] + 3.0).abs() < 1e-11);
    }

    // Vectorized trace, transpose, inv, mat_mul_vec, mat_mul_mat, dot, norm
    let dtr = sci_vad_mat_trace(da, k);
    let dat = sci_vad_mat_transpose(da, k);
    let dinv = sci_vad_mat_inv(a_inv, da, k);
    let dmv = sci_vad_mat_mul_vec(a, da, x, dx, k); // d(A*x) must equal db!
    let dmm = sci_vad_mat_mul_mat(a, da, a_inv, dinv, k); // d(A * A^{-1}) == 0!
    let ddot = sci_vad_vec_dot(b, db, x, dx, k);
    let dnorm = sci_vad_vec_norm(b, db, k);

    unsafe {
        assert_eq!((*dtr).as_slice(), &[1.0, 1.0, 0.0, 0.0]);
        // d(A * x) == db across all 4 lanes!
        for j in 0..4 {
            let mv_j = (*((*dmv).as_slice()[j] as *const SciVec)).as_slice();
            let exp = match j {
                2 => [1.0, 0.0],
                3 => [0.0, 2.0],
                _ => [0.0, 0.0],
            };
            assert!((mv_j[0] - exp[0]).abs() < 1e-11 && (mv_j[1] - exp[1]).abs() < 1e-11);
        }
        // d(A * A^{-1}) == 0 across all 4 lanes!
        if !dmm.is_null() {
            for &lp in (*dmm).as_slice() {
                if !lp.is_null() {
                    for &v in (*(lp as *const SciMat)).as_slice() {
                        assert!(v.abs() < 1e-11, "d(A * A^-1) entry = {v}");
                    }
                }
            }
        }
        let b_norm = (5.0_f64 * 5.0 + 6.0 * 6.0).sqrt();
        assert!(((*dnorm).as_slice()[2] - 5.0 / b_norm).abs() < 1e-12);
        assert!(((*dnorm).as_slice()[3] - 12.0 / b_norm).abs() < 1e-12);
        assert!((*ddot).as_slice()[2].is_finite());
    }

    // k = 0 edge case returns null cleanly
    assert!(sci_vad_mat_solve(a, da, b, db, x, 0).is_null());
    assert!(sci_vad_mat_det(a, da, 0).is_null());

    for p in [
        a as *mut u8,
        b as *mut u8,
        x as *mut u8,
        a_inv as *mut u8,
        da as *mut u8,
        db as *mut u8,
        dx as *mut u8,
        ddet as *mut u8,
        dtr as *mut u8,
        dat as *mut u8,
        dinv as *mut u8,
        dmv as *mut u8,
        dmm as *mut u8,
        ddot as *mut u8,
        dnorm as *mut u8,
    ] {
        sci_release(p);
    }
    assert_eq!(sci_live_objects(), 0, "vectorized AD linalg ops must have zero RC leaks");
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
#[test]
fn accelerate_matches_faer_across_ops_and_sizes() {
    use sciscript_linalg::{backend_accelerate as acc, backend_faer as faer};

    fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
        assert!(
            (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
            "{label}: accelerate={a}, faer={b}, diff={}",
            (a - b).abs()
        );
    }

    fn assert_slice_close(a: &[f64], b: &[f64], tol: f64, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_close(x, y, tol, &format!("{label}[{i}]"));
        }
    }

    // Deterministic pseudo-random generator (no external crate needed).
    fn gen_data(len: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    // dot & norm across sizes including 1 and larger
    for n in [1, 3, 17, 257] {
        let a = gen_data(n, 10 + n as u64);
        let b = gen_data(n, 20 + n as u64);
        assert_close(acc::dot(&a, &b), faer::dot(&a, &b), 1e-12, &format!("dot_{n}"));
        assert_close(acc::norm(&a), faer::norm(&a), 1e-12, &format!("norm_{n}"));
    }

    // transpose for rectangular and square matrices
    for (r, c) in [(1, 1), (2, 5), (5, 2), (7, 13), (32, 16)] {
        let a = gen_data(r * c, 100 + (r * 31 + c) as u64);
        let t_acc = acc::transpose(r, c, &a);
        let t_faer = faer::transpose(r, c, &a);
        assert_eq!(t_acc, t_faer, "transpose ({r}, {c})");
    }

    // mat_mul_vec for rectangular and square matrices
    for (r, c) in [(1, 1), (1, 7), (7, 1), (5, 9), (64, 37)] {
        let a = gen_data(r * c, 200 + (r * 17 + c) as u64);
        let v = gen_data(c, 300 + c as u64);
        assert_slice_close(
            &acc::mat_mul_vec(r, c, &a, &v),
            &faer::mat_mul_vec(r, c, &a, &v),
            1e-12,
            &format!("mat_mul_vec_{r}x{c}"),
        );
    }

    // mat_mul_mat across small, rectangular, and medium sizes
    for (m, k, n) in [(1, 1, 1), (3, 5, 2), (8, 12, 15), (33, 47, 29), (64, 64, 64)] {
        let a = gen_data(m * k, 400 + (m + k) as u64);
        let b = gen_data(k * n, 500 + (k + n) as u64);
        assert_slice_close(
            &acc::mat_mul_mat(m, k, &a, n, &b),
            &faer::mat_mul_mat(m, k, &a, n, &b),
            1e-12,
            &format!("mat_mul_mat_{m}x{k}x{n}"),
        );
    }

    // solve_lu, solve_lu_multi_rhs, trace, det, inv on diagonally dominant well-conditioned matrices
    for n in [1, 2, 5, 16, 48] {
        let mut a = gen_data(n * n, 600 + n as u64);
        for i in 0..n {
            a[i * n + i] += (n as f64) + 2.0;
        }
        let b = gen_data(n, 700 + n as u64);

        assert_close(acc::trace(n, &a), faer::trace(n, &a), 1e-12, &format!("trace_{n}"));
        assert_close(
            acc::det(n, &a).unwrap(),
            faer::det(n, &a).unwrap(),
            1e-10,
            &format!("det_{n}"),
        );
        assert_slice_close(
            &acc::solve_lu(n, &a, &b).unwrap(),
            &faer::solve_lu(n, &a, &b).unwrap(),
            1e-11,
            &format!("solve_lu_{n}"),
        );

        let k = 5;
        let mut rhs_acc = gen_data(n * k, 800 + n as u64);
        let mut rhs_faer = rhs_acc.clone();
        acc::solve_lu_multi_rhs(n, k, &a, &mut rhs_acc).unwrap();
        faer::solve_lu_multi_rhs(n, k, &a, &mut rhs_faer).unwrap();
        assert_slice_close(&rhs_acc, &rhs_faer, 1e-11, &format!("solve_lu_multi_rhs_{n}"));

        assert_slice_close(
            &acc::inv(n, &a).unwrap(),
            &faer::inv(n, &a).unwrap(),
            1e-10,
            &format!("inv_{n}"),
        );
    }

    // Negative determinant with row permutations (partial pivoting sign parity)
    let p3 = vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0];
    assert_close(acc::det(3, &p3).unwrap(), faer::det(3, &p3).unwrap(), 1e-12, "det_perm_3");
    assert_close(acc::det(3, &p3).unwrap(), -2.0, 1e-12, "det_perm_3_exact");

    // Singular matrix parity
    let sing = vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0];
    assert_eq!(acc::det(3, &sing).unwrap(), 0.0);
    assert_eq!(faer::det(3, &sing).unwrap(), 0.0);
    assert!(acc::solve_lu(3, &sing, &[1.0, 2.0, 3.0]).is_err());
    assert!(acc::inv(3, &sing).is_err());
    let mut rhs = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert!(acc::solve_lu_multi_rhs(3, 2, &sing, &mut rhs).is_err());
}
