//! Apple Accelerate (CBLAS / LAPACK / vDSP) backend for dense linear algebra on macOS.
//! Falls back to `backend_faer` if any dimension exceeds `c_int::MAX`.

use std::ffi::{c_char, c_int};

use crate::backend_faer;

const CBLAS_COL_MAJOR: c_int = 102;
const CBLAS_NO_TRANS: c_int = 111;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_ddot(n: c_int, x: *const f64, incx: c_int, y: *const f64, incy: c_int) -> f64;
    fn cblas_dnrm2(n: c_int, x: *const f64, incx: c_int) -> f64;
    fn cblas_dgemv(
        order: c_int,
        trans: c_int,
        m: c_int,
        n: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        x: *const f64,
        incx: c_int,
        beta: f64,
        y: *mut f64,
        incy: c_int,
    );
    fn cblas_dgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );
    fn vDSP_mtransD(
        a: *const f64,
        ia: isize,
        c: *mut f64,
        ic: isize,
        m: usize,
        n: usize,
    );
    fn dgetrf_(
        m: *const c_int,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        ipiv: *mut c_int,
        info: *mut c_int,
    );
    fn dgetrs_(
        trans: *const c_char,
        n: *const c_int,
        nrhs: *const c_int,
        a: *const f64,
        lda: *const c_int,
        ipiv: *const c_int,
        b: *mut f64,
        ldb: *const c_int,
        info: *mut c_int,
    );
    fn dgetri_(
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        ipiv: *const c_int,
        work: *mut f64,
        lwork: *const c_int,
        info: *mut c_int,
    );
}

#[inline]
fn to_c_int(n: usize) -> Option<c_int> {
    c_int::try_from(n).ok()
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let Some(n) = to_c_int(a.len()) else {
        return backend_faer::dot(a, b);
    };
    unsafe { cblas_ddot(n, a.as_ptr(), 1, b.as_ptr(), 1) }
}

pub fn norm(v: &[f64]) -> f64 {
    let Some(n) = to_c_int(v.len()) else {
        return backend_faer::norm(v);
    };
    unsafe { cblas_dnrm2(n, v.as_ptr(), 1) }
}

pub fn transpose(rows: usize, cols: usize, col_major: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    // Column-major (rows, cols) has the same memory layout as row-major (cols, rows).
    // `vDSP_mtransD(A, 1, C, 1, M, N)` transposes row-major (N, M) -> row-major (M, N).
    // With M = rows, N = cols, this yields row-major (rows, cols) == col-major (cols, rows).
    unsafe {
        vDSP_mtransD(col_major.as_ptr(), 1, out.as_mut_ptr(), 1, rows, cols);
    }
    out
}

pub fn mat_mul_vec(rows: usize, cols: usize, a_col_major: &[f64], v: &[f64]) -> Vec<f64> {
    let (Some(m), Some(n)) = (to_c_int(rows), to_c_int(cols)) else {
        return backend_faer::mat_mul_vec(rows, cols, a_col_major, v);
    };
    let mut out = vec![0.0; rows];
    unsafe {
        cblas_dgemv(
            CBLAS_COL_MAJOR,
            CBLAS_NO_TRANS,
            m,
            n,
            1.0,
            a_col_major.as_ptr(),
            m,
            v.as_ptr(),
            1,
            0.0,
            out.as_mut_ptr(),
            1,
        );
    }
    out
}

pub fn mat_mul_mat(
    m: usize,
    k: usize,
    a_col_major: &[f64],
    n: usize,
    b_col_major: &[f64],
) -> Vec<f64> {
    let (Some(cm), Some(ck), Some(cn)) = (to_c_int(m), to_c_int(k), to_c_int(n)) else {
        return backend_faer::mat_mul_mat(m, k, a_col_major, n, b_col_major);
    };
    let mut out = vec![0.0; m * n];
    unsafe {
        cblas_dgemm(
            CBLAS_COL_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            cm,
            cn,
            ck,
            1.0,
            a_col_major.as_ptr(),
            cm,
            b_col_major.as_ptr(),
            ck,
            0.0,
            out.as_mut_ptr(),
            cm,
        );
    }
    out
}

pub fn solve_lu(n: usize, a_col_major: &[f64], b: &[f64]) -> Result<Vec<f64>, String> {
    let mut x = b.to_vec();
    solve_lu_multi_rhs(n, 1, a_col_major, &mut x)?;
    Ok(x)
}

pub fn solve_lu_multi_rhs(
    n: usize,
    k: usize,
    a_col_major: &[f64],
    rhs_col_major: &mut [f64],
) -> Result<(), String> {
    let (Some(cn), Some(nrhs)) = (to_c_int(n), to_c_int(k)) else {
        return backend_faer::solve_lu_multi_rhs(n, k, a_col_major, rhs_col_major);
    };
    let mut lu = a_col_major.to_vec();
    let mut ipiv = vec![0 as c_int; n];
    let mut info: c_int = 0;

    unsafe {
        dgetrf_(&cn, &cn, lu.as_mut_ptr(), &cn, ipiv.as_mut_ptr(), &mut info);
    }
    if info > 0 {
        return Err("matrix is singular in linear solve".into());
    }
    if info < 0 {
        return Err(format!("dgetrf_ failed with invalid argument {}", -info));
    }
    for i in 0..n {
        if lu[i * n + i].abs() <= 1e-15 {
            return Err("matrix is singular in linear solve".into());
        }
    }

    let trans = b'N' as c_char;
    unsafe {
        dgetrs_(
            &trans,
            &cn,
            &nrhs,
            lu.as_ptr(),
            &cn,
            ipiv.as_ptr(),
            rhs_col_major.as_mut_ptr(),
            &cn,
            &mut info,
        );
    }
    if info < 0 {
        return Err(format!("dgetrs_ failed with invalid argument {}", -info));
    }
    Ok(())
}

pub fn trace(rows: usize, col_major: &[f64]) -> f64 {
    let stride = rows + 1;
    let mut sum = 0.0;
    for i in 0..rows {
        sum += col_major[i * stride];
    }
    sum
}

pub fn det(n: usize, col_major: &[f64]) -> Result<f64, String> {
    let Some(cn) = to_c_int(n) else {
        return backend_faer::det(n, col_major);
    };
    let mut lu = col_major.to_vec();
    let mut ipiv = vec![0 as c_int; n];
    let mut info: c_int = 0;

    unsafe {
        dgetrf_(&cn, &cn, lu.as_mut_ptr(), &cn, ipiv.as_mut_ptr(), &mut info);
    }
    if info > 0 {
        return Ok(0.0);
    }
    if info < 0 {
        return Err(format!("dgetrf_ failed with invalid argument {}", -info));
    }

    let mut d = 1.0;
    let stride = n + 1;
    for i in 0..n {
        d *= lu[i * stride];
        if ipiv[i] != (i as c_int) + 1 {
            d = -d;
        }
    }
    Ok(d)
}

pub fn inv(n: usize, col_major: &[f64]) -> Result<Vec<f64>, String> {
    let Some(cn) = to_c_int(n) else {
        return backend_faer::inv(n, col_major);
    };
    let mut lu = col_major.to_vec();
    let mut ipiv = vec![0 as c_int; n];
    let mut info: c_int = 0;

    unsafe {
        dgetrf_(&cn, &cn, lu.as_mut_ptr(), &cn, ipiv.as_mut_ptr(), &mut info);
    }
    if info > 0 {
        return Err("matrix is singular in inverse".into());
    }
    if info < 0 {
        return Err(format!("dgetrf_ failed with invalid argument {}", -info));
    }
    for i in 0..n {
        if lu[i * n + i].abs() <= 1e-15 {
            return Err("matrix is singular in inverse".into());
        }
    }

    // Query optimal workspace size for dgetri_.
    let mut work_query = 0.0_f64;
    let query_lwork: c_int = -1;
    unsafe {
        dgetri_(
            &cn,
            lu.as_mut_ptr(),
            &cn,
            ipiv.as_ptr(),
            &mut work_query,
            &query_lwork,
            &mut info,
        );
    }
    let lwork = if info == 0 && work_query.is_finite() && work_query >= n as f64 {
        to_c_int(work_query as usize).unwrap_or(cn)
    } else {
        cn
    };
    let mut work = vec![0.0; lwork as usize];
    unsafe {
        dgetri_(
            &cn,
            lu.as_mut_ptr(),
            &cn,
            ipiv.as_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info > 0 {
        return Err("matrix is singular in inverse".into());
    }
    if info < 0 {
        return Err(format!("dgetri_ failed with invalid argument {}", -info));
    }
    Ok(lu)
}
