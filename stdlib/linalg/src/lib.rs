//! High-performance dense linear algebra routines for SciScript (`std.linalg`),
//! backed by `faer` (cache-blocked Level-3 BLAS, SIMD microkernels, and partial-pivoting LU).

use faer::linalg::matmul::matmul;
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Accum, ColRef, MatMut, MatRef, Par};

#[inline]
fn select_par(work: usize) -> Par {
    if work >= 256 * 256 * 256 {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    }
}

/// Dot (inner) product of two equal-length vectors.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot product length mismatch");
    if a.is_empty() {
        return 0.0;
    }
    let ca = ColRef::from_slice(a);
    let cb = ColRef::from_slice(b);
    ca.transpose() * cb
}

/// Euclidean (L2) norm of a vector.
pub fn norm(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    ColRef::from_slice(v).norm_l2()
}

/// Transpose a column-major `(rows, cols)` matrix into a column-major `(cols, rows)` matrix.
pub fn transpose(rows: usize, cols: usize, col_major: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    if rows == 0 || cols == 0 {
        return out;
    }
    let src = MatRef::from_column_major_slice(col_major, rows, cols);
    let mut dst = MatMut::from_column_major_slice_mut(&mut out, cols, rows);
    dst.copy_from(src.transpose());
    out
}

/// Matrix-vector product `A * v` for column-major `A` of shape `(rows, cols)`.
pub fn mat_mul_vec(rows: usize, cols: usize, a_col_major: &[f64], v: &[f64]) -> Vec<f64> {
    assert_eq!(cols, v.len(), "Mat * Vec inner dimension mismatch");
    let mut out = vec![0.0; rows];
    if rows == 0 || cols == 0 {
        return out;
    }
    let a = MatRef::from_column_major_slice(a_col_major, rows, cols);
    let rhs = MatRef::from_column_major_slice(v, cols, 1);
    let dst = MatMut::from_column_major_slice_mut(&mut out, rows, 1);
    matmul(dst, Accum::Replace, a, rhs, 1.0, select_par(rows * cols));
    out
}

/// Matrix-matrix product `A * B` for column-major matrices `(m, k) * (k, n) -> (m, n)`.
pub fn mat_mul_mat(
    m: usize,
    k: usize,
    a_col_major: &[f64],
    b_rows: usize,
    n: usize,
    b_col_major: &[f64],
) -> Vec<f64> {
    assert_eq!(k, b_rows, "Mat * Mat inner dimension mismatch");
    let mut out = vec![0.0; m * n];
    if m == 0 || k == 0 || n == 0 {
        return out;
    }
    let a = MatRef::from_column_major_slice(a_col_major, m, k);
    let b = MatRef::from_column_major_slice(b_col_major, b_rows, n);
    let dst = MatMut::from_column_major_slice_mut(&mut out, m, n);
    matmul(
        dst,
        Accum::Replace,
        a,
        b,
        1.0,
        select_par(m.saturating_mul(k).saturating_mul(n)),
    );
    out
}

/// Solves `A * x = b` via blocked partial-pivoting LU decomposition (`faer`)
/// for a column-major square matrix `A` of shape `(n, n)`.
pub fn solve_lu(n: usize, a_col_major: &[f64], b: &[f64]) -> Result<Vec<f64>, String> {
    if a_col_major.len() != n * n {
        return Err("linear solve requires a square matrix".into());
    }
    if b.len() != n {
        return Err("linear solve RHS dimension mismatch".into());
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let a = MatRef::from_column_major_slice(a_col_major, n, n);
    let lu = a.partial_piv_lu();
    let u = lu.U();
    for i in 0..n {
        if u[(i, i)].abs() <= 1e-15 {
            return Err("matrix is singular in linear solve".into());
        }
    }

    let mut x = b.to_vec();
    let x_mat = MatMut::from_column_major_slice_mut(&mut x, n, 1);
    lu.solve_in_place(x_mat);
    Ok(x)
}

/// Trace (sum of main diagonal entries) of a square matrix.
pub fn trace(rows: usize, cols: usize, col_major: &[f64]) -> Result<f64, String> {
    if rows != cols {
        return Err(format!(
            "trace requires a square matrix, found ({rows}, {cols})"
        ));
    }
    if rows == 0 {
        return Ok(0.0);
    }
    let a = MatRef::from_column_major_slice(col_major, rows, cols);
    Ok(a.diagonal().column_vector().sum())
}

/// Determinant via blocked partial-pivoting LU decomposition (`faer`).
pub fn det(n: usize, col_major: &[f64]) -> Result<f64, String> {
    if col_major.len() != n * n {
        return Err("determinant requires a square matrix".into());
    }
    if n == 0 {
        return Ok(1.0);
    }
    let a = MatRef::from_column_major_slice(col_major, n, n);
    Ok(a.determinant())
}

/// Matrix inverse via blocked partial-pivoting LU decomposition (`faer`).
pub fn inv(n: usize, col_major: &[f64]) -> Result<Vec<f64>, String> {
    if col_major.len() != n * n {
        return Err("matrix inverse requires a square matrix".into());
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let a = MatRef::from_column_major_slice(col_major, n, n);
    let lu = a.partial_piv_lu();
    let u = lu.U();
    for i in 0..n {
        if u[(i, i)].abs() <= 1e-15 {
            return Err("matrix is singular in inverse".into());
        }
    }

    let inv_mat = lu.inverse();
    let mut out = vec![0.0; n * n];
    let mut dst = MatMut::from_column_major_slice_mut(&mut out, n, n);
    dst.copy_from(inv_mat.as_ref());
    Ok(out)
}

// ============================================================================
// C ABI Exports & JIT Symbol Table (`stdlib/linalg/linalg.sci`)
// ============================================================================

use sciscript_rt::{sci_runtime_error, SciMat, SciVec};

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_dot(a: *mut SciVec, b: *mut SciVec) -> f64 {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null vector pointer in `dot`");
        return 0.0;
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if sa.len() != sb.len() {
        sci_runtime_error(&format!(
            "dot product length mismatch: {} vs {}",
            sa.len(),
            sb.len()
        ));
        return 0.0;
    }
    dot(sa, sb)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_norm(a: *mut SciVec) -> f64 {
    if a.is_null() {
        sci_runtime_error("null vector pointer in `norm`");
        return 0.0;
    }
    norm(unsafe { (*a).as_slice() })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_transpose(m: *mut SciMat) -> *mut SciMat {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in transpose");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let mat = unsafe { &*m };
    let out = transpose(mat.rows, mat.cols, mat.as_slice());
    SciMat::from_col_major(mat.cols, mat.rows, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_mul_vec(m: *mut SciMat, v: *mut SciVec) -> *mut SciVec {
    if m.is_null() || v.is_null() {
        sci_runtime_error("null pointer in matrix-vector multiplication");
        return SciVec::from_vec(Vec::new());
    }
    let mat = unsafe { &*m };
    let vec = unsafe { (*v).as_slice() };
    if mat.cols != vec.len() {
        sci_runtime_error(&format!(
            "matrix-vector multiply dimension mismatch: ({}, {}) * ({})",
            mat.rows,
            mat.cols,
            vec.len()
        ));
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(mat_mul_vec(mat.rows, mat.cols, mat.as_slice(), vec))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_mul_mat(a: *mut SciMat, b: *mut SciMat) -> *mut SciMat {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null pointer in matrix-matrix multiplication");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let (ma, mb) = unsafe { (&*a, &*b) };
    if ma.cols != mb.rows {
        sci_runtime_error(&format!(
            "matrix multiplication dimension mismatch: ({}, {}) * ({}, {})",
            ma.rows, ma.cols, mb.rows, mb.cols
        ));
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let out = mat_mul_mat(
        ma.rows,
        ma.cols,
        ma.as_slice(),
        mb.rows,
        mb.cols,
        mb.as_slice(),
    );
    SciMat::from_col_major(ma.rows, mb.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_solve(a: *mut SciMat, b: *mut SciVec) -> *mut SciVec {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null pointer in linear solve");
        return SciVec::from_vec(Vec::new());
    }
    let (ma, vb) = unsafe { (&*a, (*b).as_slice()) };
    if ma.rows != ma.cols {
        sci_runtime_error(&format!(
            "linear solve requires square matrix, found ({}, {})",
            ma.rows, ma.cols
        ));
        return SciVec::from_vec(Vec::new());
    }
    if ma.rows != vb.len() {
        sci_runtime_error(&format!(
            "linear solve dimension mismatch: ({}, {}) \\ ({})",
            ma.rows,
            ma.cols,
            vb.len()
        ));
        return SciVec::from_vec(Vec::new());
    }
    match solve_lu(ma.rows, ma.as_slice(), vb) {
        Ok(x) => SciVec::from_vec(x),
        Err(msg) => {
            sci_runtime_error(&format!("linear solve failed: {msg}"));
            SciVec::from_vec(Vec::new())
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_trace(a: *mut SciMat) -> f64 {
    if a.is_null() {
        sci_runtime_error("null matrix pointer in `trace`");
        return 0.0;
    }
    let ma = unsafe { &*a };
    match trace(ma.rows, ma.cols, ma.as_slice()) {
        Ok(v) => v,
        Err(msg) => {
            sci_runtime_error(&msg);
            0.0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_det(a: *mut SciMat) -> f64 {
    if a.is_null() {
        sci_runtime_error("null matrix pointer in `det`");
        return 0.0;
    }
    let ma = unsafe { &*a };
    if ma.rows != ma.cols {
        sci_runtime_error(&format!(
            "det requires a square matrix, found ({}, {})",
            ma.rows, ma.cols
        ));
        return 0.0;
    }
    match det(ma.rows, ma.as_slice()) {
        Ok(v) => v,
        Err(msg) => {
            sci_runtime_error(&msg);
            0.0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_inv(a: *mut SciMat) -> *mut SciMat {
    if a.is_null() {
        sci_runtime_error("null matrix pointer in `inv`");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let ma = unsafe { &*a };
    if ma.rows != ma.cols {
        sci_runtime_error(&format!(
            "inv requires a square matrix, found ({}, {})",
            ma.rows, ma.cols
        ));
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    match inv(ma.rows, ma.as_slice()) {
        Ok(data) => SciMat::from_col_major(ma.rows, ma.cols, data),
        Err(msg) => {
            sci_runtime_error(&format!("matrix inverse failed: {msg}"));
            SciMat::from_col_major(0, 0, Vec::new())
        }
    }
}

pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_vec_dot", sci_vec_dot as *const u8),
        ("sci_vec_norm", sci_vec_norm as *const u8),
        ("sci_mat_transpose", sci_mat_transpose as *const u8),
        ("sci_mat_mul_vec", sci_mat_mul_vec as *const u8),
        ("sci_mat_mul_mat", sci_mat_mul_mat as *const u8),
        ("sci_mat_solve", sci_mat_solve as *const u8),
        ("sci_mat_trace", sci_mat_trace as *const u8),
        ("sci_mat_det", sci_mat_det as *const u8),
        ("sci_mat_inv", sci_mat_inv as *const u8),
    ]
}
