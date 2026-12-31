//! Pure-Rust dense linear algebra backend powered by `faer`.
//! Used on non-macOS targets, when the `accelerate` feature is disabled,
//! and as a fallback for dimensions that do not fit in `c_int`.

use faer::linalg::matmul::matmul;
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Accum, ColRef, MatMut, MatRef, Par};

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ca = ColRef::from_slice(a);
    let cb = ColRef::from_slice(b);
    ca.transpose() * cb
}

pub fn norm(v: &[f64]) -> f64 {
    ColRef::from_slice(v).norm_l2()
}

pub fn transpose(rows: usize, cols: usize, col_major: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    let src = MatRef::from_column_major_slice(col_major, rows, cols);
    let mut dst = MatMut::from_column_major_slice_mut(&mut out, cols, rows);
    dst.copy_from(src.transpose());
    out
}

pub fn mat_mul_vec(rows: usize, cols: usize, a_col_major: &[f64], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows];
    let a = MatRef::from_column_major_slice(a_col_major, rows, cols);
    let rhs = MatRef::from_column_major_slice(v, cols, 1);
    let dst = MatMut::from_column_major_slice_mut(&mut out, rows, 1);
    matmul(dst, Accum::Replace, a, rhs, 1.0, Par::Seq);
    out
}

pub fn mat_mul_mat(
    m: usize,
    k: usize,
    a_col_major: &[f64],
    n: usize,
    b_col_major: &[f64],
) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    let a = MatRef::from_column_major_slice(a_col_major, m, k);
    let b = MatRef::from_column_major_slice(b_col_major, k, n);
    let dst = MatMut::from_column_major_slice_mut(&mut out, m, n);
    matmul(dst, Accum::Replace, a, b, 1.0, Par::Seq);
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
    let a = MatRef::from_column_major_slice(a_col_major, n, n);
    let lu = a.partial_piv_lu();
    let u = lu.U();
    for i in 0..n {
        if u[(i, i)].abs() <= 1e-15 {
            return Err("matrix is singular in linear solve".into());
        }
    }
    let rhs_mat = MatMut::from_column_major_slice_mut(rhs_col_major, n, k);
    lu.solve_in_place(rhs_mat);
    Ok(())
}

pub fn trace(rows: usize, col_major: &[f64]) -> f64 {
    let a = MatRef::from_column_major_slice(col_major, rows, rows);
    a.diagonal().column_vector().sum()
}

pub fn det(n: usize, col_major: &[f64]) -> Result<f64, String> {
    let a = MatRef::from_column_major_slice(col_major, n, n);
    Ok(a.determinant())
}

pub fn inv(n: usize, col_major: &[f64]) -> Result<Vec<f64>, String> {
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
