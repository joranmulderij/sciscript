//! Pure-Rust dense linear algebra routines for SciScript (`std.linalg`).

/// Dot (inner) product of two equal-length vectors.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot product length mismatch");
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Euclidean (L2) norm of a vector.
pub fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Transpose a column-major `(rows, cols)` matrix into a column-major `(cols, rows)` matrix.
pub fn transpose(rows: usize, cols: usize, col_major: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = col_major[c * rows + r];
        }
    }
    out
}

/// Matrix-vector product `A * v` for column-major `A` of shape `(rows, cols)`.
pub fn mat_mul_vec(rows: usize, cols: usize, a_col_major: &[f64], v: &[f64]) -> Vec<f64> {
    assert_eq!(cols, v.len(), "Mat * Vec inner dimension mismatch");
    let mut out = vec![0.0; rows];
    for (c, &vc) in v.iter().enumerate() {
        for r in 0..rows {
            out[r] += a_col_major[c * rows + r] * vc;
        }
    }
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
    for c in 0..n {
        for p in 0..k {
            let bpc = b_col_major[c * b_rows + p];
            for r in 0..m {
                out[c * m + r] += a_col_major[p * m + r] * bpc;
            }
        }
    }
    out
}

/// Solves `A * x = b` via Gaussian elimination with partial pivoting (LU)
/// for a column-major square matrix `A` of shape `(n, n)`.
pub fn solve_lu(n: usize, a_col_major: &[f64], b: &[f64]) -> Result<Vec<f64>, String> {
    if a_col_major.len() != n * n {
        return Err("linear solve requires a square matrix".into());
    }
    if b.len() != n {
        return Err("linear solve RHS dimension mismatch".into());
    }

    let mut aug = vec![0.0; n * (n + 1)];
    for r in 0..n {
        for c in 0..n {
            aug[r * (n + 1) + c] = a_col_major[c * n + r];
        }
        aug[r * (n + 1) + n] = b[r];
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = aug[k * (n + 1) + k].abs();
        for r in (k + 1)..n {
            let v = aug[r * (n + 1) + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val <= 1e-15 {
            return Err("matrix is singular in linear solve".into());
        }
        if pivot_row != k {
            for c in k..=n {
                aug.swap(k * (n + 1) + c, pivot_row * (n + 1) + c);
            }
        }
        let diag = aug[k * (n + 1) + k];
        for r in (k + 1)..n {
            let factor = aug[r * (n + 1) + k] / diag;
            aug[r * (n + 1) + k] = 0.0;
            for c in (k + 1)..=n {
                aug[r * (n + 1) + c] -= factor * aug[k * (n + 1) + c];
            }
        }
    }

    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut sum = aug[r * (n + 1) + n];
        for c in (r + 1)..n {
            sum -= aug[r * (n + 1) + c] * x[c];
        }
        x[r] = sum / aug[r * (n + 1) + r];
    }
    Ok(x)
}

/// Trace (sum of main diagonal entries) of a square matrix.
pub fn trace(rows: usize, cols: usize, col_major: &[f64]) -> Result<f64, String> {
    if rows != cols {
        return Err(format!("trace requires a square matrix, found ({rows}, {cols})"));
    }
    let mut sum = 0.0;
    for i in 0..rows {
        sum += col_major[i * rows + i];
    }
    Ok(sum)
}

/// Determinant via LU decomposition with partial pivoting.
pub fn det(n: usize, col_major: &[f64]) -> Result<f64, String> {
    if col_major.len() != n * n {
        return Err("determinant requires a square matrix".into());
    }
    if n == 0 {
        return Ok(1.0);
    }
    let mut a = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            a[r * n + c] = col_major[c * n + r];
        }
    }
    let mut sign = 1.0;
    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val <= 1e-15 {
            return Ok(0.0);
        }
        if pivot_row != k {
            sign = -sign;
            for c in k..n {
                a.swap(k * n + c, pivot_row * n + c);
            }
        }
        let diag = a[k * n + k];
        for r in (k + 1)..n {
            let factor = a[r * n + k] / diag;
            for c in (k + 1)..n {
                a[r * n + c] -= factor * a[k * n + c];
            }
        }
    }
    let mut prod = sign;
    for i in 0..n {
        prod *= a[i * n + i];
    }
    Ok(prod)
}

/// Matrix inverse via Gauss-Jordan elimination with partial pivoting.
pub fn inv(n: usize, col_major: &[f64]) -> Result<Vec<f64>, String> {
    if col_major.len() != n * n {
        return Err("matrix inverse requires a square matrix".into());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let stride = 2 * n;
    let mut aug = vec![0.0; n * stride];
    for r in 0..n {
        for c in 0..n {
            aug[r * stride + c] = col_major[c * n + r];
        }
        aug[r * stride + n + r] = 1.0;
    }
    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = aug[k * stride + k].abs();
        for r in (k + 1)..n {
            let v = aug[r * stride + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val <= 1e-15 {
            return Err("matrix is singular in inverse".into());
        }
        if pivot_row != k {
            for c in 0..stride {
                aug.swap(k * stride + c, pivot_row * stride + c);
            }
        }
        let diag = aug[k * stride + k];
        for c in 0..stride {
            aug[k * stride + c] /= diag;
        }
        for r in 0..n {
            if r == k {
                continue;
            }
            let factor = aug[r * stride + k];
            if factor != 0.0 {
                for c in 0..stride {
                    aug[r * stride + c] -= factor * aug[k * stride + c];
                }
            }
        }
    }
    let mut out = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            out[c * n + r] = aug[r * stride + n + c];
        }
    }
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
