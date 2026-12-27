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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lu_linear_solve_exact() {
        // Column-major K = [200, -100, 0; -100, 200, -100; 0, -100, 100]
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
}
