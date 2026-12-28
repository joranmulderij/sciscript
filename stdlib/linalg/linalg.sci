// Linear algebra routines (`linalg.solve`).

extern "C" fn sci_mat_solve<const N: int>(a: Mat<float, N, N>, b: Vec<float, N>) -> Vec<float, N>

/// Solves the dense linear system `A * x = b` via LU factorization with partial pivoting.
pub fn solve<const N: int>(a: Mat<float, N, N>, b: Vec<float, N>) -> Vec<float, N> {
    sci_mat_solve(a, b)
}
