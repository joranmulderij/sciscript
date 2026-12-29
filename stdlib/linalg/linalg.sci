// Linear algebra routines (`linalg.solve`, `linalg.det`, `linalg.inv`, `linalg.trace`, `linalg.eye`, `linalg.outer`, `linalg.block_diag`, `linalg.diag`).

extern "C" fn sci_mat_solve<const N: int>(a: Mat<float, N, N>, b: Vec<float, N>) -> Vec<float, N>
extern "C" fn sci_mat_trace<const N: int, dim D>(a: Mat<float[D], N, N>) -> float[D]
extern "C" fn sci_mat_det<const N: int>(a: Mat<float, N, N>) -> float
extern "C" fn sci_mat_inv<const N: int>(a: Mat<float, N, N>) -> Mat<float, N, N>
extern "C" fn sci_mat_eye(n: int) -> Mat<float, ?, ?>
extern "C" fn sci_vec_outer(a: Vec<float, ?>, b: Vec<float, ?>) -> Mat<float, ?, ?>
extern "C" fn sci_mat_block_diag<dim D>(blocks: Vec<Mat<float[D], ?, ?>, ?>) -> Mat<float[D], ?, ?>
extern "C" fn sci_mat_diag_from_vec<dim D>(v: Vec<float[D], ?>) -> Mat<float[D], ?, ?>
extern "C" fn sci_mat_diag_to_vec<dim D>(a: Mat<float[D], ?, ?>) -> Vec<float[D], ?>
extern "C" fn sci_mat_vstack<dim D>(mats: Vec<Mat<float[D], ?, ?>, ?>) -> Mat<float[D], ?, ?>
extern "C" fn sci_mat_hstack<dim D>(mats: Vec<Mat<float[D], ?, ?>, ?>) -> Mat<float[D], ?, ?>

/// Solves the dense linear system `A * x = b` via LU factorization with partial pivoting.
pub fn solve<const N: int>(a: Mat<float, N, N>, b: Vec<float, N>) -> Vec<float, N> {
    sci_mat_solve(a, b)
}

/// Returns the trace (sum of diagonal entries) of a square matrix `A`.
pub fn trace<const N: int, dim D>(a: Mat<float[D], N, N>) -> float[D] {
    sci_mat_trace(a)
}

/// Returns the determinant of a square matrix `A`.
pub fn det<const N: int>(a: Mat<float, N, N>) -> float {
    sci_mat_det(a)
}

/// Returns the inverse `A^-1` of an invertible square matrix `A`.
pub fn inv<const N: int>(a: Mat<float, N, N>) -> Mat<float, N, N> {
    sci_mat_inv(a)
}

/// Returns an `n x n` identity matrix.
pub fn eye(n: int) -> Mat<float, ?, ?> {
    sci_mat_eye(n)
}

/// Returns the outer product `M[i, j] = a[i] * b[j]`.
pub fn outer(a: Vec<float, ?>, b: Vec<float, ?>) -> Mat<float, ?, ?> {
    sci_vec_outer(a, b)
}

/// Assembles a block-diagonal matrix from a vector of matrix blocks.
pub fn block_diag<dim D>(blocks: Vec<Mat<float[D], ?, ?>, ?>) -> Mat<float[D], ?, ?> {
    sci_mat_block_diag(blocks)
}

/// Constructs a diagonal matrix from vector `v`.
pub fn diag_mat<dim D>(v: Vec<float[D], ?>) -> Mat<float[D], ?, ?> {
    sci_mat_diag_from_vec(v)
}

/// Extracts the main diagonal of matrix `a` as a vector.
pub fn diag_vec<dim D>(a: Mat<float[D], ?, ?>) -> Vec<float[D], ?> {
    sci_mat_diag_to_vec(a)
}

/// Vertically stacks matrices with equal column counts.
pub fn vstack<dim D>(mats: Vec<Mat<float[D], ?, ?>, ?>) -> Mat<float[D], ?, ?> {
    sci_mat_vstack(mats)
}

/// Horizontally stacks matrices with equal row counts.
pub fn hstack<dim D>(mats: Vec<Mat<float[D], ?, ?>, ?>) -> Mat<float[D], ?, ?> {
    sci_mat_hstack(mats)
}
