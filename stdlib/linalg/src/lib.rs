//! High-performance dense linear algebra routines for SciScript (`std.linalg`),
//! backed by `faer` (cache-blocked Level-3 BLAS, SIMD microkernels, and partial-pivoting LU).

use faer::linalg::matmul::matmul;
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Accum, ColRef, MatMut, MatRef, Par};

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
    matmul(dst, Accum::Replace, a, rhs, 1.0, Par::Seq);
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
    matmul(dst, Accum::Replace, a, b, 1.0, Par::Seq);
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

use sciscript_rt::{
    sci_obj_vec_new, sci_obj_vec_set, sci_release, sci_runtime_error, SciMat, SciObjVec, SciVec,
};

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

// ============================================================================
// Forward-Mode AD (JVP) C ABI Exports for Dense Linear Algebra
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_dot(
    a: *mut SciVec,
    da: *mut SciVec,
    b: *mut SciVec,
    db: *mut SciVec,
) -> f64 {
    if a.is_null() || b.is_null() || (da.is_null() && db.is_null()) {
        return 0.0;
    }
    let sa = unsafe { (*a).as_slice() };
    let sb = unsafe { (*b).as_slice() };
    let mut res = 0.0;
    if !da.is_null() {
        res += dot(unsafe { (*da).as_slice() }, sb);
    }
    if !db.is_null() {
        res += dot(sa, unsafe { (*db).as_slice() });
    }
    res
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_norm(a: *mut SciVec, da: *mut SciVec) -> f64 {
    if a.is_null() || da.is_null() {
        return 0.0;
    }
    let sa = unsafe { (*a).as_slice() };
    let n = norm(sa);
    if n == 0.0 {
        return 0.0;
    }
    dot(sa, unsafe { (*da).as_slice() }) / n
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_transpose(dm: *mut SciMat) -> *mut SciMat {
    if dm.is_null() {
        return std::ptr::null_mut();
    }
    sci_mat_transpose(dm)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_mul_vec(
    m: *mut SciMat,
    dm: *mut SciMat,
    v: *mut SciVec,
    dv: *mut SciVec,
) -> *mut SciVec {
    if m.is_null() || v.is_null() || (dm.is_null() && dv.is_null()) {
        return std::ptr::null_mut();
    }
    let mm = unsafe { &*m };
    let sv = unsafe { (*v).as_slice() };
    let mut out = vec![0.0; mm.rows];
    if !dm.is_null() {
        let mdm = unsafe { &*dm };
        let t1 = mat_mul_vec(mdm.rows, mdm.cols, mdm.as_slice(), sv);
        for i in 0..out.len() {
            out[i] += t1[i];
        }
    }
    if !dv.is_null() {
        let sdv = unsafe { (*dv).as_slice() };
        let t2 = mat_mul_vec(mm.rows, mm.cols, mm.as_slice(), sdv);
        for i in 0..out.len() {
            out[i] += t2[i];
        }
    }
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_mul_mat(
    a: *mut SciMat,
    da: *mut SciMat,
    b: *mut SciMat,
    db: *mut SciMat,
) -> *mut SciMat {
    if a.is_null() || b.is_null() || (da.is_null() && db.is_null()) {
        return std::ptr::null_mut();
    }
    let ma = unsafe { &*a };
    let mb = unsafe { &*b };
    let mut out = vec![0.0; ma.rows * mb.cols];
    if !da.is_null() {
        let mda = unsafe { &*da };
        let t1 = mat_mul_mat(mda.rows, mda.cols, mda.as_slice(), mb.rows, mb.cols, mb.as_slice());
        for i in 0..out.len() {
            out[i] += t1[i];
        }
    }
    if !db.is_null() {
        let mdb = unsafe { &*db };
        let t2 = mat_mul_mat(ma.rows, ma.cols, ma.as_slice(), mdb.rows, mdb.cols, mdb.as_slice());
        for i in 0..out.len() {
            out[i] += t2[i];
        }
    }
    SciMat::from_col_major(ma.rows, mb.cols, out)
}

/// Forward-mode derivative of `x = A \ b`:
/// solves `A * dx = db - dA * x` reusing the already-computed primal solution `x`.
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_solve(
    a: *mut SciMat,
    da: *mut SciMat,
    b: *mut SciVec,
    db: *mut SciVec,
    x: *mut SciVec,
) -> *mut SciVec {
    if a.is_null() || b.is_null() || x.is_null() || (da.is_null() && db.is_null()) {
        return std::ptr::null_mut();
    }
    let ma = unsafe { &*a };
    let n = ma.rows;
    let mut rhs = if db.is_null() {
        vec![0.0; n]
    } else {
        unsafe { (*db).as_slice().to_vec() }
    };
    if !da.is_null() {
        let mda = unsafe { &*da };
        let sx = unsafe { (*x).as_slice() };
        let da_x = mat_mul_vec(mda.rows, mda.cols, mda.as_slice(), sx);
        for i in 0..n {
            rhs[i] -= da_x[i];
        }
    }
    match solve_lu(n, ma.as_slice(), &rhs) {
        Ok(dx) => SciVec::from_vec(dx),
        Err(msg) => {
            sci_runtime_error(&format!("linear solve tangent failed: {msg}"));
            SciVec::from_vec(vec![0.0; n])
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_trace(da: *mut SciMat) -> f64 {
    if da.is_null() {
        return 0.0;
    }
    sci_mat_trace(da)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_det(a: *mut SciMat, da: *mut SciMat) -> f64 {
    if a.is_null() || da.is_null() {
        return 0.0;
    }
    let ma = unsafe { &*a };
    let mda = unsafe { &*da };
    let n = ma.rows;
    if n == 0 || ma.rows != ma.cols {
        return 0.0;
    }
    let Ok(d) = det(n, ma.as_slice()) else {
        return 0.0;
    };
    let Ok(a_inv) = inv(n, ma.as_slice()) else {
        return 0.0;
    };
    let prod = mat_mul_mat(n, n, &a_inv, n, n, mda.as_slice());
    let tr = trace(n, n, &prod).unwrap_or(0.0);
    d * tr
}

/// Forward-mode derivative of `inv(A)` reusing the already-computed primal `a_inv`:
/// `d(A^{-1}) = -A^{-1} * dA * A^{-1}`.
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_inv(a_inv: *mut SciMat, da: *mut SciMat) -> *mut SciMat {
    if a_inv.is_null() || da.is_null() {
        return std::ptr::null_mut();
    }
    let mi = unsafe { &*a_inv };
    let mda = unsafe { &*da };
    let n = mi.rows;
    let tmp = mat_mul_mat(n, n, mi.as_slice(), n, n, mda.as_slice());
    let mut out = mat_mul_mat(n, n, &tmp, n, n, mi.as_slice());
    for v in &mut out {
        *v = -*v;
    }
    SciMat::from_col_major(n, n, out)
}

// ============================================================================
// Vectorized Forward-Mode AD Primitives (`sci_vad_*`)
// ============================================================================

#[inline]
unsafe fn vad_lane_ptr<T>(lanes: *mut SciObjVec, j: usize) -> *mut T {
    if lanes.is_null() {
        std::ptr::null_mut()
    } else {
        let sl = unsafe { (*lanes).as_slice() };
        sl.get(j).copied().unwrap_or(std::ptr::null_mut()) as *mut T
    }
}

#[inline]
fn vad_map_lanes_ptr<T, F: FnMut(usize) -> *mut T>(k: i64, mut f: F) -> *mut SciObjVec {
    let ku = k.max(0) as usize;
    if ku == 0 {
        return std::ptr::null_mut();
    }
    let mut ptrs: Vec<*mut u8> = Vec::with_capacity(ku);
    let mut any_non_null = false;
    for j in 0..ku {
        let p = f(j) as *mut u8;
        if !p.is_null() {
            any_non_null = true;
        }
        ptrs.push(p);
    }
    if !any_non_null {
        return std::ptr::null_mut();
    }
    let out = sci_obj_vec_new(k, 1);
    for (j, p) in ptrs.into_iter().enumerate() {
        if !p.is_null() {
            sci_obj_vec_set(out, j as i64, p);
            sci_release(p);
        }
    }
    out
}

#[inline]
fn vad_map_lanes_f64<F: FnMut(usize) -> f64>(k: i64, mut f: F) -> *mut SciVec {
    let ku = k.max(0) as usize;
    if ku == 0 {
        return std::ptr::null_mut();
    }
    let mut out = Vec::with_capacity(ku);
    let mut any_nonzero = false;
    for j in 0..ku {
        let v = f(j);
        if v != 0.0 {
            any_nonzero = true;
        }
        out.push(v);
    }
    if !any_nonzero {
        return std::ptr::null_mut();
    }
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_dot(
    a: *mut SciVec,
    da: *mut SciObjVec,
    b: *mut SciVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return std::ptr::null_mut();
    }
    vad_map_lanes_f64(k, |j| unsafe {
        sci_ad_vec_dot(a, vad_lane_ptr(da, j), b, vad_lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_norm(a: *mut SciVec, da: *mut SciObjVec, k: i64) -> *mut SciVec {
    if a.is_null() || da.is_null() {
        return std::ptr::null_mut();
    }
    vad_map_lanes_f64(k, |j| sci_ad_vec_norm(a, unsafe { vad_lane_ptr(da, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_transpose(dm: *mut SciObjVec, k: i64) -> *mut SciObjVec {
    if dm.is_null() {
        return std::ptr::null_mut();
    }
    vad_map_lanes_ptr(k, |j| sci_ad_mat_transpose(unsafe { vad_lane_ptr(dm, j) }))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_mul_vec(
    a: *mut SciMat,
    da: *mut SciObjVec,
    v: *mut SciVec,
    dv: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && dv.is_null() {
        return std::ptr::null_mut();
    }
    vad_map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_mul_vec(a, vad_lane_ptr(da, j), v, vad_lane_ptr(dv, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_mul_mat(
    a: *mut SciMat,
    da: *mut SciObjVec,
    b: *mut SciMat,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return std::ptr::null_mut();
    }
    vad_map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_mul_mat(a, vad_lane_ptr(da, j), b, vad_lane_ptr(db, j))
    })
}

/// Vectorized forward-mode derivative of `x = A \ b`:
/// factorizes `A` **once** with LU and solves `A * dx_j = db_j - dA_j * x` across all `k`
/// directions simultaneously via a single blocked multi-RHS triangular solve!
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_solve(
    a: *mut SciMat,
    da: *mut SciObjVec,
    b: *mut SciVec,
    db: *mut SciObjVec,
    x: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    let ku = k.max(0) as usize;
    if ku == 0 || a.is_null() || b.is_null() || x.is_null() || (da.is_null() && db.is_null()) {
        return std::ptr::null_mut();
    }
    let ma = unsafe { &*a };
    let n = ma.rows;
    if n == 0 {
        return vad_map_lanes_ptr(k, |_| SciVec::from_vec(Vec::new()));
    }
    if ma.rows != ma.cols {
        sci_runtime_error("linear solve tangent requires a square matrix");
        return std::ptr::null_mut();
    }

    let a_ref = MatRef::from_column_major_slice(ma.as_slice(), n, n);
    let lu = a_ref.partial_piv_lu();
    let u = lu.U();
    for i in 0..n {
        if u[(i, i)].abs() <= 1e-15 {
            sci_runtime_error("linear solve tangent failed: matrix is singular in linear solve");
            return std::ptr::null_mut();
        }
    }

    let sx = unsafe { (*x).as_slice() };
    // Build an (n x k) column-major RHS matrix: col j = db_j - dA_j * x
    let mut rhs_all = vec![0.0; n * ku];
    for j in 0..ku {
        let col = &mut rhs_all[j * n..(j + 1) * n];
        let db_j: *mut SciVec = unsafe { vad_lane_ptr(db, j) };
        if !db_j.is_null() {
            let sdb = unsafe { (*db_j).as_slice() };
            for i in 0..n.min(sdb.len()) {
                col[i] = sdb[i];
            }
        }
        let da_j: *mut SciMat = unsafe { vad_lane_ptr(da, j) };
        if !da_j.is_null() {
            let mda = unsafe { &*da_j };
            let da_x = mat_mul_vec(mda.rows, mda.cols, mda.as_slice(), sx);
            for i in 0..n.min(da_x.len()) {
                col[i] -= da_x[i];
            }
        }
    }

    let rhs_mat = MatMut::from_column_major_slice_mut(&mut rhs_all, n, ku);
    lu.solve_in_place(rhs_mat);

    let out = sci_obj_vec_new(k, 1);
    for j in 0..ku {
        let dx_j = SciVec::from_vec(rhs_all[j * n..(j + 1) * n].to_vec());
        sci_obj_vec_set(out, j as i64, dx_j as *mut u8);
        sci_release(dx_j as *mut u8);
    }
    out
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_trace(da: *mut SciObjVec, k: i64) -> *mut SciVec {
    if da.is_null() {
        return std::ptr::null_mut();
    }
    vad_map_lanes_f64(k, |j| sci_ad_mat_trace(unsafe { vad_lane_ptr(da, j) }))
}

/// Vectorized forward-mode derivative of `det(A)`:
/// computes `det(A)` and `A^{-1}` **once** and evaluates `det(A) * tr(A^{-1} dA_j)` for all `k` lanes.
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_det(a: *mut SciMat, da: *mut SciObjVec, k: i64) -> *mut SciVec {
    let ku = k.max(0) as usize;
    if ku == 0 || a.is_null() || da.is_null() {
        return std::ptr::null_mut();
    }
    let ma = unsafe { &*a };
    let n = ma.rows;
    if n == 0 || ma.rows != ma.cols {
        return std::ptr::null_mut();
    }
    let Ok(d) = det(n, ma.as_slice()) else {
        return std::ptr::null_mut();
    };
    let Ok(a_inv) = inv(n, ma.as_slice()) else {
        return std::ptr::null_mut();
    };
    vad_map_lanes_f64(k, |j| {
        let da_j: *mut SciMat = unsafe { vad_lane_ptr(da, j) };
        if da_j.is_null() {
            return 0.0;
        }
        let mda = unsafe { &*da_j };
        let prod = mat_mul_mat(n, n, &a_inv, n, n, mda.as_slice());
        d * trace(n, n, &prod).unwrap_or(0.0)
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_inv(
    a_inv: *mut SciMat,
    da: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if a_inv.is_null() || da.is_null() {
        return std::ptr::null_mut();
    }
    vad_map_lanes_ptr(k, |j| sci_ad_mat_inv(a_inv, unsafe { vad_lane_ptr(da, j) }))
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
        ("sci_ad_vec_dot", sci_ad_vec_dot as *const u8),
        ("sci_ad_vec_norm", sci_ad_vec_norm as *const u8),
        ("sci_ad_mat_transpose", sci_ad_mat_transpose as *const u8),
        ("sci_ad_mat_mul_vec", sci_ad_mat_mul_vec as *const u8),
        ("sci_ad_mat_mul_mat", sci_ad_mat_mul_mat as *const u8),
        ("sci_ad_mat_solve", sci_ad_mat_solve as *const u8),
        ("sci_ad_mat_trace", sci_ad_mat_trace as *const u8),
        ("sci_ad_mat_det", sci_ad_mat_det as *const u8),
        ("sci_ad_mat_inv", sci_ad_mat_inv as *const u8),
        ("sci_vad_vec_dot", sci_vad_vec_dot as *const u8),
        ("sci_vad_vec_norm", sci_vad_vec_norm as *const u8),
        ("sci_vad_mat_transpose", sci_vad_mat_transpose as *const u8),
        ("sci_vad_mat_mul_vec", sci_vad_mat_mul_vec as *const u8),
        ("sci_vad_mat_mul_mat", sci_vad_mat_mul_mat as *const u8),
        ("sci_vad_mat_solve", sci_vad_mat_solve as *const u8),
        ("sci_vad_mat_trace", sci_vad_mat_trace as *const u8),
        ("sci_vad_mat_det", sci_vad_mat_det as *const u8),
        ("sci_vad_mat_inv", sci_vad_mat_inv as *const u8),
    ]
}
