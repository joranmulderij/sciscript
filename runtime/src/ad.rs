//! Forward-mode automatic differentiation (JVP) runtime primitives for
//! vectors, matrices, tuples/structs/enums, and object vectors.
//!
//! Shadow tangent convention:
//! - A `null` shadow pointer represents identically zero tangents everywhere inside
//!   the corresponding primal container.
//! - A non-null shadow pointer has the exact same runtime container type and shape
//!   as its primal, holding elementwise/fieldwise tangents.

use std::ptr;

use super::*;

#[inline]
fn apply_assign_op_deriv(cur: f64, dcur: f64, rhs: f64, drhs: f64, op: i64) -> f64 {
    match op {
        1 => dcur + drhs,
        2 => dcur - drhs,
        3 => dcur * rhs + cur * drhs,
        4 => (dcur * rhs - cur * drhs) / (rhs * rhs),
        _ => drhs,
    }
}

#[inline]
fn map_unary_deriv_elem(x: f64, dx: f64, op: i64) -> f64 {
    if dx == 0.0 {
        return 0.0;
    }
    match op {
        0 => x.cos() * dx,                                      // sin
        1 => -x.sin() * dx,                                     // cos
        2 => {
            let c = x.cos();
            dx / (c * c)
        }                                                       // tan
        3 => x.exp() * dx,                                      // exp
        4 => dx / x,                                            // ln
        5 => dx / (2.0 * x.sqrt()),                             // sqrt
        6 => sci_ad_abs_deriv(x, dx),                           // abs
        7 => dx / (x * std::f64::consts::LN_10),                // log10
        8 => {
            let c = x.cbrt();
            dx / (3.0 * c * c)
        }                                                       // cbrt
        _ => 0.0,
    }
}

// ============================================================================
// Generic Shadow Container Management
// ============================================================================

/// Allocates a zero-tangent container matching the runtime type and shape of `primal`.
/// Returns null for non-differentiable heap types (`SciStr`, `SciExtern`) or null.
#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_zero_like(primal: *mut u8) -> *mut u8 {
    if primal.is_null() {
        return ptr::null_mut();
    }
    let kind = unsafe { (*(primal as *const RcHeader)).kind };
    match kind {
        RC_KIND_VEC => {
            let v = unsafe { &*(primal as *const SciVec) };
            SciVec::from_vec(vec![0.0; v.as_slice().len()]) as *mut u8
        }
        RC_KIND_MAT => {
            let m = unsafe { &*(primal as *const SciMat) };
            SciMat::from_col_major(m.rows, m.cols, vec![0.0; m.rows * m.cols]) as *mut u8
        }
        RC_KIND_TUPLE => {
            let t = unsafe { &*(primal as *const SciTuple) };
            SciTuple::new_boxed(vec![0u64; t.len], vec![false; t.len]) as *mut u8
        }
        RC_KIND_OBJ_VEC => {
            let ov = unsafe { &*(primal as *const SciObjVec) };
            SciObjVec::from_elems(vec![ptr::null_mut(); ov.len], true) as *mut u8
        }
        _ => ptr::null_mut(),
    }
}

/// Ensures a non-null mutable shadow container exists for `primal`:
/// retains and returns `shadow` if non-null, otherwise allocates `sci_ad_zero_like(primal)`.
#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_ensure_shadow(primal: *mut u8, shadow: *mut u8) -> *mut u8 {
    if !shadow.is_null() {
        sci_retain(shadow);
        return shadow;
    }
    sci_ad_zero_like(primal)
}

/// Shallow-copies `shadow` if non-null, otherwise allocates `sci_ad_zero_like(primal)`.
#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_copy_or_zero(primal: *mut u8, shadow: *mut u8) -> *mut u8 {
    if !shadow.is_null() {
        return sci_copy(shadow);
    }
    sci_ad_zero_like(primal)
}

/// Deep-copies `shadow` if non-null, otherwise allocates `sci_ad_zero_like(primal)`.
#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_deepcopy_or_zero(primal: *mut u8, shadow: *mut u8) -> *mut u8 {
    if !shadow.is_null() {
        return sci_deepcopy(shadow);
    }
    sci_ad_zero_like(primal)
}

// ============================================================================
// Scalar Math AD Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_hypot(x: f64, dx: f64, y: f64, dy: f64) -> f64 {
    if dx == 0.0 && dy == 0.0 {
        return 0.0;
    }
    let h = x.hypot(y);
    if h == 0.0 {
        0.0
    } else {
        (x * dx + y * dy) / h
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_atan2(y: f64, dy: f64, x: f64, dx: f64) -> f64 {
    if dx == 0.0 && dy == 0.0 {
        return 0.0;
    }
    let r2 = x * x + y * y;
    if r2 == 0.0 {
        0.0
    } else {
        (x * dy - y * dx) / r2
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_cbrt(x: f64, dx: f64) -> f64 {
    if dx == 0.0 {
        return 0.0;
    }
    let c = x.cbrt();
    dx / (3.0 * c * c)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_clamp_f64(
    x: f64,
    dx: f64,
    lo: f64,
    dlo: f64,
    hi: f64,
    dhi: f64,
) -> f64 {
    if x < lo {
        dlo
    } else if x > hi {
        dhi
    } else {
        dx
    }
}

// ============================================================================
// Null-Safe Element Access & Mutation (Mirroring Inline MIR Ops)
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_get(dv: *mut SciVec, idx: i64) -> f64 {
    if dv.is_null() {
        return 0.0;
    }
    sci_vec_get(dv, idx)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_set(dv: *mut SciVec, idx: i64, dval: f64) {
    if dv.is_null() {
        return;
    }
    sci_vec_set(dv, idx, dval);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_get(dm: *mut SciMat, row: i64, col: i64) -> f64 {
    if dm.is_null() {
        return 0.0;
    }
    sci_mat_get(dm, row, col)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_set(dm: *mut SciMat, row: i64, col: i64, dval: f64) {
    if dm.is_null() {
        return;
    }
    sci_mat_set(dm, row, col, dval);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_tuple_get_f64(dt: *mut SciTuple, idx: i64) -> f64 {
    if dt.is_null() {
        return 0.0;
    }
    sci_tuple_get_f64(dt, idx)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_tuple_set_f64(dt: *mut SciTuple, idx: i64, dval: f64) {
    if dt.is_null() {
        return;
    }
    sci_tuple_set_f64(dt, idx, dval);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_tuple_get_ptr(dt: *mut SciTuple, idx: i64) -> *mut u8 {
    if dt.is_null() {
        return ptr::null_mut();
    }
    sci_tuple_get_ptr(dt, idx)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_tuple_set_ptr(dt: *mut SciTuple, idx: i64, dval: *mut u8) {
    if dt.is_null() {
        return;
    }
    sci_tuple_set_ptr(dt, idx, dval);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_get(dv: *mut SciObjVec, idx: i64) -> *mut u8 {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_obj_vec_get(dv, idx)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_set(dv: *mut SciObjVec, idx: i64, dval: *mut u8) {
    if dv.is_null() {
        return;
    }
    sci_obj_vec_set(dv, idx, dval);
}

// ============================================================================
// Vector AD Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_linspace(dstart: f64, dstop: f64, n: i64) -> *mut SciVec {
    if dstart == 0.0 && dstop == 0.0 {
        return ptr::null_mut();
    }
    sci_vec_linspace(dstart, dstop, n)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_add(da: *mut SciVec, db: *mut SciVec) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    if da.is_null() {
        return sci_vec_copy(db);
    }
    if db.is_null() {
        return sci_vec_copy(da);
    }
    sci_vec_add(da, db)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_sub(da: *mut SciVec, db: *mut SciVec) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    if da.is_null() {
        let sb = unsafe { (*db).as_slice() };
        return SciVec::from_vec(sb.iter().map(|&x| -x).collect());
    }
    if db.is_null() {
        return sci_vec_copy(da);
    }
    sci_vec_sub(da, db)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_mul(
    a: *mut SciVec,
    da: *mut SciVec,
    b: *mut SciVec,
    db: *mut SciVec,
) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    let sa = unsafe { (*a).as_slice() };
    let sb = unsafe { (*b).as_slice() };
    let n = sa.len();
    let mut out = vec![0.0; n];
    if !da.is_null() {
        let sda = unsafe { (*da).as_slice() };
        for i in 0..n {
            out[i] += sda[i] * sb[i];
        }
    }
    if !db.is_null() {
        let sdb = unsafe { (*db).as_slice() };
        for i in 0..n {
            out[i] += sa[i] * sdb[i];
        }
    }
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_div(
    a: *mut SciVec,
    da: *mut SciVec,
    b: *mut SciVec,
    db: *mut SciVec,
) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    let sa = unsafe { (*a).as_slice() };
    let sb = unsafe { (*b).as_slice() };
    let n = sa.len();
    let sda = if da.is_null() { None } else { Some(unsafe { (*da).as_slice() }) };
    let sdb = if db.is_null() { None } else { Some(unsafe { (*db).as_slice() }) };
    let mut out = vec![0.0; n];
    for i in 0..n {
        let da_i = sda.map_or(0.0, |s| s[i]);
        let db_i = sdb.map_or(0.0, |s| s[i]);
        out[i] = (da_i * sb[i] - sa[i] * db_i) / (sb[i] * sb[i]);
    }
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_scale(
    v: *mut SciVec,
    dv: *mut SciVec,
    s: f64,
    ds: f64,
) -> *mut SciVec {
    if dv.is_null() && ds == 0.0 {
        return ptr::null_mut();
    }
    let sv = unsafe { (*v).as_slice() };
    let n = sv.len();
    let mut out = vec![0.0; n];
    if !dv.is_null() {
        let sdv = unsafe { (*dv).as_slice() };
        for i in 0..n {
            out[i] += sdv[i] * s;
        }
    }
    if ds != 0.0 {
        for i in 0..n {
            out[i] += sv[i] * ds;
        }
    }
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_add_scalar(
    v: *mut SciVec,
    dv: *mut SciVec,
    ds: f64,
) -> *mut SciVec {
    if dv.is_null() && ds == 0.0 {
        return ptr::null_mut();
    }
    if dv.is_null() {
        let n = unsafe { (*v).as_slice().len() };
        return SciVec::from_vec(vec![ds; n]);
    }
    let sdv = unsafe { (*dv).as_slice() };
    SciVec::from_vec(sdv.iter().map(|&x| x + ds).collect())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_pow_scalar(
    v: *mut SciVec,
    dv: *mut SciVec,
    p: f64,
    dp: f64,
) -> *mut SciVec {
    if dv.is_null() && dp == 0.0 {
        return ptr::null_mut();
    }
    let sv = unsafe { (*v).as_slice() };
    let sdv = if dv.is_null() { None } else { Some(unsafe { (*dv).as_slice() }) };
    let out = (0..sv.len())
        .map(|i| sci_ad_pow_deriv(sv[i], sdv.map_or(0.0, |s| s[i]), p, dp))
        .collect();
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_map_unary(
    v: *mut SciVec,
    dv: *mut SciVec,
    op: i64,
) -> *mut SciVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    let sv = unsafe { (*v).as_slice() };
    let sdv = unsafe { (*dv).as_slice() };
    let out = sv
        .iter()
        .zip(sdv.iter())
        .map(|(&x, &dx)| map_unary_deriv_elem(x, dx, op))
        .collect();
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_cross(
    a: *mut SciVec,
    da: *mut SciVec,
    b: *mut SciVec,
    db: *mut SciVec,
) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    let sa = unsafe { (*a).as_slice() };
    let sb = unsafe { (*b).as_slice() };
    let mut out = vec![0.0; 3];
    if !da.is_null() {
        let sda = unsafe { (*da).as_slice() };
        out[0] += sda[1] * sb[2] - sda[2] * sb[1];
        out[1] += sda[2] * sb[0] - sda[0] * sb[2];
        out[2] += sda[0] * sb[1] - sda[1] * sb[0];
    }
    if !db.is_null() {
        let sdb = unsafe { (*db).as_slice() };
        out[0] += sa[1] * sdb[2] - sa[2] * sdb[1];
        out[1] += sa[2] * sdb[0] - sa[0] * sdb[2];
        out[2] += sa[0] * sdb[1] - sa[1] * sdb[0];
    }
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_outer(
    a: *mut SciVec,
    da: *mut SciVec,
    b: *mut SciVec,
    db: *mut SciVec,
) -> *mut SciMat {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    let sa = unsafe { (*a).as_slice() };
    let sb = unsafe { (*b).as_slice() };
    let m = sa.len();
    let n = sb.len();
    let mut out = vec![0.0; m * n];
    if !da.is_null() {
        let sda = unsafe { (*da).as_slice() };
        for j in 0..n {
            let bj = sb[j];
            for i in 0..m {
                out[j * m + i] += sda[i] * bj;
            }
        }
    }
    if !db.is_null() {
        let sdb = unsafe { (*db).as_slice() };
        for j in 0..n {
            let dbj = sdb[j];
            for i in 0..m {
                out[j * m + i] += sa[i] * dbj;
            }
        }
    }
    SciMat::from_col_major(m, n, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_sum(da: *mut SciVec) -> f64 {
    if da.is_null() {
        return 0.0;
    }
    sci_vec_sum(da)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_min(a: *mut SciVec, da: *mut SciVec) -> f64 {
    if a.is_null() || da.is_null() {
        return 0.0;
    }
    let sa = unsafe { (*a).as_slice() };
    let sda = unsafe { (*da).as_slice() };
    if sa.is_empty() {
        return 0.0;
    }
    let mut best_i = 0;
    for i in 1..sa.len() {
        if sa[i] < sa[best_i] {
            best_i = i;
        }
    }
    sda[best_i]
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_max(a: *mut SciVec, da: *mut SciVec) -> f64 {
    if a.is_null() || da.is_null() {
        return 0.0;
    }
    let sa = unsafe { (*a).as_slice() };
    let sda = unsafe { (*da).as_slice() };
    if sa.is_empty() {
        return 0.0;
    }
    let mut best_i = 0;
    for i in 1..sa.len() {
        if sa[i] > sa[best_i] {
            best_i = i;
        }
    }
    sda[best_i]
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_copy(dv: *mut SciVec) -> *mut SciVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_vec_copy(dv)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_slice(
    dv: *mut SciVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
) -> *mut SciVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_vec_slice(dv, start, has_start, end, has_end, inclusive)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_gather(dv: *mut SciVec, idxs: *mut SciVec) -> *mut SciVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_vec_gather(dv, idxs)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_mask_get(dv: *mut SciVec, mask: *mut SciVec) -> *mut SciVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_vec_mask_get(dv, mask)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_concat(
    vecs: *mut SciObjVec,
    dvecs: *mut SciObjVec,
) -> *mut SciVec {
    if vecs.is_null() || dvecs.is_null() {
        return ptr::null_mut();
    }
    let ps = unsafe { (*vecs).as_slice() };
    let dps = unsafe { (*dvecs).as_slice() };
    let mut any_non_null = false;
    let mut total = 0usize;
    for (&p, &dp) in ps.iter().zip(dps.iter()) {
        if !p.is_null() {
            total += unsafe { (*(p as *const SciVec)).as_slice().len() };
        }
        if !dp.is_null() {
            any_non_null = true;
        }
    }
    if !any_non_null {
        return ptr::null_mut();
    }
    let mut out = Vec::with_capacity(total);
    for (&p, &dp) in ps.iter().zip(dps.iter()) {
        if !dp.is_null() {
            out.extend_from_slice(unsafe { (*(dp as *const SciVec)).as_slice() });
        } else if !p.is_null() {
            let n = unsafe { (*(p as *const SciVec)).as_slice().len() };
            out.resize(out.len() + n, 0.0);
        }
    }
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_vec_push(dv: *mut SciVec, dval: f64) {
    if dv.is_null() {
        return;
    }
    sci_vec_push(dv, dval);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_pop(dv: *mut SciVec, elem_kind: i64) -> *mut SciTuple {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_vec_pop(dv, elem_kind)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_extend(
    ddst: *mut SciVec,
    src: *mut SciVec,
    dsrc: *mut SciVec,
) {
    if ddst.is_null() || src.is_null() {
        return;
    }
    if !dsrc.is_null() {
        sci_vec_extend(ddst, dsrc);
    } else {
        let n = unsafe { (*src).as_slice().len() };
        unsafe {
            (*ddst).with_vec(|v| v.resize(v.len() + n, 0.0));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_clear(dv: *mut SciVec) {
    if dv.is_null() {
        return;
    }
    sci_vec_clear(dv);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_insert(dv: *mut SciVec, idx: i64, dval: f64) {
    if dv.is_null() {
        return;
    }
    sci_vec_insert(dv, idx, dval);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_remove(dv: *mut SciVec, idx: i64) -> f64 {
    if dv.is_null() {
        return 0.0;
    }
    sci_vec_remove(dv, idx)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_reverse(dv: *mut SciVec) {
    if dv.is_null() {
        return;
    }
    sci_vec_reverse(dv);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_slice_set(
    v: *mut SciVec,
    dv: *mut SciVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    rhs: *mut SciVec,
    drhs: *mut SciVec,
    op: i64,
) {
    if dv.is_null() || v.is_null() || rhs.is_null() {
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some((lo, hi)) =
        resolve_range_checked(len, start, has_start, end, has_end, inclusive, "vector")
    else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != hi - lo {
        return;
    }
    let drhs_owned: Option<Vec<f64>> = if !drhs.is_null() && dv == drhs {
        Some(unsafe { (*drhs).as_slice().to_vec() })
    } else {
        None
    };
    let drdata: Option<&[f64]> = match &drhs_owned {
        Some(buf) => Some(buf.as_slice()),
        None => {
            if drhs.is_null() {
                None
            } else {
                Some(unsafe { (*drhs).as_slice() })
            }
        }
    };
    let v_slice = unsafe { (*v).as_slice() };
    let dv_slice = unsafe { (*dv).as_mut_slice() };
    for (k, i) in (lo..hi).enumerate() {
        let dr = drdata.map_or(0.0, |s| s[k]);
        dv_slice[i] = apply_assign_op_deriv(v_slice[i], dv_slice[i], rdata[k], dr, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_slice_set_scalar(
    v: *mut SciVec,
    dv: *mut SciVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dv.is_null() || v.is_null() {
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some((lo, hi)) =
        resolve_range_checked(len, start, has_start, end, has_end, inclusive, "vector")
    else {
        return;
    };
    let v_slice = unsafe { (*v).as_slice() };
    let dv_slice = unsafe { (*dv).as_mut_slice() };
    for i in lo..hi {
        dv_slice[i] = apply_assign_op_deriv(v_slice[i], dv_slice[i], val, dval, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_scatter(
    v: *mut SciVec,
    dv: *mut SciVec,
    idxs: *mut SciVec,
    rhs: *mut SciVec,
    drhs: *mut SciVec,
    op: i64,
) {
    if dv.is_null() || v.is_null() || rhs.is_null() {
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(indices) = resolve_index_vec(idxs, len, "vector") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != indices.len() {
        return;
    }
    let drhs_owned: Option<Vec<f64>> = if !drhs.is_null() && dv == drhs {
        Some(unsafe { (*drhs).as_slice().to_vec() })
    } else {
        None
    };
    let drdata: Option<&[f64]> = match &drhs_owned {
        Some(buf) => Some(buf.as_slice()),
        None => {
            if drhs.is_null() {
                None
            } else {
                Some(unsafe { (*drhs).as_slice() })
            }
        }
    };
    let v_slice = unsafe { (*v).as_slice() };
    let dv_slice = unsafe { (*dv).as_mut_slice() };
    for (k, idx) in indices.into_iter().enumerate() {
        let dr = drdata.map_or(0.0, |s| s[k]);
        dv_slice[idx] = apply_assign_op_deriv(v_slice[idx], dv_slice[idx], rdata[k], dr, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_scatter_scalar(
    v: *mut SciVec,
    dv: *mut SciVec,
    idxs: *mut SciVec,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dv.is_null() || v.is_null() {
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(indices) = resolve_index_vec(idxs, len, "vector") else {
        return;
    };
    let v_slice = unsafe { (*v).as_slice() };
    let dv_slice = unsafe { (*dv).as_mut_slice() };
    for idx in indices {
        dv_slice[idx] = apply_assign_op_deriv(v_slice[idx], dv_slice[idx], val, dval, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_mask_set(
    v: *mut SciVec,
    dv: *mut SciVec,
    mask: *mut SciVec,
    rhs: *mut SciVec,
    drhs: *mut SciVec,
    op: i64,
) {
    if dv.is_null() || v.is_null() || rhs.is_null() {
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(indices) = resolve_mask_vec(mask, len, "vector") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != indices.len() {
        return;
    }
    let drhs_owned: Option<Vec<f64>> = if !drhs.is_null() && dv == drhs {
        Some(unsafe { (*drhs).as_slice().to_vec() })
    } else {
        None
    };
    let drdata: Option<&[f64]> = match &drhs_owned {
        Some(buf) => Some(buf.as_slice()),
        None => {
            if drhs.is_null() {
                None
            } else {
                Some(unsafe { (*drhs).as_slice() })
            }
        }
    };
    let v_slice = unsafe { (*v).as_slice() };
    let dv_slice = unsafe { (*dv).as_mut_slice() };
    for (k, idx) in indices.into_iter().enumerate() {
        let dr = drdata.map_or(0.0, |s| s[k]);
        dv_slice[idx] = apply_assign_op_deriv(v_slice[idx], dv_slice[idx], rdata[k], dr, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_vec_mask_set_scalar(
    v: *mut SciVec,
    dv: *mut SciVec,
    mask: *mut SciVec,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dv.is_null() || v.is_null() {
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(indices) = resolve_mask_vec(mask, len, "vector") else {
        return;
    };
    let v_slice = unsafe { (*v).as_slice() };
    let dv_slice = unsafe { (*dv).as_mut_slice() };
    for idx in indices {
        dv_slice[idx] = apply_assign_op_deriv(v_slice[idx], dv_slice[idx], val, dval, op);
    }
}

// ============================================================================
// Matrix AD Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_add(da: *mut SciMat, db: *mut SciMat) -> *mut SciMat {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    if da.is_null() {
        return sci_mat_copy(db);
    }
    if db.is_null() {
        return sci_mat_copy(da);
    }
    sci_mat_add(da, db)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_sub(da: *mut SciMat, db: *mut SciMat) -> *mut SciMat {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    if da.is_null() {
        let mb = unsafe { &*db };
        return SciMat::from_col_major(mb.rows, mb.cols, mb.as_slice().iter().map(|&x| -x).collect());
    }
    if db.is_null() {
        return sci_mat_copy(da);
    }
    sci_mat_sub(da, db)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_mul_elem(
    a: *mut SciMat,
    da: *mut SciMat,
    b: *mut SciMat,
    db: *mut SciMat,
) -> *mut SciMat {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    let ma = unsafe { &*a };
    let sa = ma.as_slice();
    let sb = unsafe { (*b).as_slice() };
    let n = sa.len();
    let mut out = vec![0.0; n];
    if !da.is_null() {
        let sda = unsafe { (*da).as_slice() };
        for i in 0..n {
            out[i] += sda[i] * sb[i];
        }
    }
    if !db.is_null() {
        let sdb = unsafe { (*db).as_slice() };
        for i in 0..n {
            out[i] += sa[i] * sdb[i];
        }
    }
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_div_elem(
    a: *mut SciMat,
    da: *mut SciMat,
    b: *mut SciMat,
    db: *mut SciMat,
) -> *mut SciMat {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    let ma = unsafe { &*a };
    let sa = ma.as_slice();
    let sb = unsafe { (*b).as_slice() };
    let sda = if da.is_null() { None } else { Some(unsafe { (*da).as_slice() }) };
    let sdb = if db.is_null() { None } else { Some(unsafe { (*db).as_slice() }) };
    let n = sa.len();
    let mut out = vec![0.0; n];
    for i in 0..n {
        let da_i = sda.map_or(0.0, |s| s[i]);
        let db_i = sdb.map_or(0.0, |s| s[i]);
        out[i] = (da_i * sb[i] - sa[i] * db_i) / (sb[i] * sb[i]);
    }
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_scale(
    m: *mut SciMat,
    dm: *mut SciMat,
    s: f64,
    ds: f64,
) -> *mut SciMat {
    if dm.is_null() && ds == 0.0 {
        return ptr::null_mut();
    }
    let mm = unsafe { &*m };
    let sm = mm.as_slice();
    let n = sm.len();
    let mut out = vec![0.0; n];
    if !dm.is_null() {
        let sdm = unsafe { (*dm).as_slice() };
        for i in 0..n {
            out[i] += sdm[i] * s;
        }
    }
    if ds != 0.0 {
        for i in 0..n {
            out[i] += sm[i] * ds;
        }
    }
    SciMat::from_col_major(mm.rows, mm.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_add_scalar(
    m: *mut SciMat,
    dm: *mut SciMat,
    ds: f64,
) -> *mut SciMat {
    if dm.is_null() && ds == 0.0 {
        return ptr::null_mut();
    }
    let mm = unsafe { &*m };
    if dm.is_null() {
        return SciMat::from_col_major(mm.rows, mm.cols, vec![ds; mm.rows * mm.cols]);
    }
    let sdm = unsafe { (*dm).as_slice() };
    SciMat::from_col_major(mm.rows, mm.cols, sdm.iter().map(|&x| x + ds).collect())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_pow_scalar(
    m: *mut SciMat,
    dm: *mut SciMat,
    p: f64,
    dp: f64,
) -> *mut SciMat {
    if dm.is_null() && dp == 0.0 {
        return ptr::null_mut();
    }
    let mm = unsafe { &*m };
    let sm = mm.as_slice();
    let sdm = if dm.is_null() { None } else { Some(unsafe { (*dm).as_slice() }) };
    let out = (0..sm.len())
        .map(|i| sci_ad_pow_deriv(sm[i], sdm.map_or(0.0, |s| s[i]), p, dp))
        .collect();
    SciMat::from_col_major(mm.rows, mm.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_map_unary(
    m: *mut SciMat,
    dm: *mut SciMat,
    op: i64,
) -> *mut SciMat {
    if dm.is_null() {
        return ptr::null_mut();
    }
    let mm = unsafe { &*m };
    let sm = mm.as_slice();
    let sdm = unsafe { (*dm).as_slice() };
    let out = sm
        .iter()
        .zip(sdm.iter())
        .map(|(&x, &dx)| map_unary_deriv_elem(x, dx, op))
        .collect();
    SciMat::from_col_major(mm.rows, mm.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_sum(dm: *mut SciMat) -> f64 {
    if dm.is_null() {
        return 0.0;
    }
    sci_mat_sum(dm)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_min(m: *mut SciMat, dm: *mut SciMat) -> f64 {
    if m.is_null() || dm.is_null() {
        return 0.0;
    }
    let sm = unsafe { (*m).as_slice() };
    let sdm = unsafe { (*dm).as_slice() };
    if sm.is_empty() {
        return 0.0;
    }
    let mut best_i = 0;
    for i in 1..sm.len() {
        if sm[i] < sm[best_i] {
            best_i = i;
        }
    }
    sdm[best_i]
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_max(m: *mut SciMat, dm: *mut SciMat) -> f64 {
    if m.is_null() || dm.is_null() {
        return 0.0;
    }
    let sm = unsafe { (*m).as_slice() };
    let sdm = unsafe { (*dm).as_slice() };
    if sm.is_empty() {
        return 0.0;
    }
    let mut best_i = 0;
    for i in 1..sm.len() {
        if sm[i] > sm[best_i] {
            best_i = i;
        }
    }
    sdm[best_i]
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_norm(m: *mut SciMat, dm: *mut SciMat) -> f64 {
    if m.is_null() || dm.is_null() {
        return 0.0;
    }
    let sm = unsafe { (*m).as_slice() };
    let sdm = unsafe { (*dm).as_slice() };
    let n = sci_mat_norm(m);
    if n == 0.0 {
        return 0.0;
    }
    let dot_val: f64 = sm.iter().zip(sdm.iter()).map(|(&a, &b)| a * b).sum();
    dot_val / n
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_mat_copy(dm: *mut SciMat) -> *mut SciMat {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_copy(dm)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_diag_from_vec(dv: *mut SciVec) -> *mut SciMat {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_mat_diag_from_vec(dv)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_diag_to_vec(dm: *mut SciMat) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_diag_to_vec(dm)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_block_diag(
    blocks: *mut SciObjVec,
    dblocks: *mut SciObjVec,
) -> *mut SciMat {
    if blocks.is_null() || dblocks.is_null() {
        return ptr::null_mut();
    }
    let ps = unsafe { (*blocks).as_slice() };
    let dps = unsafe { (*dblocks).as_slice() };
    let mut any_non_null = false;
    let mut total_r = 0usize;
    let mut total_c = 0usize;
    for (&p, &dp) in ps.iter().zip(dps.iter()) {
        if !p.is_null() {
            let m = unsafe { &*(p as *const SciMat) };
            total_r += m.rows;
            total_c += m.cols;
        }
        if !dp.is_null() {
            any_non_null = true;
        }
    }
    if !any_non_null {
        return ptr::null_mut();
    }
    let mut out = vec![0.0; total_r * total_c];
    let mut r_off = 0usize;
    let mut c_off = 0usize;
    for (&p, &dp) in ps.iter().zip(dps.iter()) {
        if p.is_null() {
            continue;
        }
        let m = unsafe { &*(p as *const SciMat) };
        if !dp.is_null() {
            let dm = unsafe { &*(dp as *const SciMat) };
            let src = dm.as_slice();
            for c in 0..dm.cols {
                let dst_start = (c_off + c) * total_r + r_off;
                let src_start = c * dm.rows;
                out[dst_start..dst_start + dm.rows]
                    .copy_from_slice(&src[src_start..src_start + dm.rows]);
            }
        }
        r_off += m.rows;
        c_off += m.cols;
    }
    SciMat::from_col_major(total_r, total_c, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_vstack(
    mats: *mut SciObjVec,
    dmats: *mut SciObjVec,
) -> *mut SciMat {
    if mats.is_null() || dmats.is_null() {
        return ptr::null_mut();
    }
    let ps = unsafe { (*mats).as_slice() };
    let dps = unsafe { (*dmats).as_slice() };
    if ps.is_empty() || !dps.iter().any(|p| !p.is_null()) {
        return ptr::null_mut();
    }
    let cols = unsafe { (*(ps[0] as *const SciMat)).cols };
    let mut total_r = 0usize;
    for &p in ps {
        if !p.is_null() {
            total_r += unsafe { (*(p as *const SciMat)).rows };
        }
    }
    let mut out = vec![0.0; total_r * cols];
    let mut r_off = 0usize;
    for (&p, &dp) in ps.iter().zip(dps.iter()) {
        let m = unsafe { &*(p as *const SciMat) };
        if !dp.is_null() {
            let dm = unsafe { &*(dp as *const SciMat) };
            let src = dm.as_slice();
            for c in 0..cols {
                let dst_start = c * total_r + r_off;
                let src_start = c * dm.rows;
                out[dst_start..dst_start + dm.rows]
                    .copy_from_slice(&src[src_start..src_start + dm.rows]);
            }
        }
        r_off += m.rows;
    }
    SciMat::from_col_major(total_r, cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_hstack(
    mats: *mut SciObjVec,
    dmats: *mut SciObjVec,
) -> *mut SciMat {
    if mats.is_null() || dmats.is_null() {
        return ptr::null_mut();
    }
    let ps = unsafe { (*mats).as_slice() };
    let dps = unsafe { (*dmats).as_slice() };
    if ps.is_empty() || !dps.iter().any(|p| !p.is_null()) {
        return ptr::null_mut();
    }
    let rows = unsafe { (*(ps[0] as *const SciMat)).rows };
    let mut total_c = 0usize;
    for &p in ps {
        if !p.is_null() {
            total_c += unsafe { (*(p as *const SciMat)).cols };
        }
    }
    let mut out = vec![0.0; rows * total_c];
    let mut c_off = 0usize;
    for (&p, &dp) in ps.iter().zip(dps.iter()) {
        let m = unsafe { &*(p as *const SciMat) };
        if !dp.is_null() {
            let dm = unsafe { &*(dp as *const SciMat) };
            let dst_start = c_off * rows;
            let len = dm.rows * dm.cols;
            out[dst_start..dst_start + len].copy_from_slice(dm.as_slice());
        }
        c_off += m.cols;
    }
    SciMat::from_col_major(rows, total_c, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_row(dm: *mut SciMat, row: i64) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_row(dm, row)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_col(dm: *mut SciMat, col: i64) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_col(dm, col)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_submat_range(
    dm: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
) -> *mut SciMat {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_submat_range(dm, r0, has_r0, r1, has_r1, r_inc, c0, has_c0, c1, has_c1, c_inc)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_row_range(
    dm: *mut SciMat,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_row_range(dm, row, c0, has_c0, c1, has_c1, c_inc)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_col_range(
    dm: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_col_range(dm, r0, has_r0, r1, has_r1, r_inc, col)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_gather(
    dm: *mut SciMat,
    rows: *mut SciVec,
    cols: *mut SciVec,
) -> *mut SciMat {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_gather(dm, rows, cols)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_gather_row(
    dm: *mut SciMat,
    row: i64,
    cols: *mut SciVec,
) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_gather_row(dm, row, cols)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_gather_col(
    dm: *mut SciMat,
    rows: *mut SciVec,
    col: i64,
) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    sci_mat_gather_col(dm, rows, col)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_submat_range_set(
    m: *mut SciMat,
    dm: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    rhs: *mut SciMat,
    drhs: *mut SciMat,
    op: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some((rlo, rhi)) =
        resolve_range_checked(mrows, r0, has_r0, r1, has_r1, r_inc, "matrix row")
    else {
        return;
    };
    let Some((clo, chi)) =
        resolve_range_checked(mcols, c0, has_c0, c1, has_c1, c_inc, "matrix column")
    else {
        return;
    };
    let nr = rhi - rlo;
    let nc = chi - clo;
    let (rrows, rcols) = unsafe { ((*rhs).rows, (*rhs).cols) };
    if rrows != nr || rcols != nc {
        return;
    }
    let rdata = unsafe { (*rhs).as_slice() };
    let drhs_owned: Option<Vec<f64>> = if !drhs.is_null() && dm == drhs {
        Some(unsafe { (*drhs).as_slice().to_vec() })
    } else {
        None
    };
    let drdata: Option<&[f64]> = match &drhs_owned {
        Some(buf) => Some(buf.as_slice()),
        None => {
            if drhs.is_null() {
                None
            } else {
                Some(unsafe { (*drhs).as_slice() })
            }
        }
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for c in 0..nc {
        let dst_off = (clo + c) * mrows + rlo;
        let src_off = c * nr;
        for r in 0..nr {
            let di = dst_off + r;
            let si = src_off + r;
            let dr = drdata.map_or(0.0, |s| s[si]);
            dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], rdata[si], dr, op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_submat_range_set_scalar(
    m: *mut SciMat,
    dm: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some((rlo, rhi)) =
        resolve_range_checked(mrows, r0, has_r0, r1, has_r1, r_inc, "matrix row")
    else {
        return;
    };
    let Some((clo, chi)) =
        resolve_range_checked(mcols, c0, has_c0, c1, has_c1, c_inc, "matrix column")
    else {
        return;
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for c in clo..chi {
        for r in rlo..rhi {
            let di = c * mrows + r;
            dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], val, dval, op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_row_range_set(
    m: *mut SciMat,
    dm: *mut SciMat,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    rhs: *mut SciVec,
    drhs: *mut SciVec,
    op: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(r) = resolve_idx_checked(row, mrows, "matrix row") else {
        return;
    };
    let Some((clo, chi)) =
        resolve_range_checked(mcols, c0, has_c0, c1, has_c1, c_inc, "matrix column")
    else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != chi - clo {
        return;
    }
    let drdata = if drhs.is_null() {
        None
    } else {
        Some(unsafe { (*drhs).as_slice() })
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for (k, c) in (clo..chi).enumerate() {
        let di = c * mrows + r;
        let dr = drdata.map_or(0.0, |s| s[k]);
        dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], rdata[k], dr, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_row_range_set_scalar(
    m: *mut SciMat,
    dm: *mut SciMat,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(r) = resolve_idx_checked(row, mrows, "matrix row") else {
        return;
    };
    let Some((clo, chi)) =
        resolve_range_checked(mcols, c0, has_c0, c1, has_c1, c_inc, "matrix column")
    else {
        return;
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for c in clo..chi {
        let di = c * mrows + r;
        dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], val, dval, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_col_range_set(
    m: *mut SciMat,
    dm: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
    rhs: *mut SciVec,
    drhs: *mut SciVec,
    op: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some((rlo, rhi)) =
        resolve_range_checked(mrows, r0, has_r0, r1, has_r1, r_inc, "matrix row")
    else {
        return;
    };
    let Some(c) = resolve_idx_checked(col, mcols, "matrix column") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != rhi - rlo {
        return;
    }
    let drdata = if drhs.is_null() {
        None
    } else {
        Some(unsafe { (*drhs).as_slice() })
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for (k, r) in (rlo..rhi).enumerate() {
        let di = c * mrows + r;
        let dr = drdata.map_or(0.0, |s| s[k]);
        dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], rdata[k], dr, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_col_range_set_scalar(
    m: *mut SciMat,
    dm: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some((rlo, rhi)) =
        resolve_range_checked(mrows, r0, has_r0, r1, has_r1, r_inc, "matrix row")
    else {
        return;
    };
    let Some(c) = resolve_idx_checked(col, mcols, "matrix column") else {
        return;
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for r in rlo..rhi {
        let di = c * mrows + r;
        dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], val, dval, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_scatter(
    m: *mut SciMat,
    dm: *mut SciMat,
    rows: *mut SciVec,
    cols: *mut SciVec,
    rhs: *mut SciMat,
    drhs: *mut SciMat,
    op: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ridxs) = resolve_index_vec(rows, mrows, "matrix row") else {
        return;
    };
    let Some(cidxs) = resolve_index_vec(cols, mcols, "matrix column") else {
        return;
    };
    let nr = ridxs.len();
    let nc = cidxs.len();
    let (rrows, rcols) = unsafe { ((*rhs).rows, (*rhs).cols) };
    if rrows != nr || rcols != nc {
        return;
    }
    let rdata = unsafe { (*rhs).as_slice() };
    let drhs_owned: Option<Vec<f64>> = if !drhs.is_null() && dm == drhs {
        Some(unsafe { (*drhs).as_slice().to_vec() })
    } else {
        None
    };
    let drdata: Option<&[f64]> = match &drhs_owned {
        Some(buf) => Some(buf.as_slice()),
        None => {
            if drhs.is_null() {
                None
            } else {
                Some(unsafe { (*drhs).as_slice() })
            }
        }
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for (cj, &c) in cidxs.iter().enumerate() {
        let dst_col = c * mrows;
        let src_col = cj * nr;
        for (ri, &r) in ridxs.iter().enumerate() {
            let di = dst_col + r;
            let si = src_col + ri;
            let dr = drdata.map_or(0.0, |s| s[si]);
            dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], rdata[si], dr, op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_scatter_scalar(
    m: *mut SciMat,
    dm: *mut SciMat,
    rows: *mut SciVec,
    cols: *mut SciVec,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ridxs) = resolve_index_vec(rows, mrows, "matrix row") else {
        return;
    };
    let Some(cidxs) = resolve_index_vec(cols, mcols, "matrix column") else {
        return;
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for &c in &cidxs {
        for &r in &ridxs {
            let di = c * mrows + r;
            dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], val, dval, op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_scatter_row(
    m: *mut SciMat,
    dm: *mut SciMat,
    row: i64,
    cols: *mut SciVec,
    rhs: *mut SciVec,
    drhs: *mut SciVec,
    op: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(r) = resolve_idx_checked(row, mrows, "matrix row") else {
        return;
    };
    let Some(cidxs) = resolve_index_vec(cols, mcols, "matrix column") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != cidxs.len() {
        return;
    }
    let drdata = if drhs.is_null() {
        None
    } else {
        Some(unsafe { (*drhs).as_slice() })
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for (k, &c) in cidxs.iter().enumerate() {
        let di = c * mrows + r;
        let dr = drdata.map_or(0.0, |s| s[k]);
        dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], rdata[k], dr, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_scatter_row_scalar(
    m: *mut SciMat,
    dm: *mut SciMat,
    row: i64,
    cols: *mut SciVec,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(r) = resolve_idx_checked(row, mrows, "matrix row") else {
        return;
    };
    let Some(cidxs) = resolve_index_vec(cols, mcols, "matrix column") else {
        return;
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for &c in &cidxs {
        let di = c * mrows + r;
        dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], val, dval, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_scatter_col(
    m: *mut SciMat,
    dm: *mut SciMat,
    rows: *mut SciVec,
    col: i64,
    rhs: *mut SciVec,
    drhs: *mut SciVec,
    op: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ridxs) = resolve_index_vec(rows, mrows, "matrix row") else {
        return;
    };
    let Some(c) = resolve_idx_checked(col, mcols, "matrix column") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != ridxs.len() {
        return;
    }
    let drdata = if drhs.is_null() {
        None
    } else {
        Some(unsafe { (*drhs).as_slice() })
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for (k, &r) in ridxs.iter().enumerate() {
        let di = c * mrows + r;
        let dr = drdata.map_or(0.0, |s| s[k]);
        dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], rdata[k], dr, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_mat_scatter_col_scalar(
    m: *mut SciMat,
    dm: *mut SciMat,
    rows: *mut SciVec,
    col: i64,
    val: f64,
    dval: f64,
    op: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ridxs) = resolve_index_vec(rows, mrows, "matrix row") else {
        return;
    };
    let Some(c) = resolve_idx_checked(col, mcols, "matrix column") else {
        return;
    };
    let m_slice = unsafe { (*m).as_slice() };
    let dm_slice = unsafe { (*dm).as_mut_slice() };
    for &r in &ridxs {
        let di = c * mrows + r;
        dm_slice[di] = apply_assign_op_deriv(m_slice[di], dm_slice[di], val, dval, op);
    }
}

// ============================================================================
// Object Vector AD Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_obj_vec_push(dv: *mut SciObjVec, dval: *mut u8) {
    if dv.is_null() {
        return;
    }
    sci_obj_vec_push(dv, dval);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_pop(dv: *mut SciObjVec) -> *mut SciTuple {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_obj_vec_pop(dv)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_extend(
    ddst: *mut SciObjVec,
    src: *mut SciObjVec,
    dsrc: *mut SciObjVec,
) {
    if ddst.is_null() || src.is_null() {
        return;
    }
    if !dsrc.is_null() {
        sci_obj_vec_extend(ddst, dsrc);
    } else {
        let n = unsafe { (*src).len };
        unsafe {
            (*ddst).with_vec(|v| v.resize(v.len() + n, ptr::null_mut()));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_clear(dv: *mut SciObjVec) {
    if dv.is_null() {
        return;
    }
    sci_obj_vec_clear(dv);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_insert(dv: *mut SciObjVec, idx: i64, dval: *mut u8) {
    if dv.is_null() {
        return;
    }
    sci_obj_vec_insert(dv, idx, dval);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_remove(dv: *mut SciObjVec, idx: i64) -> *mut u8 {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_obj_vec_remove(dv, idx)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_reverse(dv: *mut SciObjVec) {
    if dv.is_null() {
        return;
    }
    sci_obj_vec_reverse(dv);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_slice(
    dv: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_obj_vec_slice(dv, start, has_start, end, has_end, inclusive)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_gather(
    dv: *mut SciObjVec,
    idxs: *mut SciVec,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_obj_vec_gather(dv, idxs)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_mask_get(
    dv: *mut SciObjVec,
    mask: *mut SciVec,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    sci_obj_vec_mask_get(dv, mask)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_concat(
    vecs: *mut SciObjVec,
    dvecs: *mut SciObjVec,
) -> *mut SciObjVec {
    if vecs.is_null() || dvecs.is_null() {
        return ptr::null_mut();
    }
    let ps = unsafe { (*vecs).as_slice() };
    let dps = unsafe { (*dvecs).as_slice() };
    if !dps.iter().any(|p| !p.is_null()) {
        return ptr::null_mut();
    }
    let mut out: Vec<*mut u8> = Vec::new();
    for (&p, &dp) in ps.iter().zip(dps.iter()) {
        if !dp.is_null() {
            let elems = unsafe { (*(dp as *const SciObjVec)).as_slice() };
            for &e in elems {
                sci_retain(e);
                out.push(e);
            }
        } else if !p.is_null() {
            let n = unsafe { (*(p as *const SciObjVec)).len };
            out.resize(out.len() + n, ptr::null_mut());
        }
    }
    SciObjVec::from_elems(out, true)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_slice_set(
    dv: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    rhs: *mut SciObjVec,
    drhs: *mut SciObjVec,
) {
    if dv.is_null() || rhs.is_null() {
        return;
    }
    if !drhs.is_null() {
        sci_obj_vec_slice_set(dv, start, has_start, end, has_end, inclusive, drhs);
    } else {
        let len = unsafe { (*dv).len };
        let Some((lo, hi)) =
            resolve_range_checked(len, start, has_start, end, has_end, inclusive, "vector")
        else {
            return;
        };
        let dst = unsafe { (*dv).as_mut_slice() };
        for i in lo..hi {
            sci_release(dst[i]);
            dst[i] = ptr::null_mut();
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_scatter(
    dv: *mut SciObjVec,
    idxs: *mut SciVec,
    rhs: *mut SciObjVec,
    drhs: *mut SciObjVec,
) {
    if dv.is_null() || rhs.is_null() {
        return;
    }
    if !drhs.is_null() {
        sci_obj_vec_scatter(dv, idxs, drhs);
    } else {
        let len = unsafe { (*dv).len };
        let Some(indices) = resolve_index_vec(idxs, len, "vector") else {
            return;
        };
        let dst = unsafe { (*dv).as_mut_slice() };
        for idx in indices {
            sci_release(dst[idx]);
            dst[idx] = ptr::null_mut();
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_ad_obj_vec_mask_set(
    dv: *mut SciObjVec,
    mask: *mut SciVec,
    rhs: *mut SciObjVec,
    drhs: *mut SciObjVec,
) {
    if dv.is_null() || rhs.is_null() {
        return;
    }
    if !drhs.is_null() {
        sci_obj_vec_mask_set(dv, mask, drhs);
    } else {
        let len = unsafe { (*dv).len };
        let Some(indices) = resolve_mask_vec(mask, len, "vector") else {
            return;
        };
        let dst = unsafe { (*dv).as_mut_slice() };
        for idx in indices {
            sci_release(dst[idx]);
            dst[idx] = ptr::null_mut();
        }
    }
}

pub(crate) fn ad_jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_ad_zero_like", sci_ad_zero_like as *const u8),
        ("sci_ad_ensure_shadow", sci_ad_ensure_shadow as *const u8),
        ("sci_ad_copy_or_zero", sci_ad_copy_or_zero as *const u8),
        ("sci_ad_deepcopy_or_zero", sci_ad_deepcopy_or_zero as *const u8),
        ("sci_ad_hypot", sci_ad_hypot as *const u8),
        ("sci_ad_atan2", sci_ad_atan2 as *const u8),
        ("sci_ad_cbrt", sci_ad_cbrt as *const u8),
        ("sci_ad_clamp_f64", sci_ad_clamp_f64 as *const u8),
        ("sci_ad_vec_get", sci_ad_vec_get as *const u8),
        ("sci_ad_vec_set", sci_ad_vec_set as *const u8),
        ("sci_ad_mat_get", sci_ad_mat_get as *const u8),
        ("sci_ad_mat_set", sci_ad_mat_set as *const u8),
        ("sci_ad_tuple_get_f64", sci_ad_tuple_get_f64 as *const u8),
        ("sci_ad_tuple_set_f64", sci_ad_tuple_set_f64 as *const u8),
        ("sci_ad_tuple_get_ptr", sci_ad_tuple_get_ptr as *const u8),
        ("sci_ad_tuple_set_ptr", sci_ad_tuple_set_ptr as *const u8),
        ("sci_ad_obj_vec_get", sci_ad_obj_vec_get as *const u8),
        ("sci_ad_obj_vec_set", sci_ad_obj_vec_set as *const u8),
        ("sci_ad_vec_linspace", sci_ad_vec_linspace as *const u8),
        ("sci_ad_vec_add", sci_ad_vec_add as *const u8),
        ("sci_ad_vec_sub", sci_ad_vec_sub as *const u8),
        ("sci_ad_vec_mul", sci_ad_vec_mul as *const u8),
        ("sci_ad_vec_div", sci_ad_vec_div as *const u8),
        ("sci_ad_vec_scale", sci_ad_vec_scale as *const u8),
        ("sci_ad_vec_add_scalar", sci_ad_vec_add_scalar as *const u8),
        ("sci_ad_vec_pow_scalar", sci_ad_vec_pow_scalar as *const u8),
        ("sci_ad_vec_map_unary", sci_ad_vec_map_unary as *const u8),
        ("sci_ad_vec_cross", sci_ad_vec_cross as *const u8),
        ("sci_ad_vec_outer", sci_ad_vec_outer as *const u8),
        ("sci_ad_vec_sum", sci_ad_vec_sum as *const u8),
        ("sci_ad_vec_min", sci_ad_vec_min as *const u8),
        ("sci_ad_vec_max", sci_ad_vec_max as *const u8),
        ("sci_ad_vec_copy", sci_ad_vec_copy as *const u8),
        ("sci_ad_vec_slice", sci_ad_vec_slice as *const u8),
        ("sci_ad_vec_gather", sci_ad_vec_gather as *const u8),
        ("sci_ad_vec_mask_get", sci_ad_vec_mask_get as *const u8),
        ("sci_ad_vec_concat", sci_ad_vec_concat as *const u8),
        ("sci_ad_vec_push", sci_ad_vec_push as *const u8),
        ("sci_ad_vec_pop", sci_ad_vec_pop as *const u8),
        ("sci_ad_vec_extend", sci_ad_vec_extend as *const u8),
        ("sci_ad_vec_clear", sci_ad_vec_clear as *const u8),
        ("sci_ad_vec_insert", sci_ad_vec_insert as *const u8),
        ("sci_ad_vec_remove", sci_ad_vec_remove as *const u8),
        ("sci_ad_vec_reverse", sci_ad_vec_reverse as *const u8),
        ("sci_ad_vec_slice_set", sci_ad_vec_slice_set as *const u8),
        ("sci_ad_vec_slice_set_scalar", sci_ad_vec_slice_set_scalar as *const u8),
        ("sci_ad_vec_scatter", sci_ad_vec_scatter as *const u8),
        ("sci_ad_vec_scatter_scalar", sci_ad_vec_scatter_scalar as *const u8),
        ("sci_ad_vec_mask_set", sci_ad_vec_mask_set as *const u8),
        ("sci_ad_vec_mask_set_scalar", sci_ad_vec_mask_set_scalar as *const u8),
        ("sci_ad_mat_add", sci_ad_mat_add as *const u8),
        ("sci_ad_mat_sub", sci_ad_mat_sub as *const u8),
        ("sci_ad_mat_mul_elem", sci_ad_mat_mul_elem as *const u8),
        ("sci_ad_mat_div_elem", sci_ad_mat_div_elem as *const u8),
        ("sci_ad_mat_scale", sci_ad_mat_scale as *const u8),
        ("sci_ad_mat_add_scalar", sci_ad_mat_add_scalar as *const u8),
        ("sci_ad_mat_pow_scalar", sci_ad_mat_pow_scalar as *const u8),
        ("sci_ad_mat_map_unary", sci_ad_mat_map_unary as *const u8),
        ("sci_ad_mat_sum", sci_ad_mat_sum as *const u8),
        ("sci_ad_mat_min", sci_ad_mat_min as *const u8),
        ("sci_ad_mat_max", sci_ad_mat_max as *const u8),
        ("sci_ad_mat_norm", sci_ad_mat_norm as *const u8),
        ("sci_ad_mat_copy", sci_ad_mat_copy as *const u8),
        ("sci_ad_mat_diag_from_vec", sci_ad_mat_diag_from_vec as *const u8),
        ("sci_ad_mat_diag_to_vec", sci_ad_mat_diag_to_vec as *const u8),
        ("sci_ad_mat_block_diag", sci_ad_mat_block_diag as *const u8),
        ("sci_ad_mat_vstack", sci_ad_mat_vstack as *const u8),
        ("sci_ad_mat_hstack", sci_ad_mat_hstack as *const u8),
        ("sci_ad_mat_row", sci_ad_mat_row as *const u8),
        ("sci_ad_mat_col", sci_ad_mat_col as *const u8),
        ("sci_ad_mat_submat_range", sci_ad_mat_submat_range as *const u8),
        ("sci_ad_mat_row_range", sci_ad_mat_row_range as *const u8),
        ("sci_ad_mat_col_range", sci_ad_mat_col_range as *const u8),
        ("sci_ad_mat_gather", sci_ad_mat_gather as *const u8),
        ("sci_ad_mat_gather_row", sci_ad_mat_gather_row as *const u8),
        ("sci_ad_mat_gather_col", sci_ad_mat_gather_col as *const u8),
        ("sci_ad_mat_submat_range_set", sci_ad_mat_submat_range_set as *const u8),
        ("sci_ad_mat_submat_range_set_scalar", sci_ad_mat_submat_range_set_scalar as *const u8),
        ("sci_ad_mat_row_range_set", sci_ad_mat_row_range_set as *const u8),
        ("sci_ad_mat_row_range_set_scalar", sci_ad_mat_row_range_set_scalar as *const u8),
        ("sci_ad_mat_col_range_set", sci_ad_mat_col_range_set as *const u8),
        ("sci_ad_mat_col_range_set_scalar", sci_ad_mat_col_range_set_scalar as *const u8),
        ("sci_ad_mat_scatter", sci_ad_mat_scatter as *const u8),
        ("sci_ad_mat_scatter_scalar", sci_ad_mat_scatter_scalar as *const u8),
        ("sci_ad_mat_scatter_row", sci_ad_mat_scatter_row as *const u8),
        ("sci_ad_mat_scatter_row_scalar", sci_ad_mat_scatter_row_scalar as *const u8),
        ("sci_ad_mat_scatter_col", sci_ad_mat_scatter_col as *const u8),
        ("sci_ad_mat_scatter_col_scalar", sci_ad_mat_scatter_col_scalar as *const u8),
        ("sci_ad_obj_vec_push", sci_ad_obj_vec_push as *const u8),
        ("sci_ad_obj_vec_pop", sci_ad_obj_vec_pop as *const u8),
        ("sci_ad_obj_vec_extend", sci_ad_obj_vec_extend as *const u8),
        ("sci_ad_obj_vec_clear", sci_ad_obj_vec_clear as *const u8),
        ("sci_ad_obj_vec_insert", sci_ad_obj_vec_insert as *const u8),
        ("sci_ad_obj_vec_remove", sci_ad_obj_vec_remove as *const u8),
        ("sci_ad_obj_vec_reverse", sci_ad_obj_vec_reverse as *const u8),
        ("sci_ad_obj_vec_slice", sci_ad_obj_vec_slice as *const u8),
        ("sci_ad_obj_vec_gather", sci_ad_obj_vec_gather as *const u8),
        ("sci_ad_obj_vec_mask_get", sci_ad_obj_vec_mask_get as *const u8),
        ("sci_ad_obj_vec_concat", sci_ad_obj_vec_concat as *const u8),
        ("sci_ad_obj_vec_slice_set", sci_ad_obj_vec_slice_set as *const u8),
        ("sci_ad_obj_vec_scatter", sci_ad_obj_vec_scatter as *const u8),
        ("sci_ad_obj_vec_mask_set", sci_ad_obj_vec_mask_set as *const u8),
    ]
}
