//! Vectorized (multi-tangent / batch) forward-mode automatic differentiation runtime primitives.
//!
//! Representation for `k` simultaneous tangent directions:
//! - A primal `f64` scalar has tangent `*mut SciVec` of length `k` (or `null` = identically zero).
//! - A primal heap container (`SciVec`, `SciMat`, `SciTuple`, `SciObjVec`) has tangent
//!   `*mut SciObjVec` (`is_rc = true`) of length `k`, where lane `j in 0..k` is a standard
//!   single-tangent shadow container (or `null` if all `k` lanes are zero).
//!
//! This layout reuses every battle-tested single-tangent `sci_ad_*` primitive per lane while
//! executing the primal computation (and any `ad.stop_grad` Newton-Raphson / LU factorization)
//! only **once** across all `k` design variables.

use std::ptr;

use super::*;

#[inline]
unsafe fn lane_ptr<T>(lanes: *mut SciObjVec, j: usize) -> *mut T {
    if lanes.is_null() {
        ptr::null_mut()
    } else {
        let sl = unsafe { (*lanes).as_slice() };
        sl.get(j).copied().unwrap_or(ptr::null_mut()) as *mut T
    }
}

#[inline]
unsafe fn lane_f64(lanes: *mut SciVec, j: usize) -> f64 {
    if lanes.is_null() {
        0.0
    } else {
        let sl = unsafe { (*lanes).as_slice() };
        sl.get(j).copied().unwrap_or(0.0)
    }
}

#[inline]
fn map_lanes_ptr<T, F: FnMut(usize) -> *mut T>(k: i64, mut f: F) -> *mut SciObjVec {
    let ku = k.max(0) as usize;
    if ku == 0 {
        return ptr::null_mut();
    }
    let mut out = Vec::with_capacity(ku);
    let mut any_non_null = false;
    for j in 0..ku {
        let p = f(j) as *mut u8;
        if !p.is_null() {
            any_non_null = true;
        }
        out.push(p);
    }
    if !any_non_null {
        return ptr::null_mut();
    }
    SciObjVec::from_elems(out, true)
}

#[inline]
fn map_lanes_f64<F: FnMut(usize) -> f64>(k: i64, mut f: F) -> *mut SciVec {
    let ku = k.max(0) as usize;
    if ku == 0 {
        return ptr::null_mut();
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
        return ptr::null_mut();
    }
    SciVec::from_vec(out)
}

#[inline]
fn for_each_lane<F: FnMut(usize)>(k: i64, mut f: F) {
    let ku = k.max(0) as usize;
    for j in 0..ku {
        f(j);
    }
}

// ============================================================================
// Seeding, Output Normalization & Scalar Vectorized Arithmetic
// ============================================================================

/// Creates the `k` standard basis tangent vectors `[e_0, ..., e_{k-1}]` for `x` (`k = len(x)`).
#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_basis_vec(x: *mut SciVec) -> *mut SciObjVec {
    if x.is_null() {
        return SciObjVec::from_elems(Vec::new(), true);
    }
    let k = unsafe { (*x).as_slice().len() };
    let mut elems = Vec::with_capacity(k);
    for j in 0..k {
        let mut ej = vec![0.0; k];
        ej[j] = 1.0;
        elems.push(SciVec::from_vec(ej) as *mut u8);
    }
    SciObjVec::from_elems(elems, true)
}

/// Converts a vectorized scalar tangent `*mut SciVec` (possibly null for constant 0) into
/// a non-null owned `SciVec` of length `k`.
#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_scalar_to_vec(df: *mut SciVec, k: i64) -> *mut SciVec {
    let ku = k.max(0) as usize;
    if df.is_null() {
        return SciVec::from_vec(vec![0.0; ku]);
    }
    let sl = unsafe { (*df).as_slice() };
    if sl.len() == ku {
        SciVec::from_vec(sl.to_vec())
    } else {
        let mut out = vec![0.0; ku];
        for i in 0..ku.min(sl.len()) {
            out[i] = sl[i];
        }
        SciVec::from_vec(out)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_neg(dx: *mut SciVec, k: i64) -> *mut SciVec {
    if dx.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| -unsafe { lane_f64(dx, j) })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_scale_f64(dx: *mut SciVec, s: f64, k: i64) -> *mut SciVec {
    if dx.is_null() || s == 0.0 {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| unsafe { lane_f64(dx, j) } * s)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_div_f64(dx: *mut SciVec, denom: f64, k: i64) -> *mut SciVec {
    if dx.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| unsafe { lane_f64(dx, j) } / denom)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_abs_deriv(x: f64, dx: *mut SciVec, k: i64) -> *mut SciVec {
    if dx.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_abs_deriv(x, unsafe { lane_f64(dx, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_add(da: *mut SciVec, db: *mut SciVec, k: i64) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    if da.is_null() {
        return sci_vec_copy(db);
    }
    if db.is_null() {
        return sci_vec_copy(da);
    }
    map_lanes_f64(k, |j| unsafe { lane_f64(da, j) + lane_f64(db, j) })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_sub(da: *mut SciVec, db: *mut SciVec, k: i64) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    if db.is_null() {
        return sci_vec_copy(da);
    }
    map_lanes_f64(k, |j| unsafe { lane_f64(da, j) - lane_f64(db, j) })
}

/// Computes `c1 * d1 + c2 * d2` across all `k` lanes (used for `FMul`: `rhs * dl + lhs * dr`).
#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_lincomb2(
    c1: f64,
    d1: *mut SciVec,
    c2: f64,
    d2: *mut SciVec,
    k: i64,
) -> *mut SciVec {
    if (d1.is_null() || c1 == 0.0) && (d2.is_null() || c2 == 0.0) {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| unsafe {
        c1 * lane_f64(d1, j) + c2 * lane_f64(d2, j)
    })
}

/// Computes `(da * b - a * db) / (b * b)` across all `k` lanes.
#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_div(
    a: f64,
    da: *mut SciVec,
    b: f64,
    db: *mut SciVec,
    k: i64,
) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    let inv_b2 = 1.0 / (b * b);
    map_lanes_f64(k, |j| unsafe {
        (lane_f64(da, j) * b - a * lane_f64(db, j)) * inv_b2
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_pow_deriv(
    a: f64,
    da: *mut SciVec,
    b: f64,
    db: *mut SciVec,
    k: i64,
) -> *mut SciVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| unsafe {
        sci_ad_pow_deriv(a, lane_f64(da, j), b, lane_f64(db, j))
    })
}

// ============================================================================
// Generic Shadow Container Management
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_zero_like(primal: *mut u8, k: i64) -> *mut SciObjVec {
    if primal.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |_| sci_ad_zero_like(primal))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_ensure_shadow(
    primal: *mut u8,
    shadow: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    let ku = k.max(0) as usize;
    if ku == 0 || primal.is_null() {
        return ptr::null_mut();
    }
    if !shadow.is_null() {
        let s = unsafe { &mut *shadow };
        if s.len == ku {
            let sl = unsafe { std::slice::from_raw_parts_mut(s.ptr, s.len) };
            for slot in sl.iter_mut() {
                if slot.is_null() {
                    *slot = sci_ad_zero_like(primal);
                }
            }
            sci_retain(shadow as *mut u8);
            return shadow;
        }
    }
    sci_vad_zero_like(primal, k)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_copy(shadow: *mut SciObjVec, k: i64) -> *mut SciObjVec {
    if shadow.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        let p: *mut u8 = unsafe { lane_ptr(shadow, j) };
        if p.is_null() {
            ptr::null_mut()
        } else {
            sci_copy(p)
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_copy_or_zero(
    primal: *mut u8,
    shadow: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    map_lanes_ptr(k, |j| sci_ad_copy_or_zero(primal, unsafe { lane_ptr(shadow, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_deepcopy_or_zero(
    primal: *mut u8,
    shadow: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    map_lanes_ptr(k, |j| {
        sci_ad_deepcopy_or_zero(primal, unsafe { lane_ptr(shadow, j) })
    })
}

// ============================================================================
// Scalar Math AD Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_hypot(
    x: f64,
    dx: *mut SciVec,
    y: f64,
    dy: *mut SciVec,
    k: i64,
) -> *mut SciVec {
    if dx.is_null() && dy.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| unsafe {
        sci_ad_hypot(x, lane_f64(dx, j), y, lane_f64(dy, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_atan2(
    y: f64,
    dy: *mut SciVec,
    x: f64,
    dx: *mut SciVec,
    k: i64,
) -> *mut SciVec {
    if dx.is_null() && dy.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| unsafe {
        sci_ad_atan2(y, lane_f64(dy, j), x, lane_f64(dx, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_cbrt(x: f64, dx: *mut SciVec, k: i64) -> *mut SciVec {
    if dx.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_cbrt(x, unsafe { lane_f64(dx, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_clamp_f64(
    x: f64,
    dx: *mut SciVec,
    lo: f64,
    dlo: *mut SciVec,
    hi: f64,
    dhi: *mut SciVec,
    k: i64,
) -> *mut SciVec {
    if dx.is_null() && dlo.is_null() && dhi.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| unsafe {
        sci_ad_clamp_f64(x, lane_f64(dx, j), lo, lane_f64(dlo, j), hi, lane_f64(dhi, j))
    })
}

// ============================================================================
// Null-Safe Element Access & Mutation
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_get(dv: *mut SciObjVec, idx: i64, k: i64) -> *mut SciVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_vec_get(unsafe { lane_ptr(dv, j) }, idx))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_set(
    dv: *mut SciObjVec,
    idx: i64,
    dval: *mut SciVec,
    k: i64,
) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_set(lane_ptr(dv, j), idx, lane_f64(dval, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_get(
    dm: *mut SciObjVec,
    row: i64,
    col: i64,
    k: i64,
) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_mat_get(unsafe { lane_ptr(dm, j) }, row, col))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_set(
    dm: *mut SciObjVec,
    row: i64,
    col: i64,
    dval: *mut SciVec,
    k: i64,
) {
    if dm.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_set(lane_ptr(dm, j), row, col, lane_f64(dval, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_tuple_get_f64(dt: *mut SciObjVec, idx: i64, k: i64) -> *mut SciVec {
    if dt.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_tuple_get_f64(unsafe { lane_ptr(dt, j) }, idx))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_tuple_set_f64(
    dt: *mut SciObjVec,
    idx: i64,
    dval: *mut SciVec,
    k: i64,
) {
    if dt.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_tuple_set_f64(lane_ptr(dt, j), idx, lane_f64(dval, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_tuple_get_ptr(dt: *mut SciObjVec, idx: i64, k: i64) -> *mut SciObjVec {
    if dt.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_tuple_get_ptr(unsafe { lane_ptr(dt, j) }, idx))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_tuple_set_ptr(
    dt: *mut SciObjVec,
    idx: i64,
    dval: *mut SciObjVec,
    k: i64,
) {
    if dt.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_tuple_set_ptr(lane_ptr(dt, j), idx, lane_ptr(dval, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_get(
    dv: *mut SciObjVec,
    idx: i64,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_obj_vec_get(unsafe { lane_ptr(dv, j) }, idx))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_set(
    dv: *mut SciObjVec,
    idx: i64,
    dval: *mut SciObjVec,
    k: i64,
) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_obj_vec_set(lane_ptr(dv, j), idx, lane_ptr(dval, j));
    });
}

// ============================================================================
// Vector AD Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_linspace(
    dstart: *mut SciVec,
    dstop: *mut SciVec,
    n: i64,
    k: i64,
) -> *mut SciObjVec {
    if dstart.is_null() && dstop.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_linspace(lane_f64(dstart, j), lane_f64(dstop, j), n)
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_add(
    da: *mut SciObjVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_add(lane_ptr(da, j), lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_sub(
    da: *mut SciObjVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_sub(lane_ptr(da, j), lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_mul(
    a: *mut SciVec,
    da: *mut SciObjVec,
    b: *mut SciVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_mul(a, lane_ptr(da, j), b, lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_div(
    a: *mut SciVec,
    da: *mut SciObjVec,
    b: *mut SciVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_div(a, lane_ptr(da, j), b, lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_scale(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    s: f64,
    ds: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() && ds.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_scale(v, lane_ptr(dv, j), s, lane_f64(ds, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_add_scalar(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    ds: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() && ds.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_add_scalar(v, lane_ptr(dv, j), lane_f64(ds, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_pow_scalar(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    p: f64,
    dp: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() && dp.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_pow_scalar(v, lane_ptr(dv, j), p, lane_f64(dp, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_map_unary(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    op: i64,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_vec_map_unary(v, unsafe { lane_ptr(dv, j) }, op))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_cross(
    a: *mut SciVec,
    da: *mut SciObjVec,
    b: *mut SciVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_cross(a, lane_ptr(da, j), b, lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_outer(
    a: *mut SciVec,
    da: *mut SciObjVec,
    b: *mut SciVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_vec_outer(a, lane_ptr(da, j), b, lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_sum(da: *mut SciObjVec, k: i64) -> *mut SciVec {
    if da.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_vec_sum(unsafe { lane_ptr(da, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_min(a: *mut SciVec, da: *mut SciObjVec, k: i64) -> *mut SciVec {
    if a.is_null() || da.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_vec_min(a, unsafe { lane_ptr(da, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_max(a: *mut SciVec, da: *mut SciObjVec, k: i64) -> *mut SciVec {
    if a.is_null() || da.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_vec_max(a, unsafe { lane_ptr(da, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_copy(dv: *mut SciObjVec, k: i64) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_vec_copy(unsafe { lane_ptr(dv, j) }))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_slice(
    dv: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_vec_slice(unsafe { lane_ptr(dv, j) }, start, has_start, end, has_end, inclusive)
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_gather(
    dv: *mut SciObjVec,
    idxs: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_vec_gather(unsafe { lane_ptr(dv, j) }, idxs))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_mask_get(
    dv: *mut SciObjVec,
    mask: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_vec_mask_get(unsafe { lane_ptr(dv, j) }, mask))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_concat(
    vecs: *mut SciObjVec,
    dvecs: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if vecs.is_null() || dvecs.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_vec_concat(vecs, unsafe { lane_ptr(dvecs, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_vec_push(dv: *mut SciObjVec, dval: *mut SciVec, k: i64) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_push(lane_ptr(dv, j), lane_f64(dval, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_pop(
    dv: *mut SciObjVec,
    elem_kind: i64,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_vec_pop(unsafe { lane_ptr(dv, j) }, elem_kind))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_extend(
    ddst: *mut SciObjVec,
    src: *mut SciVec,
    dsrc: *mut SciObjVec,
    k: i64,
) {
    if ddst.is_null() || src.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_extend(lane_ptr(ddst, j), src, lane_ptr(dsrc, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_clear(dv: *mut SciObjVec, k: i64) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| sci_ad_vec_clear(unsafe { lane_ptr(dv, j) }));
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_insert(
    dv: *mut SciObjVec,
    idx: i64,
    dval: *mut SciVec,
    k: i64,
) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_insert(lane_ptr(dv, j), idx, lane_f64(dval, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_remove(dv: *mut SciObjVec, idx: i64, k: i64) -> *mut SciVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_vec_remove(unsafe { lane_ptr(dv, j) }, idx))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_reverse(dv: *mut SciObjVec, k: i64) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| sci_ad_vec_reverse(unsafe { lane_ptr(dv, j) }));
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_vec_slice_set(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    rhs: *mut SciVec,
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dv.is_null() || v.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_slice_set(
            v,
            lane_ptr(dv, j),
            start,
            has_start,
            end,
            has_end,
            inclusive,
            rhs,
            lane_ptr(drhs, j),
            op,
        );
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_vec_slice_set_scalar(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    val: f64,
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dv.is_null() || v.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_slice_set_scalar(
            v,
            lane_ptr(dv, j),
            start,
            has_start,
            end,
            has_end,
            inclusive,
            val,
            lane_f64(dval, j),
            op,
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_scatter(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    idxs: *mut SciVec,
    rhs: *mut SciVec,
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dv.is_null() || v.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_scatter(v, lane_ptr(dv, j), idxs, rhs, lane_ptr(drhs, j), op);
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_scatter_scalar(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    idxs: *mut SciVec,
    val: f64,
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dv.is_null() || v.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_scatter_scalar(v, lane_ptr(dv, j), idxs, val, lane_f64(dval, j), op);
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_mask_set(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    mask: *mut SciVec,
    rhs: *mut SciVec,
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dv.is_null() || v.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_mask_set(v, lane_ptr(dv, j), mask, rhs, lane_ptr(drhs, j), op);
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_vec_mask_set_scalar(
    v: *mut SciVec,
    dv: *mut SciObjVec,
    mask: *mut SciVec,
    val: f64,
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dv.is_null() || v.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_vec_mask_set_scalar(v, lane_ptr(dv, j), mask, val, lane_f64(dval, j), op);
    });
}

// ============================================================================
// Matrix AD Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_add(
    da: *mut SciObjVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_add(lane_ptr(da, j), lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_sub(
    da: *mut SciObjVec,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_sub(lane_ptr(da, j), lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_mul_elem(
    a: *mut SciMat,
    da: *mut SciObjVec,
    b: *mut SciMat,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_mul_elem(a, lane_ptr(da, j), b, lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_div_elem(
    a: *mut SciMat,
    da: *mut SciObjVec,
    b: *mut SciMat,
    db: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if da.is_null() && db.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_div_elem(a, lane_ptr(da, j), b, lane_ptr(db, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_scale(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    s: f64,
    ds: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() && ds.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_scale(m, lane_ptr(dm, j), s, lane_f64(ds, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_add_scalar(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    ds: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() && ds.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_add_scalar(m, lane_ptr(dm, j), lane_f64(ds, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_pow_scalar(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    p: f64,
    dp: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() && dp.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| unsafe {
        sci_ad_mat_pow_scalar(m, lane_ptr(dm, j), p, lane_f64(dp, j))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_map_unary(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    op: i64,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_mat_map_unary(m, unsafe { lane_ptr(dm, j) }, op))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_sum(dm: *mut SciObjVec, k: i64) -> *mut SciVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_mat_sum(unsafe { lane_ptr(dm, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_min(m: *mut SciMat, dm: *mut SciObjVec, k: i64) -> *mut SciVec {
    if m.is_null() || dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_mat_min(m, unsafe { lane_ptr(dm, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_max(m: *mut SciMat, dm: *mut SciObjVec, k: i64) -> *mut SciVec {
    if m.is_null() || dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_mat_max(m, unsafe { lane_ptr(dm, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_norm(m: *mut SciMat, dm: *mut SciObjVec, k: i64) -> *mut SciVec {
    if m.is_null() || dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_f64(k, |j| sci_ad_mat_norm(m, unsafe { lane_ptr(dm, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_copy(dm: *mut SciObjVec, k: i64) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_mat_copy(unsafe { lane_ptr(dm, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_diag_from_vec(dv: *mut SciObjVec, k: i64) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_mat_diag_from_vec(unsafe { lane_ptr(dv, j) }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_mat_diag_to_vec(dm: *mut SciObjVec, k: i64) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_mat_diag_to_vec(unsafe { lane_ptr(dm, j) }))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_block_diag(
    blocks: *mut SciObjVec,
    dblocks: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if blocks.is_null() || dblocks.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_mat_block_diag(blocks, unsafe { lane_ptr(dblocks, j) })
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_vstack(
    mats: *mut SciObjVec,
    dmats: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if mats.is_null() || dmats.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_mat_vstack(mats, unsafe { lane_ptr(dmats, j) }))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_hstack(
    mats: *mut SciObjVec,
    dmats: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if mats.is_null() || dmats.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_mat_hstack(mats, unsafe { lane_ptr(dmats, j) }))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_row(
    dm: *mut SciObjVec,
    row: i64,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_mat_row(unsafe { lane_ptr(dm, j) }, row))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_col(
    dm: *mut SciObjVec,
    col: i64,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_mat_col(unsafe { lane_ptr(dm, j) }, col))
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_submat_range(
    dm: *mut SciObjVec,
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
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_mat_submat_range(
            unsafe { lane_ptr(dm, j) },
            r0,
            has_r0,
            r1,
            has_r1,
            r_inc,
            c0,
            has_c0,
            c1,
            has_c1,
            c_inc,
        )
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_row_range(
    dm: *mut SciObjVec,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_mat_row_range(
            unsafe { lane_ptr(dm, j) },
            row,
            c0,
            has_c0,
            c1,
            has_c1,
            c_inc,
        )
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_col_range(
    dm: *mut SciObjVec,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_mat_col_range(
            unsafe { lane_ptr(dm, j) },
            r0,
            has_r0,
            r1,
            has_r1,
            r_inc,
            col,
        )
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_gather(
    dm: *mut SciObjVec,
    rows: *mut SciVec,
    cols: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_mat_gather(unsafe { lane_ptr(dm, j) }, rows, cols)
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_gather_row(
    dm: *mut SciObjVec,
    row: i64,
    cols: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_mat_gather_row(unsafe { lane_ptr(dm, j) }, row, cols)
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_mat_gather_col(
    dm: *mut SciObjVec,
    rows: *mut SciVec,
    col: i64,
    k: i64,
) -> *mut SciObjVec {
    if dm.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_mat_gather_col(unsafe { lane_ptr(dm, j) }, rows, col)
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_submat_range_set(
    m: *mut SciMat,
    dm: *mut SciObjVec,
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
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_submat_range_set(
            m,
            lane_ptr(dm, j),
            r0,
            has_r0,
            r1,
            has_r1,
            r_inc,
            c0,
            has_c0,
            c1,
            has_c1,
            c_inc,
            rhs,
            lane_ptr(drhs, j),
            op,
        );
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_submat_range_set_scalar(
    m: *mut SciMat,
    dm: *mut SciObjVec,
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
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_submat_range_set_scalar(
            m,
            lane_ptr(dm, j),
            r0,
            has_r0,
            r1,
            has_r1,
            r_inc,
            c0,
            has_c0,
            c1,
            has_c1,
            c_inc,
            val,
            lane_f64(dval, j),
            op,
        );
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_row_range_set(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    rhs: *mut SciVec,
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_row_range_set(
            m,
            lane_ptr(dm, j),
            row,
            c0,
            has_c0,
            c1,
            has_c1,
            c_inc,
            rhs,
            lane_ptr(drhs, j),
            op,
        );
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_row_range_set_scalar(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    val: f64,
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_row_range_set_scalar(
            m,
            lane_ptr(dm, j),
            row,
            c0,
            has_c0,
            c1,
            has_c1,
            c_inc,
            val,
            lane_f64(dval, j),
            op,
        );
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_col_range_set(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
    rhs: *mut SciVec,
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_col_range_set(
            m,
            lane_ptr(dm, j),
            r0,
            has_r0,
            r1,
            has_r1,
            r_inc,
            col,
            rhs,
            lane_ptr(drhs, j),
            op,
        );
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_col_range_set_scalar(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
    val: f64,
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_col_range_set_scalar(
            m,
            lane_ptr(dm, j),
            r0,
            has_r0,
            r1,
            has_r1,
            r_inc,
            col,
            val,
            lane_f64(dval, j),
            op,
        );
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_scatter(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    rows: *mut SciVec,
    cols: *mut SciVec,
    rhs: *mut SciMat,
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_scatter(m, lane_ptr(dm, j), rows, cols, rhs, lane_ptr(drhs, j), op);
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_scatter_scalar(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    rows: *mut SciVec,
    cols: *mut SciVec,
    val: f64,
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_scatter_scalar(m, lane_ptr(dm, j), rows, cols, val, lane_f64(dval, j), op);
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_scatter_row(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    row: i64,
    cols: *mut SciVec,
    rhs: *mut SciVec,
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_scatter_row(m, lane_ptr(dm, j), row, cols, rhs, lane_ptr(drhs, j), op);
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_scatter_row_scalar(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    row: i64,
    cols: *mut SciVec,
    val: f64,
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_scatter_row_scalar(m, lane_ptr(dm, j), row, cols, val, lane_f64(dval, j), op);
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_scatter_col(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    rows: *mut SciVec,
    col: i64,
    rhs: *mut SciVec,
    drhs: *mut SciObjVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_scatter_col(m, lane_ptr(dm, j), rows, col, rhs, lane_ptr(drhs, j), op);
    });
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_mat_scatter_col_scalar(
    m: *mut SciMat,
    dm: *mut SciObjVec,
    rows: *mut SciVec,
    col: i64,
    val: f64,
    dval: *mut SciVec,
    op: i64,
    k: i64,
) {
    if dm.is_null() || m.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_mat_scatter_col_scalar(m, lane_ptr(dm, j), rows, col, val, lane_f64(dval, j), op);
    });
}

// ============================================================================
// Object Vector AD Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sci_vad_obj_vec_push(dv: *mut SciObjVec, dval: *mut SciObjVec, k: i64) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_obj_vec_push(lane_ptr(dv, j), lane_ptr(dval, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_pop(dv: *mut SciObjVec, k: i64) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_obj_vec_pop(unsafe { lane_ptr(dv, j) }))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_extend(
    ddst: *mut SciObjVec,
    src: *mut SciObjVec,
    dsrc: *mut SciObjVec,
    k: i64,
) {
    if ddst.is_null() || src.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_obj_vec_extend(lane_ptr(ddst, j), src, lane_ptr(dsrc, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_clear(dv: *mut SciObjVec, k: i64) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| sci_ad_obj_vec_clear(unsafe { lane_ptr(dv, j) }));
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_insert(
    dv: *mut SciObjVec,
    idx: i64,
    dval: *mut SciObjVec,
    k: i64,
) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_obj_vec_insert(lane_ptr(dv, j), idx, lane_ptr(dval, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_remove(
    dv: *mut SciObjVec,
    idx: i64,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| sci_ad_obj_vec_remove(unsafe { lane_ptr(dv, j) }, idx))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_reverse(dv: *mut SciObjVec, k: i64) {
    if dv.is_null() {
        return;
    }
    for_each_lane(k, |j| sci_ad_obj_vec_reverse(unsafe { lane_ptr(dv, j) }));
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_obj_vec_slice(
    dv: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_obj_vec_slice(
            unsafe { lane_ptr(dv, j) },
            start,
            has_start,
            end,
            has_end,
            inclusive,
        )
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_gather(
    dv: *mut SciObjVec,
    idxs: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_obj_vec_gather(unsafe { lane_ptr(dv, j) }, idxs)
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_mask_get(
    dv: *mut SciObjVec,
    mask: *mut SciVec,
    k: i64,
) -> *mut SciObjVec {
    if dv.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_obj_vec_mask_get(unsafe { lane_ptr(dv, j) }, mask)
    })
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_concat(
    vecs: *mut SciObjVec,
    dvecs: *mut SciObjVec,
    k: i64,
) -> *mut SciObjVec {
    if vecs.is_null() || dvecs.is_null() {
        return ptr::null_mut();
    }
    map_lanes_ptr(k, |j| {
        sci_ad_obj_vec_concat(vecs, unsafe { lane_ptr(dvecs, j) })
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C-unwind" fn sci_vad_obj_vec_slice_set(
    dv: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    rhs: *mut SciObjVec,
    drhs: *mut SciObjVec,
    k: i64,
) {
    if dv.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_obj_vec_slice_set(
            lane_ptr(dv, j),
            start,
            has_start,
            end,
            has_end,
            inclusive,
            rhs,
            lane_ptr(drhs, j),
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_scatter(
    dv: *mut SciObjVec,
    idxs: *mut SciVec,
    rhs: *mut SciObjVec,
    drhs: *mut SciObjVec,
    k: i64,
) {
    if dv.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_obj_vec_scatter(lane_ptr(dv, j), idxs, rhs, lane_ptr(drhs, j));
    });
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vad_obj_vec_mask_set(
    dv: *mut SciObjVec,
    mask: *mut SciVec,
    rhs: *mut SciObjVec,
    drhs: *mut SciObjVec,
    k: i64,
) {
    if dv.is_null() || rhs.is_null() {
        return;
    }
    for_each_lane(k, |j| unsafe {
        sci_ad_obj_vec_mask_set(lane_ptr(dv, j), mask, rhs, lane_ptr(drhs, j));
    });
}

/// JIT symbol table entries for all vectorized forward-mode AD runtime primitives.
pub fn vad_jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_vad_basis_vec", sci_vad_basis_vec as *const u8),
        ("sci_vad_scalar_to_vec", sci_vad_scalar_to_vec as *const u8),
        ("sci_vad_neg", sci_vad_neg as *const u8),
        ("sci_vad_scale_f64", sci_vad_scale_f64 as *const u8),
        ("sci_vad_div_f64", sci_vad_div_f64 as *const u8),
        ("sci_vad_abs_deriv", sci_vad_abs_deriv as *const u8),
        ("sci_vad_add", sci_vad_add as *const u8),
        ("sci_vad_sub", sci_vad_sub as *const u8),
        ("sci_vad_lincomb2", sci_vad_lincomb2 as *const u8),
        ("sci_vad_div", sci_vad_div as *const u8),
        ("sci_vad_pow_deriv", sci_vad_pow_deriv as *const u8),
        ("sci_vad_zero_like", sci_vad_zero_like as *const u8),
        ("sci_vad_ensure_shadow", sci_vad_ensure_shadow as *const u8),
        ("sci_vad_copy", sci_vad_copy as *const u8),
        ("sci_vad_copy_or_zero", sci_vad_copy_or_zero as *const u8),
        (
            "sci_vad_deepcopy_or_zero",
            sci_vad_deepcopy_or_zero as *const u8,
        ),
        ("sci_vad_hypot", sci_vad_hypot as *const u8),
        ("sci_vad_atan2", sci_vad_atan2 as *const u8),
        ("sci_vad_cbrt", sci_vad_cbrt as *const u8),
        ("sci_vad_clamp_f64", sci_vad_clamp_f64 as *const u8),
        ("sci_vad_vec_get", sci_vad_vec_get as *const u8),
        ("sci_vad_vec_set", sci_vad_vec_set as *const u8),
        ("sci_vad_mat_get", sci_vad_mat_get as *const u8),
        ("sci_vad_mat_set", sci_vad_mat_set as *const u8),
        ("sci_vad_tuple_get_f64", sci_vad_tuple_get_f64 as *const u8),
        ("sci_vad_tuple_set_f64", sci_vad_tuple_set_f64 as *const u8),
        ("sci_vad_tuple_get_ptr", sci_vad_tuple_get_ptr as *const u8),
        ("sci_vad_tuple_set_ptr", sci_vad_tuple_set_ptr as *const u8),
        ("sci_vad_obj_vec_get", sci_vad_obj_vec_get as *const u8),
        ("sci_vad_obj_vec_set", sci_vad_obj_vec_set as *const u8),
        ("sci_vad_vec_linspace", sci_vad_vec_linspace as *const u8),
        ("sci_vad_vec_add", sci_vad_vec_add as *const u8),
        ("sci_vad_vec_sub", sci_vad_vec_sub as *const u8),
        ("sci_vad_vec_mul", sci_vad_vec_mul as *const u8),
        ("sci_vad_vec_div", sci_vad_vec_div as *const u8),
        ("sci_vad_vec_scale", sci_vad_vec_scale as *const u8),
        (
            "sci_vad_vec_add_scalar",
            sci_vad_vec_add_scalar as *const u8,
        ),
        (
            "sci_vad_vec_pow_scalar",
            sci_vad_vec_pow_scalar as *const u8,
        ),
        ("sci_vad_vec_map_unary", sci_vad_vec_map_unary as *const u8),
        ("sci_vad_vec_cross", sci_vad_vec_cross as *const u8),
        ("sci_vad_vec_outer", sci_vad_vec_outer as *const u8),
        ("sci_vad_vec_sum", sci_vad_vec_sum as *const u8),
        ("sci_vad_vec_min", sci_vad_vec_min as *const u8),
        ("sci_vad_vec_max", sci_vad_vec_max as *const u8),
        ("sci_vad_vec_copy", sci_vad_vec_copy as *const u8),
        ("sci_vad_vec_slice", sci_vad_vec_slice as *const u8),
        ("sci_vad_vec_gather", sci_vad_vec_gather as *const u8),
        ("sci_vad_vec_mask_get", sci_vad_vec_mask_get as *const u8),
        ("sci_vad_vec_concat", sci_vad_vec_concat as *const u8),
        ("sci_vad_vec_push", sci_vad_vec_push as *const u8),
        ("sci_vad_vec_pop", sci_vad_vec_pop as *const u8),
        ("sci_vad_vec_extend", sci_vad_vec_extend as *const u8),
        ("sci_vad_vec_clear", sci_vad_vec_clear as *const u8),
        ("sci_vad_vec_insert", sci_vad_vec_insert as *const u8),
        ("sci_vad_vec_remove", sci_vad_vec_remove as *const u8),
        ("sci_vad_vec_reverse", sci_vad_vec_reverse as *const u8),
        ("sci_vad_vec_slice_set", sci_vad_vec_slice_set as *const u8),
        (
            "sci_vad_vec_slice_set_scalar",
            sci_vad_vec_slice_set_scalar as *const u8,
        ),
        ("sci_vad_vec_scatter", sci_vad_vec_scatter as *const u8),
        (
            "sci_vad_vec_scatter_scalar",
            sci_vad_vec_scatter_scalar as *const u8,
        ),
        ("sci_vad_vec_mask_set", sci_vad_vec_mask_set as *const u8),
        (
            "sci_vad_vec_mask_set_scalar",
            sci_vad_vec_mask_set_scalar as *const u8,
        ),
        ("sci_vad_mat_add", sci_vad_mat_add as *const u8),
        ("sci_vad_mat_sub", sci_vad_mat_sub as *const u8),
        ("sci_vad_mat_mul_elem", sci_vad_mat_mul_elem as *const u8),
        ("sci_vad_mat_div_elem", sci_vad_mat_div_elem as *const u8),
        ("sci_vad_mat_scale", sci_vad_mat_scale as *const u8),
        (
            "sci_vad_mat_add_scalar",
            sci_vad_mat_add_scalar as *const u8,
        ),
        (
            "sci_vad_mat_pow_scalar",
            sci_vad_mat_pow_scalar as *const u8,
        ),
        ("sci_vad_mat_map_unary", sci_vad_mat_map_unary as *const u8),
        ("sci_vad_mat_sum", sci_vad_mat_sum as *const u8),
        ("sci_vad_mat_min", sci_vad_mat_min as *const u8),
        ("sci_vad_mat_max", sci_vad_mat_max as *const u8),
        ("sci_vad_mat_norm", sci_vad_mat_norm as *const u8),
        ("sci_vad_mat_copy", sci_vad_mat_copy as *const u8),
        (
            "sci_vad_mat_diag_from_vec",
            sci_vad_mat_diag_from_vec as *const u8,
        ),
        (
            "sci_vad_mat_diag_to_vec",
            sci_vad_mat_diag_to_vec as *const u8,
        ),
        (
            "sci_vad_mat_block_diag",
            sci_vad_mat_block_diag as *const u8,
        ),
        ("sci_vad_mat_vstack", sci_vad_mat_vstack as *const u8),
        ("sci_vad_mat_hstack", sci_vad_mat_hstack as *const u8),
        ("sci_vad_mat_row", sci_vad_mat_row as *const u8),
        ("sci_vad_mat_col", sci_vad_mat_col as *const u8),
        (
            "sci_vad_mat_submat_range",
            sci_vad_mat_submat_range as *const u8,
        ),
        ("sci_vad_mat_row_range", sci_vad_mat_row_range as *const u8),
        ("sci_vad_mat_col_range", sci_vad_mat_col_range as *const u8),
        ("sci_vad_mat_gather", sci_vad_mat_gather as *const u8),
        (
            "sci_vad_mat_gather_row",
            sci_vad_mat_gather_row as *const u8,
        ),
        (
            "sci_vad_mat_gather_col",
            sci_vad_mat_gather_col as *const u8,
        ),
        (
            "sci_vad_mat_submat_range_set",
            sci_vad_mat_submat_range_set as *const u8,
        ),
        (
            "sci_vad_mat_submat_range_set_scalar",
            sci_vad_mat_submat_range_set_scalar as *const u8,
        ),
        (
            "sci_vad_mat_row_range_set",
            sci_vad_mat_row_range_set as *const u8,
        ),
        (
            "sci_vad_mat_row_range_set_scalar",
            sci_vad_mat_row_range_set_scalar as *const u8,
        ),
        (
            "sci_vad_mat_col_range_set",
            sci_vad_mat_col_range_set as *const u8,
        ),
        (
            "sci_vad_mat_col_range_set_scalar",
            sci_vad_mat_col_range_set_scalar as *const u8,
        ),
        ("sci_vad_mat_scatter", sci_vad_mat_scatter as *const u8),
        (
            "sci_vad_mat_scatter_scalar",
            sci_vad_mat_scatter_scalar as *const u8,
        ),
        (
            "sci_vad_mat_scatter_row",
            sci_vad_mat_scatter_row as *const u8,
        ),
        (
            "sci_vad_mat_scatter_row_scalar",
            sci_vad_mat_scatter_row_scalar as *const u8,
        ),
        (
            "sci_vad_mat_scatter_col",
            sci_vad_mat_scatter_col as *const u8,
        ),
        (
            "sci_vad_mat_scatter_col_scalar",
            sci_vad_mat_scatter_col_scalar as *const u8,
        ),
        ("sci_vad_obj_vec_push", sci_vad_obj_vec_push as *const u8),
        ("sci_vad_obj_vec_pop", sci_vad_obj_vec_pop as *const u8),
        (
            "sci_vad_obj_vec_extend",
            sci_vad_obj_vec_extend as *const u8,
        ),
        ("sci_vad_obj_vec_clear", sci_vad_obj_vec_clear as *const u8),
        (
            "sci_vad_obj_vec_insert",
            sci_vad_obj_vec_insert as *const u8,
        ),
        (
            "sci_vad_obj_vec_remove",
            sci_vad_obj_vec_remove as *const u8,
        ),
        (
            "sci_vad_obj_vec_reverse",
            sci_vad_obj_vec_reverse as *const u8,
        ),
        ("sci_vad_obj_vec_slice", sci_vad_obj_vec_slice as *const u8),
        (
            "sci_vad_obj_vec_gather",
            sci_vad_obj_vec_gather as *const u8,
        ),
        (
            "sci_vad_obj_vec_mask_get",
            sci_vad_obj_vec_mask_get as *const u8,
        ),
        (
            "sci_vad_obj_vec_concat",
            sci_vad_obj_vec_concat as *const u8,
        ),
        (
            "sci_vad_obj_vec_slice_set",
            sci_vad_obj_vec_slice_set as *const u8,
        ),
        (
            "sci_vad_obj_vec_scatter",
            sci_vad_obj_vec_scatter as *const u8,
        ),
        (
            "sci_vad_obj_vec_mask_set",
            sci_vad_obj_vec_mask_set as *const u8,
        ),
    ]
}
