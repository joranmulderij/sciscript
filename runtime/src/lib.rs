//! Core runtime library for compiled SciScript programs.
//!
//! Provides only the minimal low-level runtime primitives needed by generated machine code:
//! - Copy-on-Write dense vectors (`SciVec`) and column-major matrices (`SciMat`)
//! - Runtime strings (`SciStr`) and tuples (`SciTuple`)
//! - Printing, `assert`, and generic program-exit hooks (`register_exit_hook`)
//! - Scalar math intrinsics and elementwise vector operations
//!
//! All standard-library packages live under `stdlib/` and depend on `sciscript-rt`.

use std::slice;
use std::sync::{Arc, Mutex};

// ============================================================================
// Core Vector & Matrix Runtime Types (Copy-on-Write)
// ============================================================================

#[repr(C)]
pub struct SciVec {
    data: Arc<Vec<f64>>,
}

impl SciVec {
    pub fn from_vec(v: Vec<f64>) -> *mut SciVec {
        Box::into_raw(Box::new(SciVec { data: Arc::new(v) }))
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn make_mut(&mut self) -> &mut Vec<f64> {
        Arc::make_mut(&mut self.data)
    }
}

#[repr(C)]
pub struct SciMat {
    pub rows: usize,
    pub cols: usize,
    /// Column-major storage: element (r, c) is at `c * rows + r`.
    data: Arc<Vec<f64>>,
}

impl SciMat {
    pub fn from_col_major(rows: usize, cols: usize, data: Vec<f64>) -> *mut SciMat {
        Box::into_raw(Box::new(SciMat {
            rows,
            cols,
            data: Arc::new(data),
        }))
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[c * self.rows + r]
    }
}

// ============================================================================
// I/O & Assertions
// ============================================================================

pub(crate) unsafe fn str_from_raw<'a>(ptr: *const u8, len: usize) -> &'a str {
    if ptr.is_null() || len == 0 {
        return "";
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).unwrap_or("")
}

// ============================================================================
// Runtime String Type (`SciStr`)
// ============================================================================

#[repr(C)]
pub struct SciStr {
    data: String,
}

impl SciStr {
    pub fn from_string(data: String) -> *mut Self {
        Box::into_raw(Box::new(Self { data }))
    }

    pub fn as_str(&self) -> &str {
        &self.data
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_new(ptr: *const u8, len: usize) -> *mut SciStr {
    let s = unsafe { str_from_raw(ptr, len) };
    SciStr::from_string(s.to_owned())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_concat(a: *mut SciStr, b: *mut SciStr) -> *mut SciStr {
    let sa = if a.is_null() { "" } else { unsafe { (&*a).as_str() } };
    let sb = if b.is_null() { "" } else { unsafe { (&*b).as_str() } };
    let mut out = String::with_capacity(sa.len() + sb.len());
    out.push_str(sa);
    out.push_str(sb);
    SciStr::from_string(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_eq(a: *mut SciStr, b: *mut SciStr) -> i8 {
    let sa = if a.is_null() { "" } else { unsafe { (&*a).as_str() } };
    let sb = if b.is_null() { "" } else { unsafe { (&*b).as_str() } };
    i8::from(sa == sb)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_len(s: *mut SciStr) -> i64 {
    if s.is_null() {
        return 0;
    }
    unsafe { (&*s).data.len() as i64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_from_i64(val: i64) -> *mut SciStr {
    SciStr::from_string(val.to_string())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_from_f64(val: f64) -> *mut SciStr {
    SciStr::from_string(val.to_string())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_from_f64_fmt(val: f64, prec: i64, sci_mode: i64) -> *mut SciStr {
    let p = prec.max(0) as usize;
    let formatted = if sci_mode != 0 {
        format!("{val:.p$e}")
    } else {
        format!("{val:.p$}")
    };
    SciStr::from_string(formatted)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_from_bool(val: i8) -> *mut SciStr {
    SciStr::from_string(if val != 0 { "true" } else { "false" }.to_owned())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_from_vec(ptr: *mut SciVec) -> *mut SciStr {
    if ptr.is_null() {
        return SciStr::from_string("[]".to_owned());
    }
    let v = unsafe { &*ptr };
    let mut out = String::from("[");
    for (i, x) in v.as_slice().iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        use std::fmt::Write;
        let _ = write!(out, "{x:.4}");
    }
    out.push(']');
    SciStr::from_string(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_sci_str(ptr: *mut SciStr) {
    if !ptr.is_null() {
        let s = unsafe { (&*ptr).as_str() };
        print!("{s}");
    }
}

// ============================================================================
// Runtime Tuple Type (`SciTuple`)
// ============================================================================

#[repr(C)]
pub struct SciTuple {
    slots: Vec<u64>,
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_new(len: i64) -> *mut SciTuple {
    Box::into_raw(Box::new(SciTuple {
        slots: vec![0u64; len.max(0) as usize],
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_i64(t: *mut SciTuple, idx: i64, val: i64) {
    let tup = unsafe { &mut *t };
    tup.slots[idx as usize] = val as u64;
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_i64(t: *mut SciTuple, idx: i64) -> i64 {
    let tup = unsafe { &*t };
    tup.slots[idx as usize] as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_f64(t: *mut SciTuple, idx: i64, val: f64) {
    let tup = unsafe { &mut *t };
    tup.slots[idx as usize] = val.to_bits();
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_f64(t: *mut SciTuple, idx: i64) -> f64 {
    let tup = unsafe { &*t };
    f64::from_bits(tup.slots[idx as usize])
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_ptr(t: *mut SciTuple, idx: i64, val: *mut u8) {
    let tup = unsafe { &mut *t };
    tup.slots[idx as usize] = val as usize as u64;
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_ptr(t: *mut SciTuple, idx: i64) -> *mut u8 {
    let tup = unsafe { &*t };
    tup.slots[idx as usize] as usize as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_bool(t: *mut SciTuple, idx: i64, val: i8) {
    let tup = unsafe { &mut *t };
    tup.slots[idx as usize] = u64::from(val != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_bool(t: *mut SciTuple, idx: i64) -> i8 {
    let tup = unsafe { &*t };
    i8::from(tup.slots[idx as usize] != 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_str(ptr: *const u8, len: usize) {
    let s = unsafe { str_from_raw(ptr, len) };
    print!("{s}");
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_i64(val: i64) {
    print!("{val}");
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_f64(val: f64) {
    print!("{val}");
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_f64_fmt(val: f64, prec: i64, sci_mode: i64) {
    let p = prec.max(0) as usize;
    if sci_mode != 0 {
        print!("{val:.p$e}");
    } else {
        print!("{val:.p$}");
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_bool(val: i8) {
    print!("{}", if val != 0 { "true" } else { "false" });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_newline() {
    println!();
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_vec(ptr: *mut SciVec) {
    if ptr.is_null() {
        print!("[]");
        return;
    }
    let v = unsafe { &*ptr };
    print!("[");
    for (i, x) in v.as_slice().iter().enumerate() {
        if i > 0 {
            print!(", ");
        }
        print!("{x:.4}");
    }
    print!("]");
}

use std::cell::{Cell, RefCell};

thread_local! {
    static TEST_ASSERT_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TEST_ASSERT_FAILURE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Enable capturing `sci_assert` failures on the current thread instead of unwinding
/// through JIT frames (which lack platform unwind tables on macOS/ARM64).
pub fn begin_test_capture() {
    TEST_ASSERT_ACTIVE.with(|a| a.set(true));
    TEST_ASSERT_FAILURE.with(|f| *f.borrow_mut() = None);
}

/// Disable test assertion capture and return the first failure message, if any.
pub fn end_test_capture() -> Option<String> {
    TEST_ASSERT_ACTIVE.with(|a| a.set(false));
    TEST_ASSERT_FAILURE.with(|f| f.borrow_mut().take())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_assert(cond: i8, msg_ptr: *const u8, msg_len: usize) {
    if cond == 0 {
        let msg = unsafe { str_from_raw(msg_ptr, msg_len) };
        let full = if msg.is_empty() {
            "SciScript assertion failed".to_string()
        } else {
            format!("SciScript assertion failed: {msg}")
        };
        let captured = TEST_ASSERT_ACTIVE.with(|a| a.get());
        if captured {
            TEST_ASSERT_FAILURE.with(|f| {
                let mut slot = f.borrow_mut();
                if slot.is_none() {
                    *slot = Some(full);
                }
            });
            return;
        }
        panic!("{full}");
    }
}

// ============================================================================
// Scalar Math Intrinsics
// ============================================================================

#[unsafe(no_mangle)] pub extern "C" fn sci_sin(x: f64) -> f64 { x.sin() }
#[unsafe(no_mangle)] pub extern "C" fn sci_cos(x: f64) -> f64 { x.cos() }
#[unsafe(no_mangle)] pub extern "C" fn sci_tan(x: f64) -> f64 { x.tan() }
#[unsafe(no_mangle)] pub extern "C" fn sci_asin(x: f64) -> f64 { x.asin() }
#[unsafe(no_mangle)] pub extern "C" fn sci_acos(x: f64) -> f64 { x.acos() }
#[unsafe(no_mangle)] pub extern "C" fn sci_atan(x: f64) -> f64 { x.atan() }
#[unsafe(no_mangle)] pub extern "C" fn sci_sinh(x: f64) -> f64 { x.sinh() }
#[unsafe(no_mangle)] pub extern "C" fn sci_cosh(x: f64) -> f64 { x.cosh() }
#[unsafe(no_mangle)] pub extern "C" fn sci_tanh(x: f64) -> f64 { x.tanh() }
#[unsafe(no_mangle)] pub extern "C" fn sci_exp(x: f64) -> f64 { x.exp() }
#[unsafe(no_mangle)] pub extern "C" fn sci_ln(x: f64) -> f64 { x.ln() }
#[unsafe(no_mangle)] pub extern "C" fn sci_log10(x: f64) -> f64 { x.log10() }
#[unsafe(no_mangle)] pub extern "C" fn sci_log2(x: f64) -> f64 { x.log2() }
#[unsafe(no_mangle)] pub extern "C" fn sci_sqrt(x: f64) -> f64 { x.sqrt() }
#[unsafe(no_mangle)] pub extern "C" fn sci_abs(x: f64) -> f64 { x.abs() }
#[unsafe(no_mangle)] pub extern "C" fn sci_pow(x: f64, y: f64) -> f64 { x.powf(y) }
#[unsafe(no_mangle)] pub extern "C" fn sci_floor(x: f64) -> f64 { x.floor() }
#[unsafe(no_mangle)] pub extern "C" fn sci_ceil(x: f64) -> f64 { x.ceil() }
#[unsafe(no_mangle)] pub extern "C" fn sci_round(x: f64) -> f64 { x.round() }

/// Exact forward-mode derivative of `u^v` given `(u, du, v, dv)`.
/// Avoids `ln(u) * 0.0 == NaN` when `v` is constant (`dv == 0.0`) and `u <= 0.0`.
#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_pow_deriv(u: f64, du: f64, v: f64, dv: f64) -> f64 {
    let t1 = if du == 0.0 {
        0.0
    } else {
        v * u.powf(v - 1.0) * du
    };
    let t2 = if dv == 0.0 {
        0.0
    } else {
        u.powf(v) * u.ln() * dv
    };
    t1 + t2
}

/// Forward-mode derivative of `abs(u)` given `(u, du)`.
#[unsafe(no_mangle)]
pub extern "C" fn sci_ad_abs_deriv(u: f64, du: f64) -> f64 {
    if u > 0.0 {
        du
    } else if u < 0.0 {
        -du
    } else {
        0.0
    }
}

// ============================================================================
// Core Vector & Matrix Container Primitives
// ============================================================================

fn resolve_idx(idx: i64, len: usize) -> usize {
    let i = if idx < 0 { len as i64 + idx } else { idx };
    assert!(
        i >= 0 && (i as usize) < len,
        "index {idx} out of bounds for vector of length {len}"
    );
    i as usize
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_new(len: i64) -> *mut SciVec {
    SciVec::from_vec(vec![0.0; len.max(0) as usize])
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_linspace(start: f64, stop: f64, n: i64) -> *mut SciVec {
    let n = n.max(0) as usize;
    if n == 0 {
        return SciVec::from_vec(Vec::new());
    }
    if n == 1 {
        return SciVec::from_vec(vec![start]);
    }
    let step = (stop - start) / ((n - 1) as f64);
    let data = (0..n).map(|i| start + step * (i as f64)).collect();
    SciVec::from_vec(data)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_len(v: *mut SciVec) -> i64 {
    unsafe { (*v).as_slice().len() as i64 }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_get(v: *mut SciVec, idx: i64) -> f64 {
    let s = unsafe { (*v).as_slice() };
    s[resolve_idx(idx, s.len())]
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_set(v: *mut SciVec, idx: i64, val: f64) {
    let vec = unsafe { (*v).make_mut() };
    let i = resolve_idx(idx, vec.len());
    vec[i] = val;
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_push(v: *mut SciVec, val: f64) {
    let vec = unsafe { (*v).make_mut() };
    vec.push(val);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_clone(v: *mut SciVec) -> *mut SciVec {
    let src = unsafe { &*v };
    Box::into_raw(Box::new(SciVec {
        data: Arc::clone(&src.data),
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_sum(a: *mut SciVec) -> f64 {
    unsafe { (*a).as_slice().iter().sum() }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_min(a: *mut SciVec) -> f64 {
    unsafe {
        (*a).as_slice()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_max(a: *mut SciVec) -> f64 {
    unsafe {
        (*a).as_slice()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_add(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    assert_eq!(sa.len(), sb.len(), "vector add length mismatch");
    SciVec::from_vec(sa.iter().zip(sb).map(|(x, y)| x + y).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_sub(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    assert_eq!(sa.len(), sb.len(), "vector sub length mismatch");
    SciVec::from_vec(sa.iter().zip(sb).map(|(x, y)| x - y).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_mul(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    assert_eq!(sa.len(), sb.len(), "vector mul length mismatch");
    SciVec::from_vec(sa.iter().zip(sb).map(|(x, y)| x * y).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_div(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    assert_eq!(sa.len(), sb.len(), "vector div length mismatch");
    SciVec::from_vec(sa.iter().zip(sb).map(|(x, y)| x / y).collect())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_scale(v: *mut SciVec, s: f64) -> *mut SciVec {
    let sv = unsafe { (*v).as_slice() };
    SciVec::from_vec(sv.iter().map(|x| x * s).collect())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_add_scalar(v: *mut SciVec, s: f64) -> *mut SciVec {
    let sv = unsafe { (*v).as_slice() };
    SciVec::from_vec(sv.iter().map(|x| x + s).collect())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_pow_scalar(v: *mut SciVec, p: f64) -> *mut SciVec {
    let sv = unsafe { (*v).as_slice() };
    SciVec::from_vec(sv.iter().map(|x| x.powf(p)).collect())
}

/// Broadcasted unary math function on vector:
/// 0=sin, 1=cos, 2=tan, 3=exp, 4=ln, 5=sqrt, 6=abs, 7=log10
#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_map_unary(v: *mut SciVec, op: i64) -> *mut SciVec {
    let sv = unsafe { (*v).as_slice() };
    let out: Vec<f64> = match op {
        0 => sv.iter().map(|x| x.sin()).collect(),
        1 => sv.iter().map(|x| x.cos()).collect(),
        2 => sv.iter().map(|x| x.tan()).collect(),
        3 => sv.iter().map(|x| x.exp()).collect(),
        4 => sv.iter().map(|x| x.ln()).collect(),
        5 => sv.iter().map(|x| x.sqrt()).collect(),
        6 => sv.iter().map(|x| x.abs()).collect(),
        7 => sv.iter().map(|x| x.log10()).collect(),
        _ => sv.to_vec(),
    };
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_new(rows: i64, cols: i64) -> *mut SciMat {
    let r = rows.max(0) as usize;
    let c = cols.max(0) as usize;
    SciMat::from_col_major(r, c, vec![0.0; r * c])
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_get(m: *mut SciMat, r: i64, c: i64) -> f64 {
    let mat = unsafe { &*m };
    let ri = resolve_idx(r, mat.rows);
    let ci = resolve_idx(c, mat.cols);
    mat.get(ri, ci)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_set(m: *mut SciMat, r: i64, c: i64, val: f64) {
    let mat = unsafe { &mut *m };
    let ri = resolve_idx(r, mat.rows);
    let ci = resolve_idx(c, mat.cols);
    let rows = mat.rows;
    let data = Arc::make_mut(&mut mat.data);
    data[ci * rows + ri] = val;
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_scale(m: *mut SciMat, s: f64) -> *mut SciMat {
    let mat = unsafe { &*m };
    let out = mat.data.iter().map(|x| x * s).collect();
    SciMat::from_col_major(mat.rows, mat.cols, out)
}

// ============================================================================
// Program Exit Hooks (used by packages like `stdlib/plot` to wait on windows)
// ============================================================================

static EXIT_HOOKS: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Register a callback invoked once `main()` finishes (both JIT and AOT).
pub fn register_exit_hook(hook: fn()) {
    let mut hooks = EXIT_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    if !hooks.iter().any(|&h| std::ptr::fn_addr_eq(h, hook)) {
        hooks.push(hook);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_rt_run_exit_hooks() {
    let hooks = {
        let guard = EXIT_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    for hook in hooks {
        hook();
    }
}

/// Core runtime symbols registered in Cranelift JIT (stdlib packages add their own via `sciscript-stdlib`).
pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_rt_run_exit_hooks", sci_rt_run_exit_hooks as *const u8),
        ("sci_str_new", sci_str_new as *const u8),
        ("sci_str_concat", sci_str_concat as *const u8),
        ("sci_str_eq", sci_str_eq as *const u8),
        ("sci_str_len", sci_str_len as *const u8),
        ("sci_str_from_i64", sci_str_from_i64 as *const u8),
        ("sci_str_from_f64", sci_str_from_f64 as *const u8),
        ("sci_str_from_f64_fmt", sci_str_from_f64_fmt as *const u8),
        ("sci_str_from_bool", sci_str_from_bool as *const u8),
        ("sci_str_from_vec", sci_str_from_vec as *const u8),
        ("sci_print_sci_str", sci_print_sci_str as *const u8),
        ("sci_tuple_new", sci_tuple_new as *const u8),
        ("sci_tuple_set_i64", sci_tuple_set_i64 as *const u8),
        ("sci_tuple_get_i64", sci_tuple_get_i64 as *const u8),
        ("sci_tuple_set_f64", sci_tuple_set_f64 as *const u8),
        ("sci_tuple_get_f64", sci_tuple_get_f64 as *const u8),
        ("sci_tuple_set_ptr", sci_tuple_set_ptr as *const u8),
        ("sci_tuple_get_ptr", sci_tuple_get_ptr as *const u8),
        ("sci_tuple_set_bool", sci_tuple_set_bool as *const u8),
        ("sci_tuple_get_bool", sci_tuple_get_bool as *const u8),
        ("sci_print_str", sci_print_str as *const u8),
        ("sci_print_i64", sci_print_i64 as *const u8),
        ("sci_print_f64", sci_print_f64 as *const u8),
        ("sci_print_f64_fmt", sci_print_f64_fmt as *const u8),
        ("sci_print_bool", sci_print_bool as *const u8),
        ("sci_print_newline", sci_print_newline as *const u8),
        ("sci_print_vec", sci_print_vec as *const u8),
        ("sci_assert", sci_assert as *const u8),
        ("sci_sin", sci_sin as *const u8),
        ("sci_cos", sci_cos as *const u8),
        ("sci_tan", sci_tan as *const u8),
        ("sci_asin", sci_asin as *const u8),
        ("sci_acos", sci_acos as *const u8),
        ("sci_atan", sci_atan as *const u8),
        ("sci_sinh", sci_sinh as *const u8),
        ("sci_cosh", sci_cosh as *const u8),
        ("sci_tanh", sci_tanh as *const u8),
        ("sci_exp", sci_exp as *const u8),
        ("sci_ln", sci_ln as *const u8),
        ("sci_log10", sci_log10 as *const u8),
        ("sci_log2", sci_log2 as *const u8),
        ("sci_sqrt", sci_sqrt as *const u8),
        ("sci_abs", sci_abs as *const u8),
        ("sci_pow", sci_pow as *const u8),
        ("sci_floor", sci_floor as *const u8),
        ("sci_ceil", sci_ceil as *const u8),
        ("sci_round", sci_round as *const u8),
        ("sci_ad_pow_deriv", sci_ad_pow_deriv as *const u8),
        ("sci_ad_abs_deriv", sci_ad_abs_deriv as *const u8),
        ("sci_vec_new", sci_vec_new as *const u8),
        ("sci_vec_linspace", sci_vec_linspace as *const u8),
        ("sci_vec_len", sci_vec_len as *const u8),
        ("sci_vec_get", sci_vec_get as *const u8),
        ("sci_vec_set", sci_vec_set as *const u8),
        ("sci_vec_push", sci_vec_push as *const u8),
        ("sci_vec_clone", sci_vec_clone as *const u8),
        ("sci_vec_sum", sci_vec_sum as *const u8),
        ("sci_vec_min", sci_vec_min as *const u8),
        ("sci_vec_max", sci_vec_max as *const u8),
        ("sci_vec_add", sci_vec_add as *const u8),
        ("sci_vec_sub", sci_vec_sub as *const u8),
        ("sci_vec_mul", sci_vec_mul as *const u8),
        ("sci_vec_div", sci_vec_div as *const u8),
        ("sci_vec_scale", sci_vec_scale as *const u8),
        ("sci_vec_add_scalar", sci_vec_add_scalar as *const u8),
        ("sci_vec_pow_scalar", sci_vec_pow_scalar as *const u8),
        ("sci_vec_map_unary", sci_vec_map_unary as *const u8),
        ("sci_mat_new", sci_mat_new as *const u8),
        ("sci_mat_get", sci_mat_get as *const u8),
        ("sci_mat_set", sci_mat_set as *const u8),
        ("sci_mat_scale", sci_mat_scale as *const u8),
    ]
}
