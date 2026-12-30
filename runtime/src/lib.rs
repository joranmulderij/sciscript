//! Core runtime library for compiled SciScript programs.
//!
//! Provides only the minimal low-level runtime primitives needed by generated machine code:
//! - Deterministic reference-counted heap objects (`RcHeader`, `sci_retain`, `sci_release`)
//! - Explicit shallow and deep copy (`sci_copy`, `sci_deepcopy`)
//! - Dense vectors (`SciVec`) and column-major matrices (`SciMat`) with reference semantics
//! - Runtime strings (`SciStr`), tuples/structs (`SciTuple`), and managed extern handles (`SciExtern`)
//! - Printing, `assert`, and generic program-exit hooks (`register_exit_hook`)
//! - Scalar math intrinsics and elementwise vector operations
//!
//! All standard-library packages live under `stdlib/` and depend on `sciscript-rt`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::slice;
use std::sync::Mutex;

// ============================================================================
// Intrusive Reference Counting & Copy/Deepcopy Infrastructure
// ============================================================================

pub type DropFn = unsafe extern "C" fn(*mut RcHeader);
pub type CopyFn = unsafe extern "C" fn(*mut RcHeader) -> *mut RcHeader;
pub type ExternDropFn = unsafe extern "C" fn(*mut u8);

thread_local! {
    static LIVE_OBJECTS: Cell<i64> = const { Cell::new(0) };
    static DEEPCOPY_MEMO: RefCell<Option<HashMap<usize, *mut RcHeader>>> = const { RefCell::new(None) };
}

mod ad;
mod vad;
pub use ad::*;
pub use vad::*;

pub const RC_KIND_EXTERN: u8 = 0;
pub const RC_KIND_VEC: u8 = 1;
pub const RC_KIND_MAT: u8 = 2;
pub const RC_KIND_STR: u8 = 3;
pub const RC_KIND_TUPLE: u8 = 4;
pub const RC_KIND_OBJ_VEC: u8 = 5;

/// Intrusive header placed at offset 0 of every RC-managed runtime heap object.
#[repr(C)]
pub struct RcHeader {
    count: usize,
    drop_fn: DropFn,
    copy_fn: CopyFn,
    deepcopy_fn: CopyFn,
    pub(crate) kind: u8,
}

impl RcHeader {
    #[inline]
    pub fn new(drop_fn: DropFn, copy_fn: CopyFn, deepcopy_fn: CopyFn, kind: u8) -> Self {
        LIVE_OBJECTS.with(|c| c.set(c.get() + 1));
        Self {
            count: 1,
            drop_fn,
            copy_fn,
            deepcopy_fn,
            kind,
        }
    }
}

impl Drop for RcHeader {
    fn drop(&mut self) {
        LIVE_OBJECTS.with(|c| c.set(c.get() - 1));
    }
}

/// Returns the number of currently live RC-managed heap objects on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn sci_live_objects() -> i64 {
    LIVE_OBJECTS.with(|c| c.get())
}

/// Resets the current thread's live object counter (for isolated unit/integration tests).
pub fn reset_live_objects() {
    LIVE_OBJECTS.with(|c| c.set(0));
}

/// Returns the current reference count of an RC-managed object (or 0 for null).
#[unsafe(no_mangle)]
pub extern "C" fn sci_ref_count(ptr: *mut u8) -> i64 {
    if ptr.is_null() {
        return 0;
    }
    let hdr = unsafe { &*(ptr as *const RcHeader) };
    hdr.count as i64
}

/// Increments the reference count of an RC-managed object. Safe no-op on null.
#[unsafe(no_mangle)]
pub extern "C" fn sci_retain(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    let hdr = unsafe { &mut *(ptr as *mut RcHeader) };
    debug_assert!(hdr.count > 0, "sci_retain called on already-freed object");
    hdr.count += 1;
}

/// Decrements the reference count of an RC-managed object, running its destructor when it hits 0.
/// Safe no-op on null.
#[unsafe(no_mangle)]
pub extern "C" fn sci_release(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    let hdr_ptr = ptr as *mut RcHeader;
    let hdr = unsafe { &mut *hdr_ptr };
    debug_assert!(hdr.count > 0, "sci_release called on already-freed object (double free)");
    if hdr.count <= 1 {
        hdr.count = 0;
        let drop_fn = hdr.drop_fn;
        unsafe { drop_fn(hdr_ptr) };
    } else {
        hdr.count -= 1;
    }
}

/// Shallow copy of any RC-managed object. Returns a newly owned (+1) pointer.
#[unsafe(no_mangle)]
pub extern "C" fn sci_copy(ptr: *mut u8) -> *mut u8 {
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    let hdr_ptr = ptr as *mut RcHeader;
    let copy_fn = unsafe { (*hdr_ptr).copy_fn };
    unsafe { copy_fn(hdr_ptr) as *mut u8 }
}

unsafe fn deepcopy_inner(hdr_ptr: *mut RcHeader) -> *mut RcHeader {
    if hdr_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let key = hdr_ptr as usize;
    if let Some(existing) = DEEPCOPY_MEMO.with(|m| m.borrow().as_ref().and_then(|map| map.get(&key).copied())) {
        sci_retain(existing as *mut u8);
        return existing;
    }
    let deepcopy_fn = unsafe { (*hdr_ptr).deepcopy_fn };
    unsafe { deepcopy_fn(hdr_ptr) }
}

fn memo_insert(old: *mut RcHeader, new: *mut RcHeader) {
    DEEPCOPY_MEMO.with(|m| {
        if let Some(map) = m.borrow_mut().as_mut() {
            map.insert(old as usize, new);
        }
    });
}

/// Deep copy of any RC-managed object (recursively duplicates nested containers, preserving DAG/cycle structure).
/// Returns a newly owned (+1) pointer.
#[unsafe(no_mangle)]
pub extern "C" fn sci_deepcopy(ptr: *mut u8) -> *mut u8 {
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    let hdr_ptr = ptr as *mut RcHeader;
    let is_root = DEEPCOPY_MEMO.with(|m| {
        let mut guard = m.borrow_mut();
        if guard.is_none() {
            *guard = Some(HashMap::new());
            true
        } else {
            false
        }
    });
    let res = unsafe { deepcopy_inner(hdr_ptr) };
    if is_root {
        DEEPCOPY_MEMO.with(|m| {
            *m.borrow_mut() = None;
        });
    }
    res as *mut u8
}

// ============================================================================
// Managed Extern Handle Wrapper (`SciExtern`, used by `@drop` extern types)
// ============================================================================

#[repr(C)]
pub struct SciExtern {
    hdr: RcHeader,
    raw: *mut u8,
    extern_drop: Option<ExternDropFn>,
}

unsafe extern "C" fn sci_extern_drop(hdr: *mut RcHeader) {
    let ext = unsafe { Box::from_raw(hdr as *mut SciExtern) };
    if !ext.raw.is_null() {
        if let Some(drop_fn) = ext.extern_drop {
            unsafe { drop_fn(ext.raw) };
        }
    }
}

unsafe extern "C" fn sci_extern_copy(hdr: *mut RcHeader) -> *mut RcHeader {
    // Opaque native handles cannot be bitwise-duplicated; retain and share the handle.
    sci_retain(hdr as *mut u8);
    hdr
}

/// Wraps a raw foreign pointer and its C-ABI destructor in an RC-managed `SciExtern` handle.
#[unsafe(no_mangle)]
pub extern "C" fn sci_extern_wrap(raw: *mut u8, drop_fn: *const u8) -> *mut SciExtern {
    let extern_drop: Option<ExternDropFn> = if drop_fn.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute::<*const u8, ExternDropFn>(drop_fn) })
    };
    Box::into_raw(Box::new(SciExtern {
        hdr: RcHeader::new(sci_extern_drop, sci_extern_copy, sci_extern_copy, RC_KIND_EXTERN),
        raw,
        extern_drop,
    }))
}

/// Extracts the underlying raw foreign pointer from an RC-managed `SciExtern` handle without taking ownership.
#[unsafe(no_mangle)]
pub extern "C" fn sci_extern_unwrap(handle: *mut SciExtern) -> *mut u8 {
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { (*handle).raw }
}

/// Extracts the underlying raw foreign pointer and clears it to null so the automatic `@drop`
/// becomes a no-op (prevents double-free if user code explicitly invokes the destructor symbol).
#[unsafe(no_mangle)]
pub extern "C" fn sci_extern_take(handle: *mut SciExtern) -> *mut u8 {
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    let ext = unsafe { &mut *handle };
    let raw = ext.raw;
    ext.raw = std::ptr::null_mut();
    raw
}

// ============================================================================
// Core Vector & Matrix Runtime Types (Reference Semantics + Refcounting)
// ============================================================================

#[repr(C)]
pub struct SciVec {
    hdr: RcHeader,
    ptr: *mut f64,
    len: usize,
    cap: usize,
}

impl Drop for SciVec {
    fn drop(&mut self) {
        if self.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
            }
        }
    }
}

unsafe extern "C" fn sci_vec_drop(hdr: *mut RcHeader) {
    unsafe { drop(Box::from_raw(hdr as *mut SciVec)) };
}

unsafe extern "C" fn sci_vec_copy_hdr(hdr: *mut RcHeader) -> *mut RcHeader {
    let src = unsafe { &*(hdr as *const SciVec) };
    let new_ptr = SciVec::from_vec(src.as_slice().to_vec()) as *mut RcHeader;
    memo_insert(hdr, new_ptr);
    new_ptr
}

impl SciVec {
    pub fn from_vec(v: Vec<f64>) -> *mut SciVec {
        let mut md = std::mem::ManuallyDrop::new(v);
        let ptr = md.as_mut_ptr();
        let len = md.len();
        let cap = md.capacity();
        Box::into_raw(Box::new(SciVec {
            hdr: RcHeader::new(sci_vec_drop, sci_vec_copy_hdr, sci_vec_copy_hdr, RC_KIND_VEC),
            ptr,
            len,
            cap,
        }))
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    pub fn push(&mut self, val: f64) {
        let mut v = if self.cap == 0 {
            Vec::new()
        } else {
            unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) }
        };
        v.push(val);
        let mut md = std::mem::ManuallyDrop::new(v);
        self.ptr = md.as_mut_ptr();
        self.len = md.len();
        self.cap = md.capacity();
    }

    pub fn with_vec<R>(&mut self, f: impl FnOnce(&mut Vec<f64>) -> R) -> R {
        let mut v = if self.cap == 0 {
            Vec::new()
        } else {
            unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) }
        };
        let res = f(&mut v);
        let mut md = std::mem::ManuallyDrop::new(v);
        self.ptr = md.as_mut_ptr();
        self.len = md.len();
        self.cap = md.capacity();
        res
    }
}

#[repr(C)]
pub struct SciMat {
    hdr: RcHeader,
    ptr: *mut f64,
    pub rows: usize,
    pub cols: usize,
    cap: usize,
}

impl Drop for SciMat {
    fn drop(&mut self) {
        if self.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(self.ptr, self.rows * self.cols, self.cap));
            }
        }
    }
}

unsafe extern "C" fn sci_mat_drop(hdr: *mut RcHeader) {
    unsafe { drop(Box::from_raw(hdr as *mut SciMat)) };
}

unsafe extern "C" fn sci_mat_copy_hdr(hdr: *mut RcHeader) -> *mut RcHeader {
    let src = unsafe { &*(hdr as *const SciMat) };
    let new_ptr = SciMat::from_col_major(src.rows, src.cols, src.as_slice().to_vec()) as *mut RcHeader;
    memo_insert(hdr, new_ptr);
    new_ptr
}

impl SciMat {
    pub fn from_col_major(rows: usize, cols: usize, data: Vec<f64>) -> *mut SciMat {
        debug_assert_eq!(data.len(), rows * cols);
        let mut md = std::mem::ManuallyDrop::new(data);
        let ptr = md.as_mut_ptr();
        let cap = md.capacity();
        Box::into_raw(Box::new(SciMat {
            hdr: RcHeader::new(sci_mat_drop, sci_mat_copy_hdr, sci_mat_copy_hdr, RC_KIND_MAT),
            ptr,
            rows,
            cols,
            cap,
        }))
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        let n = self.rows * self.cols;
        if n == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr, n) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        let n = self.rows * self.cols;
        if n == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr, n) }
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.as_slice()[c * self.rows + r]
    }
}

/// Compile-time verified field byte offsets for inline JIT/AOT loads and stores.
pub const RC_HEADER_COUNT_OFFSET: i32 = std::mem::offset_of!(RcHeader, count) as i32;
pub const SCI_VEC_PTR_OFFSET: i32 = std::mem::offset_of!(SciVec, ptr) as i32;
pub const SCI_VEC_LEN_OFFSET: i32 = std::mem::offset_of!(SciVec, len) as i32;
pub const SCI_MAT_PTR_OFFSET: i32 = std::mem::offset_of!(SciMat, ptr) as i32;
pub const SCI_MAT_ROWS_OFFSET: i32 = std::mem::offset_of!(SciMat, rows) as i32;
pub const SCI_MAT_COLS_OFFSET: i32 = std::mem::offset_of!(SciMat, cols) as i32;
pub const SCI_TUPLE_SLOTS_PTR_OFFSET: i32 = std::mem::offset_of!(SciTuple, slots_ptr) as i32;
pub const SCI_TUPLE_LEN_OFFSET: i32 = std::mem::offset_of!(SciTuple, len) as i32;
pub const SCI_OBJ_VEC_PTR_OFFSET: i32 = std::mem::offset_of!(SciObjVec, ptr) as i32;
pub const SCI_OBJ_VEC_LEN_OFFSET: i32 = std::mem::offset_of!(SciObjVec, len) as i32;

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
    hdr: RcHeader,
    data: String,
}

unsafe extern "C" fn sci_str_drop(hdr: *mut RcHeader) {
    unsafe { drop(Box::from_raw(hdr as *mut SciStr)) };
}

unsafe extern "C" fn sci_str_copy_hdr(hdr: *mut RcHeader) -> *mut RcHeader {
    let src = unsafe { &*(hdr as *const SciStr) };
    let new_ptr = SciStr::from_string(src.data.clone()) as *mut RcHeader;
    memo_insert(hdr, new_ptr);
    new_ptr
}

impl SciStr {
    pub fn from_string(data: String) -> *mut Self {
        Box::into_raw(Box::new(Self {
            hdr: RcHeader::new(sci_str_drop, sci_str_copy_hdr, sci_str_copy_hdr, RC_KIND_STR),
            data,
        }))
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
pub extern "C" fn sci_str_from_mat(ptr: *mut SciMat) -> *mut SciStr {
    if ptr.is_null() {
        return SciStr::from_string("[]".to_owned());
    }
    let m = unsafe { &*ptr };
    let mut out = String::from("[");
    for r in 0..m.rows {
        if r > 0 {
            out.push_str("; ");
        }
        for c in 0..m.cols {
            if c > 0 {
                out.push_str(", ");
            }
            use std::fmt::Write;
            let _ = write!(out, "{:.4}", m.get(r, c));
        }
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
// Runtime Tuple & Struct Container Type (`SciTuple`)
// ============================================================================

#[repr(C)]
pub struct SciTuple {
    hdr: RcHeader,
    slots_ptr: *mut u64,
    len: usize,
    slots_cap: usize,
    is_ptr: Vec<bool>,
}

impl Drop for SciTuple {
    fn drop(&mut self) {
        if self.slots_cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(self.slots_ptr, self.len, self.slots_cap));
            }
        }
    }
}

impl SciTuple {
    fn new_boxed(slots: Vec<u64>, is_ptr: Vec<bool>) -> *mut SciTuple {
        debug_assert_eq!(slots.len(), is_ptr.len());
        let mut md = std::mem::ManuallyDrop::new(slots);
        let slots_ptr = md.as_mut_ptr();
        let len = md.len();
        let slots_cap = md.capacity();
        Box::into_raw(Box::new(SciTuple {
            hdr: RcHeader::new(sci_tuple_drop, sci_tuple_copy_hdr, sci_tuple_deepcopy_hdr, RC_KIND_TUPLE),
            slots_ptr,
            len,
            slots_cap,
            is_ptr,
        }))
    }

    #[inline]
    fn slots(&self) -> &[u64] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.slots_ptr, self.len) }
        }
    }

    #[inline]
    fn slots_mut(&mut self) -> &mut [u64] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.slots_ptr, self.len) }
        }
    }
}

unsafe extern "C" fn sci_tuple_drop(hdr: *mut RcHeader) {
    let tup = unsafe { Box::from_raw(hdr as *mut SciTuple) };
    for (&slot, &is_p) in tup.slots().iter().zip(tup.is_ptr.iter()) {
        if is_p && slot != 0 {
            sci_release(slot as usize as *mut u8);
        }
    }
}

unsafe extern "C" fn sci_tuple_copy_hdr(hdr: *mut RcHeader) -> *mut RcHeader {
    let src = unsafe { &*(hdr as *const SciTuple) };
    for (&slot, &is_p) in src.slots().iter().zip(src.is_ptr.iter()) {
        if is_p && slot != 0 {
            sci_retain(slot as usize as *mut u8);
        }
    }
    SciTuple::new_boxed(src.slots().to_vec(), src.is_ptr.clone()) as *mut RcHeader
}

unsafe extern "C" fn sci_tuple_deepcopy_hdr(hdr: *mut RcHeader) -> *mut RcHeader {
    let src = unsafe { &*(hdr as *const SciTuple) };
    let n = src.len;
    let dst_ptr = SciTuple::new_boxed(vec![0u64; n], vec![false; n]);
    // Insert into memo before recursing into slots so cyclic graphs terminate safely.
    memo_insert(hdr, dst_ptr as *mut RcHeader);
    let dst = unsafe { &mut *dst_ptr };
    let src_slots = src.slots();
    for i in 0..n {
        if src.is_ptr[i] && src_slots[i] != 0 {
            let child_old = src_slots[i] as usize as *mut RcHeader;
            let child_new = unsafe { deepcopy_inner(child_old) };
            dst.slots_mut()[i] = child_new as usize as u64;
            dst.is_ptr[i] = true;
        } else {
            dst.slots_mut()[i] = src_slots[i];
            dst.is_ptr[i] = src.is_ptr[i];
        }
    }
    dst_ptr as *mut RcHeader
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_new(len: i64) -> *mut SciTuple {
    let n = len.max(0) as usize;
    SciTuple::new_boxed(vec![0u64; n], vec![false; n])
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_i64(t: *mut SciTuple, idx: i64, val: i64) {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return;
    }
    let tup = unsafe { &mut *t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return;
    }
    let i = idx as usize;
    if tup.is_ptr[i] {
        let old = tup.slots()[i] as usize as *mut u8;
        tup.is_ptr[i] = false;
        sci_release(old);
    }
    tup.slots_mut()[i] = val as u64;
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_i64(t: *mut SciTuple, idx: i64) -> i64 {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return 0;
    }
    let tup = unsafe { &*t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return 0;
    }
    tup.slots()[idx as usize] as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_f64(t: *mut SciTuple, idx: i64, val: f64) {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return;
    }
    let tup = unsafe { &mut *t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return;
    }
    let i = idx as usize;
    if tup.is_ptr[i] {
        let old = tup.slots()[i] as usize as *mut u8;
        tup.is_ptr[i] = false;
        sci_release(old);
    }
    tup.slots_mut()[i] = val.to_bits();
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_f64(t: *mut SciTuple, idx: i64) -> f64 {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return 0.0;
    }
    let tup = unsafe { &*t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return 0.0;
    }
    f64::from_bits(tup.slots()[idx as usize])
}

/// Stores an RC-managed pointer in slot `idx`, retaining the new value and releasing any previous one.
#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_ptr(t: *mut SciTuple, idx: i64, val: *mut u8) {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return;
    }
    let tup = unsafe { &mut *t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return;
    }
    let i = idx as usize;
    sci_retain(val);
    if tup.is_ptr[i] {
        let old = tup.slots()[i] as usize as *mut u8;
        sci_release(old);
    }
    tup.slots_mut()[i] = val as usize as u64;
    tup.is_ptr[i] = true;
}

/// Reads an RC-managed pointer from slot `idx`, returning a newly retained (+1 owned) reference.
#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_ptr(t: *mut SciTuple, idx: i64) -> *mut u8 {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return std::ptr::null_mut();
    }
    let tup = unsafe { &*t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return std::ptr::null_mut();
    }
    let ptr = tup.slots()[idx as usize] as usize as *mut u8;
    sci_retain(ptr);
    ptr
}

/// Stores a non-RC raw pointer (e.g. function pointer or unmanaged extern handle) in slot `idx`.
#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_raw_ptr(t: *mut SciTuple, idx: i64, val: *mut u8) {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return;
    }
    let tup = unsafe { &mut *t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return;
    }
    let i = idx as usize;
    if tup.is_ptr[i] {
        let old = tup.slots()[i] as usize as *mut u8;
        tup.is_ptr[i] = false;
        sci_release(old);
    }
    tup.slots_mut()[i] = val as usize as u64;
}

/// Reads a non-RC raw pointer from slot `idx` without touching reference counts.
#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_raw_ptr(t: *mut SciTuple, idx: i64) -> *mut u8 {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return std::ptr::null_mut();
    }
    let tup = unsafe { &*t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return std::ptr::null_mut();
    }
    tup.slots()[idx as usize] as usize as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_set_bool(t: *mut SciTuple, idx: i64, val: i8) {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return;
    }
    let tup = unsafe { &mut *t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return;
    }
    let i = idx as usize;
    if tup.is_ptr[i] {
        let old = tup.slots()[i] as usize as *mut u8;
        tup.is_ptr[i] = false;
        sci_release(old);
    }
    tup.slots_mut()[i] = u64::from(val != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_tuple_get_bool(t: *mut SciTuple, idx: i64) -> i8 {
    if t.is_null() {
        sci_runtime_error("null tuple/struct pointer");
        return 0;
    }
    let tup = unsafe { &*t };
    if idx < 0 || (idx as usize) >= tup.len {
        sci_runtime_error(&format!("tuple index {idx} out of bounds for length {}", tup.len));
        return 0;
    }
    i8::from(tup.slots()[idx as usize] != 0)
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

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_mat(ptr: *mut SciMat) {
    if ptr.is_null() {
        print!("[]");
        return;
    }
    let m = unsafe { &*ptr };
    print!("[");
    for r in 0..m.rows {
        if r > 0 {
            print!("; ");
        }
        for c in 0..m.cols {
            if c > 0 {
                print!(", ");
            }
            print!("{:.4}", m.get(r, c));
        }
    }
    print!("]");
}

// ============================================================================
// Crash-Proof Runtime Error Handling (JIT Capture / AOT Clean Exit / Unit Panic)
// ============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum RuntimeTrapMode {
    /// Direct Rust unit tests calling runtime C-ABI functions directly.
    Panic,
    /// JIT / REPL / `sciscript test`: records the first error message without unwinding or crashing.
    Capture,
    /// Standalone AOT executable: prints a readable error to stderr and exits cleanly with code 1.
    Exit,
}

thread_local! {
    static RUNTIME_TRAP_MODE: Cell<RuntimeTrapMode> = const { Cell::new(RuntimeTrapMode::Panic) };
    static RUNTIME_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Enable capturing runtime errors (bounds checks, shape mismatches, div-by-zero, assertions)
/// on the current thread instead of unwinding through JIT frames or crashing.
pub fn begin_runtime_capture() {
    RUNTIME_TRAP_MODE.with(|m| m.set(RuntimeTrapMode::Capture));
    RUNTIME_ERROR.with(|f| *f.borrow_mut() = None);
}

/// Disable runtime error capture and return the first captured error message, if any.
pub fn end_runtime_capture() -> Option<String> {
    RUNTIME_TRAP_MODE.with(|m| m.set(RuntimeTrapMode::Panic));
    RUNTIME_ERROR.with(|f| f.borrow_mut().take())
}

/// Switch the current thread to AOT standalone-binary error mode (clean exit code 1, no crash/abort).
#[unsafe(no_mangle)]
pub extern "C" fn sci_rt_enter_aot_mode() {
    RUNTIME_TRAP_MODE.with(|m| m.set(RuntimeTrapMode::Exit));
    RUNTIME_ERROR.with(|f| *f.borrow_mut() = None);
}

/// Backwards-compatible alias for `begin_runtime_capture`.
pub fn begin_test_capture() {
    begin_runtime_capture();
}

/// Backwards-compatible alias for `end_runtime_capture`.
pub fn end_test_capture() -> Option<String> {
    end_runtime_capture()
}

/// Report a runtime error cleanly according to the current execution mode:
/// - In JIT (`Capture`): records the first error and returns so callers can return a safe fallback.
/// - In AOT (`Exit`): prints `runtime error: <msg>` to stderr and exits with code 1.
/// - In direct Rust unit tests (`Panic`): panics with `<msg>`.
pub fn sci_runtime_error(msg: &str) {
    let mode = RUNTIME_TRAP_MODE.with(|m| m.get());
    match mode {
        RuntimeTrapMode::Capture => {
            RUNTIME_ERROR.with(|f| {
                let mut slot = f.borrow_mut();
                if slot.is_none() {
                    *slot = Some(msg.to_string());
                }
            });
        }
        RuntimeTrapMode::Exit => {
            eprintln!("runtime error: {msg}");
            std::process::exit(1);
        }
        RuntimeTrapMode::Panic => {
            panic!("{msg}");
        }
    }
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
        sci_runtime_error(&full);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_panic(msg: *mut SciStr) {
    let text = if msg.is_null() {
        "explicit panic"
    } else {
        unsafe { (&*msg).as_str() }
    };
    if text.is_empty() {
        sci_runtime_error("explicit panic");
    } else {
        sci_runtime_error(text);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_panic_static(msg_ptr: *const u8, msg_len: usize) {
    let msg = unsafe { str_from_raw(msg_ptr, msg_len) };
    if msg.is_empty() {
        sci_runtime_error("explicit panic");
    } else {
        sci_runtime_error(msg);
    }
}

/// Safe signed 64-bit integer division (never triggers hardware SIGFPE/SIGILL trap).
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_idiv(a: i64, b: i64) -> i64 {
    if b == 0 {
        sci_runtime_error("integer division by zero");
        return 0;
    }
    if a == i64::MIN && b == -1 {
        sci_runtime_error("integer division overflow (`i64::MIN / -1`)");
        return 0;
    }
    a / b
}

/// Safe signed 64-bit integer remainder (never triggers hardware SIGFPE/SIGILL trap).
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_irem(a: i64, b: i64) -> i64 {
    if b == 0 {
        sci_runtime_error("integer remainder by zero");
        return 0;
    }
    if a == i64::MIN && b == -1 {
        return 0;
    }
    a % b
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
#[unsafe(no_mangle)] pub extern "C" fn sci_hypot(x: f64, y: f64) -> f64 { x.hypot(y) }
#[unsafe(no_mangle)] pub extern "C" fn sci_atan2(y: f64, x: f64) -> f64 { y.atan2(x) }
#[unsafe(no_mangle)] pub extern "C" fn sci_cbrt(x: f64) -> f64 { x.cbrt() }
#[unsafe(no_mangle)]
pub extern "C" fn sci_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn sci_clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if lo > hi {
        sci_runtime_error("clamp bounds invalid: lo > hi");
        return x;
    }
    x.clamp(lo, hi)
}
#[unsafe(no_mangle)]
pub extern "C" fn sci_clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
    if lo > hi {
        sci_runtime_error("clamp bounds invalid: lo > hi");
        return x;
    }
    x.clamp(lo, hi)
}
#[unsafe(no_mangle)] pub extern "C" fn sci_min_f64(a: f64, b: f64) -> f64 { a.min(b) }
#[unsafe(no_mangle)] pub extern "C" fn sci_max_f64(a: f64, b: f64) -> f64 { a.max(b) }
#[unsafe(no_mangle)] pub extern "C" fn sci_min_i64(a: i64, b: i64) -> i64 { a.min(b) }
#[unsafe(no_mangle)] pub extern "C" fn sci_max_i64(a: i64, b: i64) -> i64 { a.max(b) }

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
// Core Vector & Matrix Container Primitives (Crash-Proof)
// ============================================================================

const MAX_ALLOC_ELEMS: usize = 64 * 1024 * 1024; // 512 MiB cap prevents OOM aborts

fn resolve_idx_checked(idx: i64, len: usize, label: &str) -> Option<usize> {
    let i = if idx < 0 { len as i64 + idx } else { idx };
    if i < 0 || (i as usize) >= len {
        sci_runtime_error(&format!(
            "index {idx} out of bounds for {label} of length {len}"
        ));
        return None;
    }
    Some(i as usize)
}

fn checked_alloc_len(n: i64, label: &str) -> Option<usize> {
    if n < 0 {
        sci_runtime_error(&format!("negative {label} length {n}"));
        return None;
    }
    let u = n as usize;
    if u > MAX_ALLOC_ELEMS {
        sci_runtime_error(&format!("{label} length {u} exceeds maximum allocation limit"));
        return None;
    }
    Some(u)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_new(len: i64) -> *mut SciVec {
    let Some(n) = checked_alloc_len(len, "vector") else {
        return SciVec::from_vec(Vec::new());
    };
    SciVec::from_vec(vec![0.0; n])
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_ones(len: i64) -> *mut SciVec {
    let Some(n) = checked_alloc_len(len, "vector") else {
        return SciVec::from_vec(Vec::new());
    };
    SciVec::from_vec(vec![1.0; n])
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_linspace(start: f64, stop: f64, n: i64) -> *mut SciVec {
    if n <= 0 {
        return SciVec::from_vec(Vec::new());
    }
    let n = (n as usize).min(MAX_ALLOC_ELEMS);
    if n == 1 {
        return SciVec::from_vec(vec![start]);
    }
    let step = (stop - start) / ((n - 1) as f64);
    let data = (0..n).map(|i| start + step * (i as f64)).collect();
    SciVec::from_vec(data)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_len(v: *mut SciVec) -> i64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `len`");
        return 0;
    }
    unsafe { (*v).as_slice().len() as i64 }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_get(v: *mut SciVec, idx: i64) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in index read");
        return 0.0;
    }
    let s = unsafe { (*v).as_slice() };
    let Some(i) = resolve_idx_checked(idx, s.len(), "vector") else {
        return 0.0;
    };
    s[i]
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_oob_error(idx: i64, len: i64, kind: i64) {
    let label = match kind {
        0 => "vector",
        1 => "matrix row",
        2 => "matrix column",
        _ => "tuple/struct",
    };
    sci_runtime_error(&format!("index {idx} out of bounds for {label} of length {len}"));
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_null_ptr_error(kind: i64) {
    let label = match kind {
        0 => "null vector pointer",
        1 => "null matrix pointer",
        _ => "null tuple/struct pointer",
    };
    sci_runtime_error(label);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_shape_mismatch_error(lhs: i64, rhs: i64, kind: i64) {
    match kind {
        0 => sci_runtime_error(&format!("vector length mismatch: {lhs} vs {rhs}")),
        1 => sci_runtime_error(&format!("matrix row mismatch: {lhs} vs {rhs}")),
        2 => sci_runtime_error(&format!("matrix column mismatch: {lhs} vs {rhs}")),
        _ => sci_runtime_error(&format!("shape mismatch: {lhs} vs {rhs}")),
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_set(v: *mut SciVec, idx: i64, val: f64) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in index write");
        return;
    }
    let slice = unsafe { (*v).as_mut_slice() };
    let Some(i) = resolve_idx_checked(idx, slice.len(), "vector") else {
        return;
    };
    slice[i] = val;
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_push(v: *mut SciVec, val: f64) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `push`");
        return;
    }
    unsafe { (*v).push(val) };
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_copy(v: *mut SciVec) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `copy`");
        return SciVec::from_vec(Vec::new());
    }
    let src = unsafe { &*v };
    SciVec::from_vec(src.as_slice().to_vec())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_slice(
    v: *mut SciVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in slice");
        return SciVec::from_vec(Vec::new());
    }
    let s = unsafe { (*v).as_slice() };
    let len = s.len() as i64;
    let lo = if has_start != 0 {
        if start < 0 { len + start } else { start }
    } else {
        0
    };
    let mut hi = if has_end != 0 {
        if end < 0 { len + end } else { end }
    } else {
        len
    };
    if has_end != 0 && inclusive != 0 {
        hi += 1;
    }
    if lo < 0 || hi < 0 || lo > len || hi > len || lo > hi {
        sci_runtime_error(&format!(
            "slice bounds out of range for vector of length {len}"
        ));
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(s[lo as usize..hi as usize].to_vec())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_eq(a: *mut SciVec, b: *mut SciVec) -> i8 {
    if a.is_null() || b.is_null() {
        return i8::from(a.is_null() && b.is_null());
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    i8::from(sa == sb)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_cross(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null vector pointer in `cross`");
        return SciVec::from_vec(vec![0.0; 3]);
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if sa.len() != 3 || sb.len() != 3 {
        sci_runtime_error(&format!(
            "cross product requires 3-element vectors, found lengths {} and {}",
            sa.len(),
            sb.len()
        ));
        return SciVec::from_vec(vec![0.0; 3]);
    }
    SciVec::from_vec(vec![
        sa[1] * sb[2] - sa[2] * sb[1],
        sa[2] * sb[0] - sa[0] * sb[2],
        sa[0] * sb[1] - sa[1] * sb[0],
    ])
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_sum(a: *mut SciVec) -> f64 {
    if a.is_null() {
        sci_runtime_error("null vector pointer in `sum`");
        return 0.0;
    }
    unsafe { (*a).as_slice().iter().sum() }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_min(a: *mut SciVec) -> f64 {
    if a.is_null() {
        sci_runtime_error("null vector pointer in `min`");
        return 0.0;
    }
    unsafe {
        (*a).as_slice()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_max(a: *mut SciVec) -> f64 {
    if a.is_null() {
        sci_runtime_error("null vector pointer in `max`");
        return 0.0;
    }
    unsafe {
        (*a).as_slice()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_add(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null vector pointer in vector add");
        return SciVec::from_vec(Vec::new());
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if sa.len() != sb.len() {
        sci_runtime_error(&format!(
            "vector add length mismatch: {} vs {}",
            sa.len(),
            sb.len()
        ));
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(sa.iter().zip(sb).map(|(x, y)| x + y).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_sub(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null vector pointer in vector sub");
        return SciVec::from_vec(Vec::new());
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if sa.len() != sb.len() {
        sci_runtime_error(&format!(
            "vector sub length mismatch: {} vs {}",
            sa.len(),
            sb.len()
        ));
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(sa.iter().zip(sb).map(|(x, y)| x - y).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_mul(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null vector pointer in vector mul");
        return SciVec::from_vec(Vec::new());
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if sa.len() != sb.len() {
        sci_runtime_error(&format!(
            "vector mul length mismatch: {} vs {}",
            sa.len(),
            sb.len()
        ));
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(sa.iter().zip(sb).map(|(x, y)| x * y).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_div(a: *mut SciVec, b: *mut SciVec) -> *mut SciVec {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null vector pointer in vector div");
        return SciVec::from_vec(Vec::new());
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if sa.len() != sb.len() {
        sci_runtime_error(&format!(
            "vector div length mismatch: {} vs {}",
            sa.len(),
            sb.len()
        ));
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(sa.iter().zip(sb).map(|(x, y)| x / y).collect())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_scale(v: *mut SciVec, s: f64) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in vector scale");
        return SciVec::from_vec(Vec::new());
    }
    let sv = unsafe { (*v).as_slice() };
    SciVec::from_vec(sv.iter().map(|x| x * s).collect())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_add_scalar(v: *mut SciVec, s: f64) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in vector add_scalar");
        return SciVec::from_vec(Vec::new());
    }
    let sv = unsafe { (*v).as_slice() };
    SciVec::from_vec(sv.iter().map(|x| x + s).collect())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_pow_scalar(v: *mut SciVec, p: f64) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in vector pow_scalar");
        return SciVec::from_vec(Vec::new());
    }
    let sv = unsafe { (*v).as_slice() };
    SciVec::from_vec(sv.iter().map(|x| x.powf(p)).collect())
}

fn map_unary_slice(sv: &[f64], op: i64) -> Vec<f64> {
    match op {
        0 => sv.iter().map(|x| x.sin()).collect(),
        1 => sv.iter().map(|x| x.cos()).collect(),
        2 => sv.iter().map(|x| x.tan()).collect(),
        3 => sv.iter().map(|x| x.exp()).collect(),
        4 => sv.iter().map(|x| x.ln()).collect(),
        5 => sv.iter().map(|x| x.sqrt()).collect(),
        6 => sv.iter().map(|x| x.abs()).collect(),
        7 => sv.iter().map(|x| x.log10()).collect(),
        8 => sv.iter().map(|x| x.cbrt()).collect(),
        9 => sv.iter().map(|x| sci_sign(*x)).collect(),
        _ => sv.to_vec(),
    }
}

/// Broadcasted unary math function on vector:
/// 0=sin, 1=cos, 2=tan, 3=exp, 4=ln, 5=sqrt, 6=abs, 7=log10
#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_map_unary(v: *mut SciVec, op: i64) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in unary map");
        return SciVec::from_vec(Vec::new());
    }
    let sv = unsafe { (*v).as_slice() };
    SciVec::from_vec(map_unary_slice(sv, op))
}

fn checked_mat_dims(rows: i64, cols: i64) -> Option<(usize, usize, usize)> {
    if rows < 0 || cols < 0 {
        sci_runtime_error(&format!("negative matrix dimensions ({rows}, {cols})"));
        return None;
    }
    let r = rows as usize;
    let c = cols as usize;
    let total = match r.checked_mul(c) {
        Some(t) if t <= MAX_ALLOC_ELEMS => t,
        _ => {
            sci_runtime_error(&format!(
                "matrix dimensions ({r}, {c}) exceed maximum allocation limit"
            ));
            return None;
        }
    };
    Some((r, c, total))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_new(rows: i64, cols: i64) -> *mut SciMat {
    let Some((r, c, total)) = checked_mat_dims(rows, cols) else {
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    SciMat::from_col_major(r, c, vec![0.0; total])
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_ones(rows: i64, cols: i64) -> *mut SciMat {
    let Some((r, c, total)) = checked_mat_dims(rows, cols) else {
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    SciMat::from_col_major(r, c, vec![1.0; total])
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_shape(m: *mut SciMat) -> *mut SciTuple {
    let t = sci_tuple_new(2);
    if m.is_null() {
        sci_runtime_error("null matrix pointer in `shape`");
        return t;
    }
    let mat = unsafe { &*m };
    sci_tuple_set_i64(t, 0, mat.rows as i64);
    sci_tuple_set_i64(t, 1, mat.cols as i64);
    t
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_get(m: *mut SciMat, r: i64, c: i64) -> f64 {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in index read");
        return 0.0;
    }
    let mat = unsafe { &*m };
    let Some(ri) = resolve_idx_checked(r, mat.rows, "matrix row") else {
        return 0.0;
    };
    let Some(ci) = resolve_idx_checked(c, mat.cols, "matrix column") else {
        return 0.0;
    };
    mat.get(ri, ci)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_set(m: *mut SciMat, r: i64, c: i64, val: f64) {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in index write");
        return;
    }
    let mat = unsafe { &mut *m };
    let Some(ri) = resolve_idx_checked(r, mat.rows, "matrix row") else {
        return;
    };
    let Some(ci) = resolve_idx_checked(c, mat.cols, "matrix column") else {
        return;
    };
    let rows = mat.rows;
    mat.as_mut_slice()[ci * rows + ri] = val;
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_row(m: *mut SciMat, r: i64) -> *mut SciVec {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in row slice");
        return SciVec::from_vec(Vec::new());
    }
    let mat = unsafe { &*m };
    let Some(ri) = resolve_idx_checked(r, mat.rows, "matrix row") else {
        return SciVec::from_vec(Vec::new());
    };
    let out: Vec<f64> = (0..mat.cols).map(|c| mat.get(ri, c)).collect();
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_col(m: *mut SciMat, c: i64) -> *mut SciVec {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in column slice");
        return SciVec::from_vec(Vec::new());
    }
    let mat = unsafe { &*m };
    let Some(ci) = resolve_idx_checked(c, mat.cols, "matrix column") else {
        return SciVec::from_vec(Vec::new());
    };
    let start = ci * mat.rows;
    SciVec::from_vec(mat.as_slice()[start..start + mat.rows].to_vec())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_copy(m: *mut SciMat) -> *mut SciMat {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in `copy`");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let mat = unsafe { &*m };
    SciMat::from_col_major(mat.rows, mat.cols, mat.as_slice().to_vec())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_eq(a: *mut SciMat, b: *mut SciMat) -> i8 {
    if a.is_null() || b.is_null() {
        return i8::from(a.is_null() && b.is_null());
    }
    let (ma, mb) = unsafe { (&*a, &*b) };
    i8::from(ma.rows == mb.rows && ma.cols == mb.cols && ma.as_slice() == mb.as_slice())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_add(a: *mut SciMat, b: *mut SciMat) -> *mut SciMat {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null matrix pointer in matrix add");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let (ma, mb) = unsafe { (&*a, &*b) };
    if ma.rows != mb.rows || ma.cols != mb.cols {
        sci_runtime_error(&format!(
            "matrix add shape mismatch: ({}, {}) vs ({}, {})",
            ma.rows, ma.cols, mb.rows, mb.cols
        ));
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let out = ma.as_slice().iter().zip(mb.as_slice()).map(|(x, y)| x + y).collect();
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_sub(a: *mut SciMat, b: *mut SciMat) -> *mut SciMat {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null matrix pointer in matrix sub");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let (ma, mb) = unsafe { (&*a, &*b) };
    if ma.rows != mb.rows || ma.cols != mb.cols {
        sci_runtime_error(&format!(
            "matrix sub shape mismatch: ({}, {}) vs ({}, {})",
            ma.rows, ma.cols, mb.rows, mb.cols
        ));
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let out = ma.as_slice().iter().zip(mb.as_slice()).map(|(x, y)| x - y).collect();
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_mul_elem(a: *mut SciMat, b: *mut SciMat) -> *mut SciMat {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null matrix pointer in matrix elementwise mul");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let (ma, mb) = unsafe { (&*a, &*b) };
    if ma.rows != mb.rows || ma.cols != mb.cols {
        sci_runtime_error(&format!(
            "matrix elementwise mul shape mismatch: ({}, {}) vs ({}, {})",
            ma.rows, ma.cols, mb.rows, mb.cols
        ));
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let out = ma.as_slice().iter().zip(mb.as_slice()).map(|(x, y)| x * y).collect();
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_div_elem(a: *mut SciMat, b: *mut SciMat) -> *mut SciMat {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null matrix pointer in matrix elementwise div");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let (ma, mb) = unsafe { (&*a, &*b) };
    if ma.rows != mb.rows || ma.cols != mb.cols {
        sci_runtime_error(&format!(
            "matrix elementwise div shape mismatch: ({}, {}) vs ({}, {})",
            ma.rows, ma.cols, mb.rows, mb.cols
        ));
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let out = ma.as_slice().iter().zip(mb.as_slice()).map(|(x, y)| x / y).collect();
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_scale(m: *mut SciMat, s: f64) -> *mut SciMat {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in matrix scale");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let mat = unsafe { &*m };
    let out = mat.as_slice().iter().map(|x| x * s).collect();
    SciMat::from_col_major(mat.rows, mat.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_add_scalar(m: *mut SciMat, s: f64) -> *mut SciMat {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in matrix add_scalar");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let mat = unsafe { &*m };
    let out = mat.as_slice().iter().map(|x| x + s).collect();
    SciMat::from_col_major(mat.rows, mat.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_pow_scalar(m: *mut SciMat, p: f64) -> *mut SciMat {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in matrix pow_scalar");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let mat = unsafe { &*m };
    let out = mat.as_slice().iter().map(|x| x.powf(p)).collect();
    SciMat::from_col_major(mat.rows, mat.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_map_unary(m: *mut SciMat, op: i64) -> *mut SciMat {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in matrix unary map");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let mat = unsafe { &*m };
    SciMat::from_col_major(mat.rows, mat.cols, map_unary_slice(mat.as_slice(), op))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_sum(m: *mut SciMat) -> f64 {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in `sum`");
        return 0.0;
    }
    unsafe { (*m).as_slice().iter().sum() }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_min(m: *mut SciMat) -> f64 {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in `min`");
        return 0.0;
    }
    unsafe {
        (*m).as_slice()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_max(m: *mut SciMat) -> f64 {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in `max`");
        return 0.0;
    }
    unsafe {
        (*m).as_slice()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_norm(m: *mut SciMat) -> f64 {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in `norm`");
        return 0.0;
    }
    let s = unsafe { (*m).as_slice() };
    let mut scale = 0.0_f64;
    let mut sum_sq = 1.0_f64;
    for &x in s {
        let ax = x.abs();
        if ax.is_nan() {
            return f64::NAN;
        }
        if ax == 0.0 {
            continue;
        }
        if scale < ax {
            let r = scale / ax;
            sum_sq = 1.0 + sum_sq * r * r;
            scale = ax;
        } else {
            let r = ax / scale;
            sum_sq += r * r;
        }
    }
    if scale == 0.0 {
        0.0
    } else if scale.is_infinite() {
        f64::INFINITY
    } else {
        scale * sum_sq.sqrt()
    }
}

// ============================================================================
// Growable Vector Methods, Slicing, Gather/Scatter, Masking & Matrix Builders
// ============================================================================

#[inline]
fn apply_assign_op(cur: f64, rhs: f64, op: i64) -> f64 {
    match op {
        1 => cur + rhs,
        2 => cur - rhs,
        3 => cur * rhs,
        4 => cur / rhs,
        _ => rhs,
    }
}

#[inline]
fn apply_cmp_op(a: f64, b: f64, op: i64) -> f64 {
    let res = match op {
        0 => a == b,
        1 => a != b,
        2 => a < b,
        3 => a <= b,
        4 => a > b,
        5 => a >= b,
        _ => false,
    };
    if res { 1.0 } else { 0.0 }
}

fn resolve_range_checked(
    len: usize,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    label: &str,
) -> Option<(usize, usize)> {
    let len_i = len as i64;
    let lo = if has_start != 0 {
        if start < 0 { len_i + start } else { start }
    } else {
        0
    };
    let mut hi = if has_end != 0 {
        if end < 0 { len_i + end } else { end }
    } else {
        len_i
    };
    if has_end != 0 && inclusive != 0 {
        hi += 1;
    }
    if lo < 0 || hi < 0 || lo > len_i || hi > len_i || lo > hi {
        sci_runtime_error(&format!(
            "slice bounds out of range for {label} of length {len}"
        ));
        return None;
    }
    Some((lo as usize, hi as usize))
}

fn resolve_index_vec(idxs: *mut SciVec, bound: usize, label: &str) -> Option<Vec<usize>> {
    if idxs.is_null() {
        sci_runtime_error("null index vector pointer");
        return None;
    }
    let slice = unsafe { (*idxs).as_slice() };
    let mut out = Vec::with_capacity(slice.len());
    for &raw in slice {
        let idx = raw as i64;
        let i = resolve_idx_checked(idx, bound, label)?;
        out.push(i);
    }
    Some(out)
}

fn resolve_mask_vec(mask: *mut SciVec, bound: usize, label: &str) -> Option<Vec<usize>> {
    if mask.is_null() {
        sci_runtime_error("null boolean mask pointer");
        return None;
    }
    let slice = unsafe { (*mask).as_slice() };
    if slice.len() != bound {
        sci_runtime_error(&format!(
            "boolean mask length {} does not match {label} length {bound}",
            slice.len()
        ));
        return None;
    }
    let mut out = Vec::new();
    for (i, &b) in slice.iter().enumerate() {
        if b != 0.0 {
            out.push(i);
        }
    }
    Some(out)
}

/// Pops the last element from a numeric `SciVec`, returning an `Option<T>` (`SciTuple`: `[tag, payload]`).
/// `elem_kind`: `0 = float`, `1 = int`, `2 = bool`.
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_pop(v: *mut SciVec, elem_kind: i64) -> *mut SciTuple {
    let opt = sci_tuple_new(2);
    if v.is_null() {
        sci_runtime_error("null vector pointer in `pop`");
        return opt;
    }
    let popped = unsafe { (*v).with_vec(|vec| vec.pop()) };
    if let Some(val) = popped {
        sci_tuple_set_i64(opt, 0, 1);
        match elem_kind {
            1 => sci_tuple_set_i64(opt, 1, val as i64),
            2 => sci_tuple_set_bool(opt, 1, i8::from(val != 0.0)),
            _ => sci_tuple_set_f64(opt, 1, val),
        }
    } else {
        sci_tuple_set_i64(opt, 0, 0);
    }
    opt
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_extend(dst: *mut SciVec, src: *mut SciVec) {
    if dst.is_null() || src.is_null() {
        sci_runtime_error("null vector pointer in `extend`");
        return;
    }
    if dst == src {
        let items: Vec<f64> = unsafe { (*src).as_slice().to_vec() };
        unsafe {
            (*dst).with_vec(|vec| vec.extend_from_slice(&items));
        }
    } else {
        let items: &[f64] = unsafe { (*src).as_slice() };
        unsafe {
            (*dst).with_vec(|vec| vec.extend_from_slice(items));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_clear(v: *mut SciVec) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `clear`");
        return;
    }
    unsafe {
        (*v).with_vec(|vec| vec.clear());
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_insert(v: *mut SciVec, idx: i64, val: f64) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `insert`");
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let pos = if idx < 0 { len as i64 + idx } else { idx };
    if pos < 0 || (pos as usize) > len {
        sci_runtime_error(&format!(
            "insert index {idx} out of bounds for vector of length {len}"
        ));
        return;
    }
    unsafe {
        (*v).with_vec(|vec| vec.insert(pos as usize, val));
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_remove(v: *mut SciVec, idx: i64) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `remove`");
        return 0.0;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(pos) = resolve_idx_checked(idx, len, "vector") else {
        return 0.0;
    };
    unsafe { (*v).with_vec(|vec| vec.remove(pos)) }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_reverse(v: *mut SciVec) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `reverse`");
        return;
    }
    unsafe {
        (*v).as_mut_slice().reverse();
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_concat(vecs: *mut SciObjVec) -> *mut SciVec {
    if vecs.is_null() {
        sci_runtime_error("null vector list in `concat`");
        return SciVec::from_vec(Vec::new());
    }
    let list = unsafe { &*vecs };
    let mut total = 0usize;
    for &p in list.as_slice() {
        if !p.is_null() {
            total += unsafe { (*(p as *const SciVec)).as_slice().len() };
        }
    }
    let mut out = Vec::with_capacity(total);
    for &p in list.as_slice() {
        if !p.is_null() {
            out.extend_from_slice(unsafe { (*(p as *const SciVec)).as_slice() });
        }
    }
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_gather(v: *mut SciVec, idxs: *mut SciVec) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in index gather");
        return SciVec::from_vec(Vec::new());
    }
    let s = unsafe { (*v).as_slice() };
    let Some(indices) = resolve_index_vec(idxs, s.len(), "vector") else {
        return SciVec::from_vec(Vec::new());
    };
    let out: Vec<f64> = indices.into_iter().map(|i| s[i]).collect();
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_mask_get(v: *mut SciVec, mask: *mut SciVec) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in mask read");
        return SciVec::from_vec(Vec::new());
    }
    let s = unsafe { (*v).as_slice() };
    let Some(indices) = resolve_mask_vec(mask, s.len(), "vector") else {
        return SciVec::from_vec(Vec::new());
    };
    let out: Vec<f64> = indices.into_iter().map(|i| s[i]).collect();
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_slice_set(
    v: *mut SciVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    rhs: *mut SciVec,
    op: i64,
) {
    if v.is_null() || rhs.is_null() {
        sci_runtime_error("null vector pointer in slice assignment");
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some((lo, hi)) = resolve_range_checked(len, start, has_start, end, has_end, inclusive, "vector") else {
        return;
    };
    let rhs_owned: Option<Vec<f64>> = if v == rhs {
        Some(unsafe { (*rhs).as_slice().to_vec() })
    } else {
        None
    };
    let rhs_data: &[f64] = match &rhs_owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*rhs).as_slice() },
    };
    if rhs_data.len() != hi - lo {
        sci_runtime_error(&format!(
            "slice assignment length mismatch: target slice has length {}, RHS has length {}",
            hi - lo,
            rhs_data.len()
        ));
        return;
    }
    let dst = unsafe { (*v).as_mut_slice() };
    if op == 0 {
        dst[lo..hi].copy_from_slice(rhs_data);
    } else {
        for (d, &rv) in dst[lo..hi].iter_mut().zip(rhs_data.iter()) {
            *d = apply_assign_op(*d, rv, op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_slice_set_scalar(
    v: *mut SciVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    val: f64,
    op: i64,
) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in scalar slice assignment");
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some((lo, hi)) = resolve_range_checked(len, start, has_start, end, has_end, inclusive, "vector") else {
        return;
    };
    let dst = unsafe { (*v).as_mut_slice() };
    for i in lo..hi {
        dst[i] = apply_assign_op(dst[i], val, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_scatter(
    v: *mut SciVec,
    idxs: *mut SciVec,
    rhs: *mut SciVec,
    op: i64,
) {
    if v.is_null() || rhs.is_null() {
        sci_runtime_error("null vector pointer in indexed assignment");
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(indices) = resolve_index_vec(idxs, len, "vector") else {
        return;
    };
    let rhs_owned: Option<Vec<f64>> = if v == rhs {
        Some(unsafe { (*rhs).as_slice().to_vec() })
    } else {
        None
    };
    let rhs_data: &[f64] = match &rhs_owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*rhs).as_slice() },
    };
    if rhs_data.len() != indices.len() {
        sci_runtime_error(&format!(
            "indexed assignment length mismatch: {} indices vs {} values",
            indices.len(),
            rhs_data.len()
        ));
        return;
    }
    let dst = unsafe { (*v).as_mut_slice() };
    for (idx, &rv) in indices.into_iter().zip(rhs_data.iter()) {
        dst[idx] = apply_assign_op(dst[idx], rv, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_scatter_scalar(
    v: *mut SciVec,
    idxs: *mut SciVec,
    val: f64,
    op: i64,
) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in scalar indexed assignment");
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(indices) = resolve_index_vec(idxs, len, "vector") else {
        return;
    };
    let dst = unsafe { (*v).as_mut_slice() };
    for idx in indices {
        dst[idx] = apply_assign_op(dst[idx], val, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_mask_set(
    v: *mut SciVec,
    mask: *mut SciVec,
    rhs: *mut SciVec,
    op: i64,
) {
    if v.is_null() || rhs.is_null() {
        sci_runtime_error("null vector pointer in mask assignment");
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(indices) = resolve_mask_vec(mask, len, "vector") else {
        return;
    };
    let rhs_owned: Option<Vec<f64>> = if v == rhs {
        Some(unsafe { (*rhs).as_slice().to_vec() })
    } else {
        None
    };
    let rhs_data: &[f64] = match &rhs_owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*rhs).as_slice() },
    };
    if rhs_data.len() != indices.len() {
        sci_runtime_error(&format!(
            "mask assignment length mismatch: {} selected elements vs {} values",
            indices.len(),
            rhs_data.len()
        ));
        return;
    }
    let dst = unsafe { (*v).as_mut_slice() };
    for (idx, &rv) in indices.into_iter().zip(rhs_data.iter()) {
        dst[idx] = apply_assign_op(dst[idx], rv, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_mask_set_scalar(
    v: *mut SciVec,
    mask: *mut SciVec,
    val: f64,
    op: i64,
) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in scalar mask assignment");
        return;
    }
    let len = unsafe { (*v).as_slice().len() };
    let Some(indices) = resolve_mask_vec(mask, len, "vector") else {
        return;
    };
    let dst = unsafe { (*v).as_mut_slice() };
    for idx in indices {
        dst[idx] = apply_assign_op(dst[idx], val, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_cmp(a: *mut SciVec, b: *mut SciVec, op: i64) -> *mut SciVec {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null vector pointer in elementwise comparison");
        return SciVec::from_vec(Vec::new());
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if sa.len() != sb.len() {
        sci_runtime_error(&format!(
            "vector comparison length mismatch: {} vs {}",
            sa.len(),
            sb.len()
        ));
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(
        sa.iter()
            .zip(sb.iter())
            .map(|(&x, &y)| apply_cmp_op(x, y, op))
            .collect(),
    )
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_cmp_scalar(a: *mut SciVec, s: f64, op: i64) -> *mut SciVec {
    if a.is_null() {
        sci_runtime_error("null vector pointer in elementwise comparison");
        return SciVec::from_vec(Vec::new());
    }
    let sa = unsafe { (*a).as_slice() };
    SciVec::from_vec(sa.iter().map(|&x| apply_cmp_op(x, s, op)).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_cmp_scalar_lhs(s: f64, a: *mut SciVec, op: i64) -> *mut SciVec {
    if a.is_null() {
        sci_runtime_error("null vector pointer in elementwise comparison");
        return SciVec::from_vec(Vec::new());
    }
    let sa = unsafe { (*a).as_slice() };
    SciVec::from_vec(sa.iter().map(|&x| apply_cmp_op(s, x, op)).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_cmp(a: *mut SciMat, b: *mut SciMat, op: i64) -> *mut SciMat {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null matrix pointer in elementwise comparison");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let (ma, mb) = unsafe { (&*a, &*b) };
    if ma.rows != mb.rows || ma.cols != mb.cols {
        sci_runtime_error(&format!(
            "matrix comparison shape mismatch: ({}, {}) vs ({}, {})",
            ma.rows, ma.cols, mb.rows, mb.cols
        ));
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let out = ma
        .as_slice()
        .iter()
        .zip(mb.as_slice().iter())
        .map(|(&x, &y)| apply_cmp_op(x, y, op))
        .collect();
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_cmp_scalar(a: *mut SciMat, s: f64, op: i64) -> *mut SciMat {
    if a.is_null() {
        sci_runtime_error("null matrix pointer in elementwise comparison");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let ma = unsafe { &*a };
    let out = ma.as_slice().iter().map(|&x| apply_cmp_op(x, s, op)).collect();
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_cmp_scalar_lhs(s: f64, a: *mut SciMat, op: i64) -> *mut SciMat {
    if a.is_null() {
        sci_runtime_error("null matrix pointer in elementwise comparison");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let ma = unsafe { &*a };
    let out = ma.as_slice().iter().map(|&x| apply_cmp_op(s, x, op)).collect();
    SciMat::from_col_major(ma.rows, ma.cols, out)
}

/// Converts a slice range into an explicit index vector (used when combining range + index/mask axes).
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_range_indices(
    len: i64,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
) -> *mut SciVec {
    let n = len.max(0) as usize;
    let Some((lo, hi)) = resolve_range_checked(n, start, has_start, end, has_end, inclusive, "matrix axis") else {
        return SciVec::from_vec(Vec::new());
    };
    SciVec::from_vec((lo..hi).map(|i| i as f64).collect())
}

/// Converts a boolean mask into an explicit index vector of true positions.
#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mask_to_indices(mask: *mut SciVec, expected_len: i64) -> *mut SciVec {
    let n = expected_len.max(0) as usize;
    let Some(indices) = resolve_mask_vec(mask, n, "matrix axis") else {
        return SciVec::from_vec(Vec::new());
    };
    SciVec::from_vec(indices.into_iter().map(|i| i as f64).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_submat_range(
    m: *mut SciMat,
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
    if m.is_null() {
        sci_runtime_error("null matrix pointer in submatrix slice");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let mat = unsafe { &*m };
    let Some((rlo, rhi)) = resolve_range_checked(mat.rows, r0, has_r0, r1, has_r1, r_inc, "matrix row") else {
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    let Some((clo, chi)) = resolve_range_checked(mat.cols, c0, has_c0, c1, has_c1, c_inc, "matrix column") else {
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    let nr = rhi - rlo;
    let nc = chi - clo;
    let mut out = vec![0.0; nr * nc];
    let src = mat.as_slice();
    for c in 0..nc {
        let src_off = (clo + c) * mat.rows + rlo;
        let dst_off = c * nr;
        out[dst_off..dst_off + nr].copy_from_slice(&src[src_off..src_off + nr]);
    }
    SciMat::from_col_major(nr, nc, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_row_range(
    m: *mut SciMat,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
) -> *mut SciVec {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in row slice");
        return SciVec::from_vec(Vec::new());
    }
    let mat = unsafe { &*m };
    let Some(ri) = resolve_idx_checked(row, mat.rows, "matrix row") else {
        return SciVec::from_vec(Vec::new());
    };
    let Some((clo, chi)) = resolve_range_checked(mat.cols, c0, has_c0, c1, has_c1, c_inc, "matrix column") else {
        return SciVec::from_vec(Vec::new());
    };
    let out: Vec<f64> = (clo..chi).map(|c| mat.get(ri, c)).collect();
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_col_range(
    m: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
) -> *mut SciVec {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in column slice");
        return SciVec::from_vec(Vec::new());
    }
    let mat = unsafe { &*m };
    let Some((rlo, rhi)) = resolve_range_checked(mat.rows, r0, has_r0, r1, has_r1, r_inc, "matrix row") else {
        return SciVec::from_vec(Vec::new());
    };
    let Some(ci) = resolve_idx_checked(col, mat.cols, "matrix column") else {
        return SciVec::from_vec(Vec::new());
    };
    let col_off = ci * mat.rows;
    let out = mat.as_slice()[col_off + rlo..col_off + rhi].to_vec();
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_submat_range_set(
    m: *mut SciMat,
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
    op: i64,
) {
    if m.is_null() || rhs.is_null() {
        sci_runtime_error("null matrix pointer in submatrix assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some((rlo, rhi)) = resolve_range_checked(mrows, r0, has_r0, r1, has_r1, r_inc, "matrix row") else {
        return;
    };
    let Some((clo, chi)) = resolve_range_checked(mcols, c0, has_c0, c1, has_c1, c_inc, "matrix column") else {
        return;
    };
    let nr = rhi - rlo;
    let nc = chi - clo;
    let (rrows, rcols) = unsafe { ((*rhs).rows, (*rhs).cols) };
    if rrows != nr || rcols != nc {
        sci_runtime_error(&format!(
            "submatrix assignment shape mismatch: target ({nr}, {nc}) vs RHS ({rrows}, {rcols})"
        ));
        return;
    }
    let rhs_owned: Option<Vec<f64>> = if m == rhs {
        Some(unsafe { (*rhs).as_slice().to_vec() })
    } else {
        None
    };
    let rdata: &[f64] = match &rhs_owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*rhs).as_slice() },
    };
    let dst = unsafe { (*m).as_mut_slice() };
    if op == 0 {
        for c in 0..nc {
            let dst_off = (clo + c) * mrows + rlo;
            let src_off = c * nr;
            dst[dst_off..dst_off + nr].copy_from_slice(&rdata[src_off..src_off + nr]);
        }
    } else {
        for c in 0..nc {
            let dst_off = (clo + c) * mrows + rlo;
            let src_off = c * nr;
            for (d, &rv) in dst[dst_off..dst_off + nr]
                .iter_mut()
                .zip(&rdata[src_off..src_off + nr])
            {
                *d = apply_assign_op(*d, rv, op);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_submat_range_set_scalar(
    m: *mut SciMat,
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
    op: i64,
) {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in scalar submatrix assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some((rlo, rhi)) = resolve_range_checked(mrows, r0, has_r0, r1, has_r1, r_inc, "matrix row") else {
        return;
    };
    let Some((clo, chi)) = resolve_range_checked(mcols, c0, has_c0, c1, has_c1, c_inc, "matrix column") else {
        return;
    };
    let mat = unsafe { &mut *m };
    let dst = mat.as_mut_slice();
    for c in clo..chi {
        for r in rlo..rhi {
            let idx = c * mrows + r;
            dst[idx] = apply_assign_op(dst[idx], val, op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_row_range_set(
    m: *mut SciMat,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    rhs: *mut SciVec,
    op: i64,
) {
    if m.is_null() || rhs.is_null() {
        sci_runtime_error("null pointer in matrix row assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ri) = resolve_idx_checked(row, mrows, "matrix row") else {
        return;
    };
    let Some((clo, chi)) = resolve_range_checked(mcols, c0, has_c0, c1, has_c1, c_inc, "matrix column") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != chi - clo {
        sci_runtime_error(&format!(
            "matrix row assignment length mismatch: target {} vs RHS {}",
            chi - clo,
            rdata.len()
        ));
        return;
    }
    let dst = unsafe { (*m).as_mut_slice() };
    for (k, &rv) in rdata.iter().enumerate() {
        let idx = (clo + k) * mrows + ri;
        dst[idx] = apply_assign_op(dst[idx], rv, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_row_range_set_scalar(
    m: *mut SciMat,
    row: i64,
    c0: i64,
    has_c0: i8,
    c1: i64,
    has_c1: i8,
    c_inc: i8,
    val: f64,
    op: i64,
) {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in scalar row assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ri) = resolve_idx_checked(row, mrows, "matrix row") else {
        return;
    };
    let Some((clo, chi)) = resolve_range_checked(mcols, c0, has_c0, c1, has_c1, c_inc, "matrix column") else {
        return;
    };
    let dst = unsafe { (*m).as_mut_slice() };
    for c in clo..chi {
        let idx = c * mrows + ri;
        dst[idx] = apply_assign_op(dst[idx], val, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_col_range_set(
    m: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
    rhs: *mut SciVec,
    op: i64,
) {
    if m.is_null() || rhs.is_null() {
        sci_runtime_error("null pointer in matrix column assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some((rlo, rhi)) = resolve_range_checked(mrows, r0, has_r0, r1, has_r1, r_inc, "matrix row") else {
        return;
    };
    let Some(ci) = resolve_idx_checked(col, mcols, "matrix column") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != rhi - rlo {
        sci_runtime_error(&format!(
            "matrix column assignment length mismatch: target {} vs RHS {}",
            rhi - rlo,
            rdata.len()
        ));
        return;
    }
    let dst = unsafe { (*m).as_mut_slice() };
    let col_off = ci * mrows;
    if op == 0 {
        dst[col_off + rlo..col_off + rhi].copy_from_slice(rdata);
    } else {
        for (d, &rv) in dst[col_off + rlo..col_off + rhi].iter_mut().zip(rdata.iter()) {
            *d = apply_assign_op(*d, rv, op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_col_range_set_scalar(
    m: *mut SciMat,
    r0: i64,
    has_r0: i8,
    r1: i64,
    has_r1: i8,
    r_inc: i8,
    col: i64,
    val: f64,
    op: i64,
) {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in scalar column assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some((rlo, rhi)) = resolve_range_checked(mrows, r0, has_r0, r1, has_r1, r_inc, "matrix row") else {
        return;
    };
    let Some(ci) = resolve_idx_checked(col, mcols, "matrix column") else {
        return;
    };
    let dst = unsafe { (*m).as_mut_slice() };
    for r in rlo..rhi {
        let idx = ci * mrows + r;
        dst[idx] = apply_assign_op(dst[idx], val, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_gather(
    m: *mut SciMat,
    rows: *mut SciVec,
    cols: *mut SciVec,
) -> *mut SciMat {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in matrix gather");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let mat = unsafe { &*m };
    let Some(ridxs) = resolve_index_vec(rows, mat.rows, "matrix row") else {
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    let Some(cidxs) = resolve_index_vec(cols, mat.cols, "matrix column") else {
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    let nr = ridxs.len();
    let nc = cidxs.len();
    let mut out = vec![0.0; nr * nc];
    for (cj, &c) in cidxs.iter().enumerate() {
        for (ri, &r) in ridxs.iter().enumerate() {
            out[cj * nr + ri] = mat.get(r, c);
        }
    }
    SciMat::from_col_major(nr, nc, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_gather_row(
    m: *mut SciMat,
    row: i64,
    cols: *mut SciVec,
) -> *mut SciVec {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in row gather");
        return SciVec::from_vec(Vec::new());
    }
    let mat = unsafe { &*m };
    let Some(ri) = resolve_idx_checked(row, mat.rows, "matrix row") else {
        return SciVec::from_vec(Vec::new());
    };
    let Some(cidxs) = resolve_index_vec(cols, mat.cols, "matrix column") else {
        return SciVec::from_vec(Vec::new());
    };
    SciVec::from_vec(cidxs.into_iter().map(|c| mat.get(ri, c)).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_gather_col(
    m: *mut SciMat,
    rows: *mut SciVec,
    col: i64,
) -> *mut SciVec {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in column gather");
        return SciVec::from_vec(Vec::new());
    }
    let mat = unsafe { &*m };
    let Some(ridxs) = resolve_index_vec(rows, mat.rows, "matrix row") else {
        return SciVec::from_vec(Vec::new());
    };
    let Some(ci) = resolve_idx_checked(col, mat.cols, "matrix column") else {
        return SciVec::from_vec(Vec::new());
    };
    SciVec::from_vec(ridxs.into_iter().map(|r| mat.get(r, ci)).collect())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_scatter(
    m: *mut SciMat,
    rows: *mut SciVec,
    cols: *mut SciVec,
    rhs: *mut SciMat,
    op: i64,
) {
    if m.is_null() || rhs.is_null() {
        sci_runtime_error("null matrix pointer in matrix indexed assignment");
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
        sci_runtime_error(&format!(
            "matrix indexed assignment shape mismatch: target ({nr}, {nc}) vs RHS ({rrows}, {rcols})"
        ));
        return;
    }
    let rhs_owned: Option<Vec<f64>> = if m == rhs {
        Some(unsafe { (*rhs).as_slice().to_vec() })
    } else {
        None
    };
    let rdata: &[f64] = match &rhs_owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*rhs).as_slice() },
    };
    let dst = unsafe { (*m).as_mut_slice() };
    for (cj, &c) in cidxs.iter().enumerate() {
        let dst_col = c * mrows;
        let src_col = cj * nr;
        for (ri, &r) in ridxs.iter().enumerate() {
            let idx = dst_col + r;
            dst[idx] = apply_assign_op(dst[idx], rdata[src_col + ri], op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_scatter_scalar(
    m: *mut SciMat,
    rows: *mut SciVec,
    cols: *mut SciVec,
    val: f64,
    op: i64,
) {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in scalar matrix indexed assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ridxs) = resolve_index_vec(rows, mrows, "matrix row") else {
        return;
    };
    let Some(cidxs) = resolve_index_vec(cols, mcols, "matrix column") else {
        return;
    };
    let dst = unsafe { (*m).as_mut_slice() };
    for &c in &cidxs {
        for &r in &ridxs {
            let idx = c * mrows + r;
            dst[idx] = apply_assign_op(dst[idx], val, op);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_scatter_row(
    m: *mut SciMat,
    row: i64,
    cols: *mut SciVec,
    rhs: *mut SciVec,
    op: i64,
) {
    if m.is_null() || rhs.is_null() {
        sci_runtime_error("null pointer in matrix row indexed assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ri) = resolve_idx_checked(row, mrows, "matrix row") else {
        return;
    };
    let Some(cidxs) = resolve_index_vec(cols, mcols, "matrix column") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != cidxs.len() {
        sci_runtime_error(&format!(
            "matrix row indexed assignment length mismatch: {} vs {}",
            cidxs.len(),
            rdata.len()
        ));
        return;
    }
    let dst = unsafe { (*m).as_mut_slice() };
    for (c, &rv) in cidxs.into_iter().zip(rdata.iter()) {
        let idx = c * mrows + ri;
        dst[idx] = apply_assign_op(dst[idx], rv, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_scatter_row_scalar(
    m: *mut SciMat,
    row: i64,
    cols: *mut SciVec,
    val: f64,
    op: i64,
) {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in scalar row indexed assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ri) = resolve_idx_checked(row, mrows, "matrix row") else {
        return;
    };
    let Some(cidxs) = resolve_index_vec(cols, mcols, "matrix column") else {
        return;
    };
    let dst = unsafe { (*m).as_mut_slice() };
    for c in cidxs {
        let idx = c * mrows + ri;
        dst[idx] = apply_assign_op(dst[idx], val, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_scatter_col(
    m: *mut SciMat,
    rows: *mut SciVec,
    col: i64,
    rhs: *mut SciVec,
    op: i64,
) {
    if m.is_null() || rhs.is_null() {
        sci_runtime_error("null pointer in matrix column indexed assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ridxs) = resolve_index_vec(rows, mrows, "matrix row") else {
        return;
    };
    let Some(ci) = resolve_idx_checked(col, mcols, "matrix column") else {
        return;
    };
    let rdata = unsafe { (*rhs).as_slice() };
    if rdata.len() != ridxs.len() {
        sci_runtime_error(&format!(
            "matrix column indexed assignment length mismatch: {} vs {}",
            ridxs.len(),
            rdata.len()
        ));
        return;
    }
    let dst = unsafe { (*m).as_mut_slice() };
    for (r, &rv) in ridxs.into_iter().zip(rdata.iter()) {
        let idx = ci * mrows + r;
        dst[idx] = apply_assign_op(dst[idx], rv, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_scatter_col_scalar(
    m: *mut SciMat,
    rows: *mut SciVec,
    col: i64,
    val: f64,
    op: i64,
) {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in scalar column indexed assignment");
        return;
    }
    let (mrows, mcols) = unsafe { ((*m).rows, (*m).cols) };
    let Some(ridxs) = resolve_index_vec(rows, mrows, "matrix row") else {
        return;
    };
    let Some(ci) = resolve_idx_checked(col, mcols, "matrix column") else {
        return;
    };
    let dst = unsafe { (*m).as_mut_slice() };
    for r in ridxs {
        let idx = ci * mrows + r;
        dst[idx] = apply_assign_op(dst[idx], val, op);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_eye(n: i64) -> *mut SciMat {
    let Some((r, c, total)) = checked_mat_dims(n, n) else {
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    let mut data = vec![0.0; total];
    for i in 0..r {
        data[i * r + i] = 1.0;
    }
    SciMat::from_col_major(r, c, data)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_vec_outer(a: *mut SciVec, b: *mut SciVec) -> *mut SciMat {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null vector pointer in `outer`");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    let m = sa.len();
    let n = sb.len();
    let Some(total) = m.checked_mul(n).filter(|&t| t <= MAX_ALLOC_ELEMS) else {
        sci_runtime_error("outer product exceeds maximum allocation limit");
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    let mut out = vec![0.0; total];
    for (c, &bc) in sb.iter().enumerate() {
        for (r, &ar) in sa.iter().enumerate() {
            out[c * m + r] = ar * bc;
        }
    }
    SciMat::from_col_major(m, n, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_diag_from_vec(v: *mut SciVec) -> *mut SciMat {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `diag`");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let s = unsafe { (*v).as_slice() };
    let n = s.len();
    let Some(total) = n.checked_mul(n).filter(|&t| t <= MAX_ALLOC_ELEMS) else {
        sci_runtime_error("diag matrix exceeds maximum allocation limit");
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    let mut out = vec![0.0; total];
    for (i, &val) in s.iter().enumerate() {
        out[i * n + i] = val;
    }
    SciMat::from_col_major(n, n, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_diag_to_vec(m: *mut SciMat) -> *mut SciVec {
    if m.is_null() {
        sci_runtime_error("null matrix pointer in `diag`");
        return SciVec::from_vec(Vec::new());
    }
    let mat = unsafe { &*m };
    let n = mat.rows.min(mat.cols);
    let out: Vec<f64> = (0..n).map(|i| mat.get(i, i)).collect();
    SciVec::from_vec(out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_block_diag(blocks: *mut SciObjVec) -> *mut SciMat {
    if blocks.is_null() {
        sci_runtime_error("null block list in `block_diag`");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let list = unsafe { &*blocks };
    let mut total_rows = 0usize;
    let mut total_cols = 0usize;
    for &p in list.as_slice() {
        if p.is_null() {
            sci_runtime_error("null matrix element in `block_diag`");
            return SciMat::from_col_major(0, 0, Vec::new());
        }
        let blk = unsafe { &*(p as *const SciMat) };
        total_rows += blk.rows;
        total_cols += blk.cols;
    }
    let Some(total) = total_rows.checked_mul(total_cols).filter(|&t| t <= MAX_ALLOC_ELEMS) else {
        sci_runtime_error("block_diag exceeds maximum allocation limit");
        return SciMat::from_col_major(0, 0, Vec::new());
    };
    let mut out = vec![0.0; total];
    let mut r_off = 0usize;
    let mut c_off = 0usize;
    for &p in list.as_slice() {
        let blk = unsafe { &*(p as *const SciMat) };
        let bsrc = blk.as_slice();
        for c in 0..blk.cols {
            let dst_off = (c_off + c) * total_rows + r_off;
            let src_off = c * blk.rows;
            out[dst_off..dst_off + blk.rows].copy_from_slice(&bsrc[src_off..src_off + blk.rows]);
        }
        r_off += blk.rows;
        c_off += blk.cols;
    }
    SciMat::from_col_major(total_rows, total_cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_vstack(mats: *mut SciObjVec) -> *mut SciMat {
    if mats.is_null() {
        sci_runtime_error("null matrix list in `vstack`");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let list = unsafe { &*mats };
    let elems = list.as_slice();
    if elems.is_empty() {
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let first = unsafe { &*(elems[0] as *const SciMat) };
    let cols = first.cols;
    let mut total_rows = 0usize;
    for &p in elems {
        if p.is_null() {
            sci_runtime_error("null matrix element in `vstack`");
            return SciMat::from_col_major(0, 0, Vec::new());
        }
        let m = unsafe { &*(p as *const SciMat) };
        if m.cols != cols {
            sci_runtime_error(&format!(
                "vstack column mismatch: expected {cols} columns, found {}",
                m.cols
            ));
            return SciMat::from_col_major(0, 0, Vec::new());
        }
        total_rows += m.rows;
    }
    let mut out = vec![0.0; total_rows * cols];
    let mut r_off = 0usize;
    for &p in elems {
        let m = unsafe { &*(p as *const SciMat) };
        let msrc = m.as_slice();
        for c in 0..cols {
            let dst_off = c * total_rows + r_off;
            let src_off = c * m.rows;
            out[dst_off..dst_off + m.rows].copy_from_slice(&msrc[src_off..src_off + m.rows]);
        }
        r_off += m.rows;
    }
    SciMat::from_col_major(total_rows, cols, out)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_mat_hstack(mats: *mut SciObjVec) -> *mut SciMat {
    if mats.is_null() {
        sci_runtime_error("null matrix list in `hstack`");
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let list = unsafe { &*mats };
    let elems = list.as_slice();
    if elems.is_empty() {
        return SciMat::from_col_major(0, 0, Vec::new());
    }
    let first = unsafe { &*(elems[0] as *const SciMat) };
    let rows = first.rows;
    let mut total_cols = 0usize;
    for &p in elems {
        if p.is_null() {
            sci_runtime_error("null matrix element in `hstack`");
            return SciMat::from_col_major(0, 0, Vec::new());
        }
        let m = unsafe { &*(p as *const SciMat) };
        if m.rows != rows {
            sci_runtime_error(&format!(
                "hstack row mismatch: expected {rows} rows, found {}",
                m.rows
            ));
            return SciMat::from_col_major(0, 0, Vec::new());
        }
        total_cols += m.cols;
    }
    let mut out = vec![0.0; rows * total_cols];
    let mut c_off = 0usize;
    for &p in elems {
        let m = unsafe { &*(p as *const SciMat) };
        let msrc = m.as_slice();
        let dst_off = c_off * rows;
        out[dst_off..dst_off + msrc.len()].copy_from_slice(msrc);
        c_off += m.cols;
    }
    SciMat::from_col_major(rows, total_cols, out)
}

// ============================================================================
// Reference-Counted Pointer Vector (`SciObjVec`: Vec<str>, Vec<Struct>, Vec<Vec>, ...)
// ============================================================================

#[repr(C)]
pub struct SciObjVec {
    hdr: RcHeader,
    ptr: *mut *mut u8,
    len: usize,
    cap: usize,
    is_rc: bool,
}

impl Drop for SciObjVec {
    fn drop(&mut self) {
        if self.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
            }
        }
    }
}

unsafe extern "C" fn sci_obj_vec_drop(hdr: *mut RcHeader) {
    let v = unsafe { Box::from_raw(hdr as *mut SciObjVec) };
    if v.is_rc {
        for &p in v.as_slice() {
            sci_release(p);
        }
    }
}

unsafe extern "C" fn sci_obj_vec_copy_hdr(hdr: *mut RcHeader) -> *mut RcHeader {
    let src = unsafe { &*(hdr as *const SciObjVec) };
    let elems = src.as_slice();
    if src.is_rc {
        for &p in elems {
            sci_retain(p);
        }
    }
    SciObjVec::from_elems(elems.to_vec(), src.is_rc) as *mut RcHeader
}

unsafe extern "C" fn sci_obj_vec_deepcopy_hdr(hdr: *mut RcHeader) -> *mut RcHeader {
    let src = unsafe { &*(hdr as *const SciObjVec) };
    let src_slice = src.as_slice();
    let n = src_slice.len();
    let dst_ptr = SciObjVec::from_elems(vec![std::ptr::null_mut(); n], src.is_rc);
    memo_insert(hdr, dst_ptr as *mut RcHeader);
    let dst_slice = unsafe { (*dst_ptr).as_mut_slice() };
    for i in 0..n {
        let p = src_slice[i];
        if src.is_rc && !p.is_null() {
            dst_slice[i] = unsafe { deepcopy_inner(p as *mut RcHeader) as *mut u8 };
        } else {
            dst_slice[i] = p;
        }
    }
    dst_ptr as *mut RcHeader
}

impl SciObjVec {
    fn from_elems(elems: Vec<*mut u8>, is_rc: bool) -> *mut Self {
        let mut md = std::mem::ManuallyDrop::new(elems);
        let ptr = md.as_mut_ptr();
        let len = md.len();
        let cap = md.capacity();
        Box::into_raw(Box::new(Self {
            hdr: RcHeader::new(sci_obj_vec_drop, sci_obj_vec_copy_hdr, sci_obj_vec_deepcopy_hdr, RC_KIND_OBJ_VEC),
            ptr,
            len,
            cap,
            is_rc,
        }))
    }

    #[inline]
    pub fn as_slice(&self) -> &[*mut u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [*mut u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    pub fn with_vec<R>(&mut self, f: impl FnOnce(&mut Vec<*mut u8>) -> R) -> R {
        let mut v = if self.cap == 0 {
            Vec::new()
        } else {
            unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) }
        };
        let res = f(&mut v);
        let mut md = std::mem::ManuallyDrop::new(v);
        self.ptr = md.as_mut_ptr();
        self.len = md.len();
        self.cap = md.capacity();
        res
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_new(len: i64, is_rc: i8) -> *mut SciObjVec {
    let Some(n) = checked_alloc_len(len, "vector") else {
        return SciObjVec::from_elems(Vec::new(), is_rc != 0);
    };
    SciObjVec::from_elems(vec![std::ptr::null_mut(); n], is_rc != 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_obj_vec_len(v: *mut SciObjVec) -> i64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `len`");
        return 0;
    }
    unsafe { (*v).len as i64 }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_get(v: *mut SciObjVec, idx: i64) -> *mut u8 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in index read");
        return std::ptr::null_mut();
    }
    let vec = unsafe { &*v };
    let elems = vec.as_slice();
    let Some(i) = resolve_idx_checked(idx, elems.len(), "vector") else {
        return std::ptr::null_mut();
    };
    let p = elems[i];
    if vec.is_rc {
        sci_retain(p);
    }
    p
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_set(v: *mut SciObjVec, idx: i64, val: *mut u8) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in index write");
        return;
    }
    let vec = unsafe { &mut *v };
    let is_rc = vec.is_rc;
    let elems = vec.as_mut_slice();
    let Some(i) = resolve_idx_checked(idx, elems.len(), "vector") else {
        return;
    };
    if is_rc {
        sci_retain(val);
        let old = elems[i];
        sci_release(old);
    }
    elems[i] = val;
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_obj_vec_push(v: *mut SciObjVec, val: *mut u8) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `push`");
        return;
    }
    let vec = unsafe { &mut *v };
    if vec.is_rc {
        sci_retain(val);
    }
    vec.with_vec(|elems| elems.push(val));
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_slice(
    v: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
) -> *mut SciObjVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in slice");
        return SciObjVec::from_elems(Vec::new(), true);
    }
    let vec = unsafe { &*v };
    let elems = vec.as_slice();
    let len = elems.len() as i64;
    let lo = if has_start != 0 {
        if start < 0 { len + start } else { start }
    } else {
        0
    };
    let mut hi = if has_end != 0 {
        if end < 0 { len + end } else { end }
    } else {
        len
    };
    if has_end != 0 && inclusive != 0 {
        hi += 1;
    }
    if lo < 0 || hi < 0 || lo > len || hi > len || lo > hi {
        sci_runtime_error(&format!(
            "slice bounds out of range for vector of length {len}"
        ));
        return SciObjVec::from_elems(Vec::new(), vec.is_rc);
    }
    let sub = elems[lo as usize..hi as usize].to_vec();
    if vec.is_rc {
        for &p in &sub {
            sci_retain(p);
        }
    }
    SciObjVec::from_elems(sub, vec.is_rc)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_pop(v: *mut SciObjVec) -> *mut SciTuple {
    let opt = sci_tuple_new(2);
    if v.is_null() {
        sci_runtime_error("null vector pointer in `pop`");
        return opt;
    }
    let vec = unsafe { &mut *v };
    let is_rc = vec.is_rc;
    if let Some(p) = vec.with_vec(|elems| elems.pop()) {
        sci_tuple_set_i64(opt, 0, 1);
        if is_rc {
            sci_tuple_set_ptr(opt, 1, p);
            sci_release(p);
        } else {
            sci_tuple_set_raw_ptr(opt, 1, p);
        }
    } else {
        sci_tuple_set_i64(opt, 0, 0);
    }
    opt
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_extend(dst: *mut SciObjVec, src: *mut SciObjVec) {
    if dst.is_null() || src.is_null() {
        sci_runtime_error("null vector pointer in `extend`");
        return;
    }
    let owned: Option<Vec<*mut u8>> = if dst == src {
        Some(unsafe { (*src).as_slice().to_vec() })
    } else {
        None
    };
    let items: &[*mut u8] = match &owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*src).as_slice() },
    };
    let dvec = unsafe { &mut *dst };
    if dvec.is_rc {
        for &p in items {
            sci_retain(p);
        }
    }
    dvec.with_vec(|elems| elems.extend_from_slice(items));
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_clear(v: *mut SciObjVec) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `clear`");
        return;
    }
    let vec = unsafe { &mut *v };
    if vec.is_rc {
        for &p in vec.as_slice() {
            sci_release(p);
        }
    }
    vec.with_vec(|elems| elems.clear());
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_insert(v: *mut SciObjVec, idx: i64, val: *mut u8) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `insert`");
        return;
    }
    let vec = unsafe { &mut *v };
    let len = vec.len;
    let pos = if idx < 0 { len as i64 + idx } else { idx };
    if pos < 0 || (pos as usize) > len {
        sci_runtime_error(&format!(
            "insert index {idx} out of bounds for vector of length {len}"
        ));
        return;
    }
    if vec.is_rc {
        sci_retain(val);
    }
    vec.with_vec(|elems| elems.insert(pos as usize, val));
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_remove(v: *mut SciObjVec, idx: i64) -> *mut u8 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `remove`");
        return std::ptr::null_mut();
    }
    let vec = unsafe { &mut *v };
    let Some(pos) = resolve_idx_checked(idx, vec.len, "vector") else {
        return std::ptr::null_mut();
    };
    // Removing transfers the vector's owned (+1) reference directly to the caller!
    vec.with_vec(|elems| elems.remove(pos))
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_reverse(v: *mut SciObjVec) {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `reverse`");
        return;
    }
    unsafe {
        (*v).as_mut_slice().reverse();
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_concat(vecs: *mut SciObjVec, elem_is_rc: i8) -> *mut SciObjVec {
    let is_rc = elem_is_rc != 0;
    if vecs.is_null() {
        sci_runtime_error("null vector list in `concat`");
        return SciObjVec::from_elems(Vec::new(), is_rc);
    }
    let list = unsafe { &*vecs };
    let mut total = 0usize;
    for &p in list.as_slice() {
        if !p.is_null() {
            total += unsafe { (*(p as *const SciObjVec)).len };
        }
    }
    let mut out = Vec::with_capacity(total);
    for &p in list.as_slice() {
        if !p.is_null() {
            let sub = unsafe { &*(p as *const SciObjVec) };
            for &elem in sub.as_slice() {
                if is_rc {
                    sci_retain(elem);
                }
                out.push(elem);
            }
        }
    }
    SciObjVec::from_elems(out, is_rc)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_gather(v: *mut SciObjVec, idxs: *mut SciVec) -> *mut SciObjVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in index gather");
        return SciObjVec::from_elems(Vec::new(), true);
    }
    let vec = unsafe { &*v };
    let elems = vec.as_slice();
    let Some(indices) = resolve_index_vec(idxs, elems.len(), "vector") else {
        return SciObjVec::from_elems(Vec::new(), vec.is_rc);
    };
    let mut out = Vec::with_capacity(indices.len());
    for i in indices {
        let p = elems[i];
        if vec.is_rc {
            sci_retain(p);
        }
        out.push(p);
    }
    SciObjVec::from_elems(out, vec.is_rc)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_mask_get(v: *mut SciObjVec, mask: *mut SciVec) -> *mut SciObjVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in mask read");
        return SciObjVec::from_elems(Vec::new(), true);
    }
    let vec = unsafe { &*v };
    let elems = vec.as_slice();
    let Some(indices) = resolve_mask_vec(mask, elems.len(), "vector") else {
        return SciObjVec::from_elems(Vec::new(), vec.is_rc);
    };
    let mut out = Vec::with_capacity(indices.len());
    for i in indices {
        let p = elems[i];
        if vec.is_rc {
            sci_retain(p);
        }
        out.push(p);
    }
    SciObjVec::from_elems(out, vec.is_rc)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_slice_set(
    v: *mut SciObjVec,
    start: i64,
    has_start: i8,
    end: i64,
    has_end: i8,
    inclusive: i8,
    rhs: *mut SciObjVec,
) {
    if v.is_null() || rhs.is_null() {
        sci_runtime_error("null vector pointer in slice assignment");
        return;
    }
    let len = unsafe { (*v).len };
    let Some((lo, hi)) = resolve_range_checked(len, start, has_start, end, has_end, inclusive, "vector") else {
        return;
    };
    let rhs_owned: Option<Vec<*mut u8>> = if v == rhs {
        Some(unsafe { (*rhs).as_slice().to_vec() })
    } else {
        None
    };
    let rhs_elems: &[*mut u8] = match &rhs_owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*rhs).as_slice() },
    };
    if rhs_elems.len() != hi - lo {
        sci_runtime_error(&format!(
            "slice assignment length mismatch: target slice has length {}, RHS has length {}",
            hi - lo,
            rhs_elems.len()
        ));
        return;
    }
    let dst = unsafe { &mut *v };
    let is_rc = dst.is_rc;
    let dst_elems = dst.as_mut_slice();
    if is_rc {
        for (k, &p) in rhs_elems.iter().enumerate() {
            sci_retain(p);
            let old = dst_elems[lo + k];
            dst_elems[lo + k] = p;
            sci_release(old);
        }
    } else {
        dst_elems[lo..hi].copy_from_slice(rhs_elems);
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_scatter(
    v: *mut SciObjVec,
    idxs: *mut SciVec,
    rhs: *mut SciObjVec,
) {
    if v.is_null() || rhs.is_null() {
        sci_runtime_error("null vector pointer in indexed assignment");
        return;
    }
    let len = unsafe { (*v).len };
    let Some(indices) = resolve_index_vec(idxs, len, "vector") else {
        return;
    };
    let rhs_owned: Option<Vec<*mut u8>> = if v == rhs {
        Some(unsafe { (*rhs).as_slice().to_vec() })
    } else {
        None
    };
    let rhs_elems: &[*mut u8] = match &rhs_owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*rhs).as_slice() },
    };
    if rhs_elems.len() != indices.len() {
        sci_runtime_error(&format!(
            "indexed assignment length mismatch: {} indices vs {} values",
            indices.len(),
            rhs_elems.len()
        ));
        return;
    }
    let dst = unsafe { &mut *v };
    let is_rc = dst.is_rc;
    let dst_elems = dst.as_mut_slice();
    for (idx, &p) in indices.into_iter().zip(rhs_elems.iter()) {
        if is_rc {
            sci_retain(p);
            let old = dst_elems[idx];
            dst_elems[idx] = p;
            sci_release(old);
        } else {
            dst_elems[idx] = p;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_obj_vec_mask_set(
    v: *mut SciObjVec,
    mask: *mut SciVec,
    rhs: *mut SciObjVec,
) {
    if v.is_null() || rhs.is_null() {
        sci_runtime_error("null vector pointer in mask assignment");
        return;
    }
    let len = unsafe { (*v).len };
    let Some(indices) = resolve_mask_vec(mask, len, "vector") else {
        return;
    };
    let rhs_owned: Option<Vec<*mut u8>> = if v == rhs {
        Some(unsafe { (*rhs).as_slice().to_vec() })
    } else {
        None
    };
    let rhs_elems: &[*mut u8] = match &rhs_owned {
        Some(buf) => buf.as_slice(),
        None => unsafe { (*rhs).as_slice() },
    };
    if rhs_elems.len() != indices.len() {
        sci_runtime_error(&format!(
            "mask assignment length mismatch: {} selected elements vs {} values",
            indices.len(),
            rhs_elems.len()
        ));
        return;
    }
    let dst = unsafe { &mut *v };
    let is_rc = dst.is_rc;
    let dst_elems = dst.as_mut_slice();
    for (idx, &p) in indices.into_iter().zip(rhs_elems.iter()) {
        if is_rc {
            sci_retain(p);
            let old = dst_elems[idx];
            dst_elems[idx] = p;
            sci_release(old);
        } else {
            dst_elems[idx] = p;
        }
    }
}

unsafe fn obj_as_str<'a>(p: *mut u8) -> &'a str {
    if p.is_null() {
        ""
    } else {
        unsafe { (&*(p as *const SciStr)).as_str() }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn sci_str_vec_add(a: *mut SciObjVec, b: *mut SciObjVec) -> *mut SciObjVec {
    if a.is_null() || b.is_null() {
        sci_runtime_error("null string vector pointer in `+`");
        return SciObjVec::from_elems(Vec::new(), true);
    }
    let (va, vb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if va.len() != vb.len() {
        sci_runtime_error(&format!(
            "string vector add length mismatch: {} vs {}",
            va.len(),
            vb.len()
        ));
        return SciObjVec::from_elems(Vec::new(), true);
    }
    let out: Vec<*mut u8> = va
        .iter()
        .zip(vb.iter())
        .map(|(&pa, &pb)| {
            let sa = unsafe { obj_as_str(pa) };
            let sb = unsafe { obj_as_str(pb) };
            let mut s = String::with_capacity(sa.len() + sb.len());
            s.push_str(sa);
            s.push_str(sb);
            SciStr::from_string(s) as *mut u8
        })
        .collect();
    SciObjVec::from_elems(out, true)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_vec_add_scalar(v: *mut SciObjVec, s: *mut SciStr) -> *mut SciObjVec {
    if v.is_null() {
        sci_runtime_error("null string vector pointer in `.+`");
        return SciObjVec::from_elems(Vec::new(), true);
    }
    let vec = unsafe { (*v).as_slice() };
    let suffix = if s.is_null() { "" } else { unsafe { (&*s).as_str() } };
    let out: Vec<*mut u8> = vec
        .iter()
        .map(|&p| {
            let sa = unsafe { obj_as_str(p) };
            let mut res = String::with_capacity(sa.len() + suffix.len());
            res.push_str(sa);
            res.push_str(suffix);
            SciStr::from_string(res) as *mut u8
        })
        .collect();
    SciObjVec::from_elems(out, true)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_vec_prepend_scalar(s: *mut SciStr, v: *mut SciObjVec) -> *mut SciObjVec {
    if v.is_null() {
        sci_runtime_error("null string vector pointer in `.+`");
        return SciObjVec::from_elems(Vec::new(), true);
    }
    let vec = unsafe { (*v).as_slice() };
    let prefix = if s.is_null() { "" } else { unsafe { (&*s).as_str() } };
    let out: Vec<*mut u8> = vec
        .iter()
        .map(|&p| {
            let sb = unsafe { obj_as_str(p) };
            let mut res = String::with_capacity(prefix.len() + sb.len());
            res.push_str(prefix);
            res.push_str(sb);
            SciStr::from_string(res) as *mut u8
        })
        .collect();
    SciObjVec::from_elems(out, true)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_vec_eq(a: *mut SciObjVec, b: *mut SciObjVec) -> i8 {
    if a.is_null() || b.is_null() {
        return i8::from(a.is_null() && b.is_null());
    }
    let (va, vb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    if va.len() != vb.len() {
        return 0;
    }
    for (&pa, &pb) in va.iter().zip(vb.iter()) {
        if unsafe { obj_as_str(pa) != obj_as_str(pb) } {
            return 0;
        }
    }
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_obj_vec_eq(a: *mut SciObjVec, b: *mut SciObjVec) -> i8 {
    if a.is_null() || b.is_null() {
        return i8::from(a.is_null() && b.is_null());
    }
    let (va, vb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    i8::from(va == vb)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_str_vec(ptr: *mut SciObjVec) {
    if ptr.is_null() {
        print!("[]");
        return;
    }
    let v = unsafe { (*ptr).as_slice() };
    print!("[");
    for (i, &p) in v.iter().enumerate() {
        if i > 0 {
            print!(", ");
        }
        let s = unsafe { obj_as_str(p) };
        print!("\"{s}\"");
    }
    print!("]");
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_from_str_vec(ptr: *mut SciObjVec) -> *mut SciStr {
    if ptr.is_null() {
        return SciStr::from_string("[]".to_owned());
    }
    let v = unsafe { (*ptr).as_slice() };
    let mut out = String::from("[");
    for (i, &p) in v.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('"');
        out.push_str(unsafe { obj_as_str(p) });
        out.push('"');
    }
    out.push(']');
    SciStr::from_string(out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_print_obj_vec(ptr: *mut SciObjVec) {
    if ptr.is_null() {
        print!("[]");
        return;
    }
    let v = unsafe { &*ptr };
    print!("[<{} item(s)>]", v.len);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_str_from_obj_vec(ptr: *mut SciObjVec) -> *mut SciStr {
    if ptr.is_null() {
        return SciStr::from_string("[]".to_owned());
    }
    let v = unsafe { &*ptr };
    SciStr::from_string(format!("[<{} item(s)>]", v.len))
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
    let mut syms = vec![
        ("sci_retain", sci_retain as *const u8),
        ("sci_release", sci_release as *const u8),
        ("sci_oob_error", sci_oob_error as *const u8),
        ("sci_null_ptr_error", sci_null_ptr_error as *const u8),
        ("sci_shape_mismatch_error", sci_shape_mismatch_error as *const u8),
        ("sci_copy", sci_copy as *const u8),
        ("sci_deepcopy", sci_deepcopy as *const u8),
        ("sci_live_objects", sci_live_objects as *const u8),
        ("sci_ref_count", sci_ref_count as *const u8),
        ("sci_extern_wrap", sci_extern_wrap as *const u8),
        ("sci_extern_unwrap", sci_extern_unwrap as *const u8),
        ("sci_extern_take", sci_extern_take as *const u8),
        ("sci_rt_enter_aot_mode", sci_rt_enter_aot_mode as *const u8),
        ("sci_rt_run_exit_hooks", sci_rt_run_exit_hooks as *const u8),
        ("sci_idiv", sci_idiv as *const u8),
        ("sci_irem", sci_irem as *const u8),
        ("sci_str_new", sci_str_new as *const u8),
        ("sci_str_concat", sci_str_concat as *const u8),
        ("sci_str_eq", sci_str_eq as *const u8),
        ("sci_str_len", sci_str_len as *const u8),
        ("sci_str_from_i64", sci_str_from_i64 as *const u8),
        ("sci_str_from_f64", sci_str_from_f64 as *const u8),
        ("sci_str_from_f64_fmt", sci_str_from_f64_fmt as *const u8),
        ("sci_str_from_bool", sci_str_from_bool as *const u8),
        ("sci_str_from_vec", sci_str_from_vec as *const u8),
        ("sci_str_from_mat", sci_str_from_mat as *const u8),
        ("sci_print_sci_str", sci_print_sci_str as *const u8),
        ("sci_tuple_new", sci_tuple_new as *const u8),
        ("sci_tuple_set_i64", sci_tuple_set_i64 as *const u8),
        ("sci_tuple_get_i64", sci_tuple_get_i64 as *const u8),
        ("sci_tuple_set_f64", sci_tuple_set_f64 as *const u8),
        ("sci_tuple_get_f64", sci_tuple_get_f64 as *const u8),
        ("sci_tuple_set_ptr", sci_tuple_set_ptr as *const u8),
        ("sci_tuple_get_ptr", sci_tuple_get_ptr as *const u8),
        ("sci_tuple_set_raw_ptr", sci_tuple_set_raw_ptr as *const u8),
        ("sci_tuple_get_raw_ptr", sci_tuple_get_raw_ptr as *const u8),
        ("sci_tuple_set_bool", sci_tuple_set_bool as *const u8),
        ("sci_tuple_get_bool", sci_tuple_get_bool as *const u8),
        ("sci_print_str", sci_print_str as *const u8),
        ("sci_print_i64", sci_print_i64 as *const u8),
        ("sci_print_f64", sci_print_f64 as *const u8),
        ("sci_print_f64_fmt", sci_print_f64_fmt as *const u8),
        ("sci_print_bool", sci_print_bool as *const u8),
        ("sci_print_newline", sci_print_newline as *const u8),
        ("sci_print_vec", sci_print_vec as *const u8),
        ("sci_print_mat", sci_print_mat as *const u8),
        ("sci_assert", sci_assert as *const u8),
        ("sci_panic", sci_panic as *const u8),
        ("sci_panic_static", sci_panic_static as *const u8),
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
        ("sci_hypot", sci_hypot as *const u8),
        ("sci_atan2", sci_atan2 as *const u8),
        ("sci_cbrt", sci_cbrt as *const u8),
        ("sci_sign", sci_sign as *const u8),
        ("sci_clamp_f64", sci_clamp_f64 as *const u8),
        ("sci_clamp_i64", sci_clamp_i64 as *const u8),
        ("sci_min_f64", sci_min_f64 as *const u8),
        ("sci_max_f64", sci_max_f64 as *const u8),
        ("sci_min_i64", sci_min_i64 as *const u8),
        ("sci_max_i64", sci_max_i64 as *const u8),
        ("sci_ad_pow_deriv", sci_ad_pow_deriv as *const u8),
        ("sci_ad_abs_deriv", sci_ad_abs_deriv as *const u8),
        ("sci_vec_new", sci_vec_new as *const u8),
        ("sci_vec_ones", sci_vec_ones as *const u8),
        ("sci_vec_linspace", sci_vec_linspace as *const u8),
        ("sci_vec_len", sci_vec_len as *const u8),
        ("sci_vec_get", sci_vec_get as *const u8),
        ("sci_vec_set", sci_vec_set as *const u8),
        ("sci_vec_push", sci_vec_push as *const u8),
        ("sci_vec_pop", sci_vec_pop as *const u8),
        ("sci_vec_extend", sci_vec_extend as *const u8),
        ("sci_vec_clear", sci_vec_clear as *const u8),
        ("sci_vec_insert", sci_vec_insert as *const u8),
        ("sci_vec_remove", sci_vec_remove as *const u8),
        ("sci_vec_reverse", sci_vec_reverse as *const u8),
        ("sci_vec_concat", sci_vec_concat as *const u8),
        ("sci_vec_gather", sci_vec_gather as *const u8),
        ("sci_vec_mask_get", sci_vec_mask_get as *const u8),
        ("sci_vec_slice_set", sci_vec_slice_set as *const u8),
        ("sci_vec_slice_set_scalar", sci_vec_slice_set_scalar as *const u8),
        ("sci_vec_scatter", sci_vec_scatter as *const u8),
        ("sci_vec_scatter_scalar", sci_vec_scatter_scalar as *const u8),
        ("sci_vec_mask_set", sci_vec_mask_set as *const u8),
        ("sci_vec_mask_set_scalar", sci_vec_mask_set_scalar as *const u8),
        ("sci_vec_cmp", sci_vec_cmp as *const u8),
        ("sci_vec_cmp_scalar", sci_vec_cmp_scalar as *const u8),
        ("sci_vec_cmp_scalar_lhs", sci_vec_cmp_scalar_lhs as *const u8),
        ("sci_vec_copy", sci_vec_copy as *const u8),
        ("sci_vec_slice", sci_vec_slice as *const u8),
        ("sci_vec_eq", sci_vec_eq as *const u8),
        ("sci_vec_cross", sci_vec_cross as *const u8),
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
        ("sci_range_indices", sci_range_indices as *const u8),
        ("sci_mask_to_indices", sci_mask_to_indices as *const u8),
        ("sci_mat_new", sci_mat_new as *const u8),
        ("sci_mat_ones", sci_mat_ones as *const u8),
        ("sci_mat_eye", sci_mat_eye as *const u8),
        ("sci_vec_outer", sci_vec_outer as *const u8),
        ("sci_mat_diag_from_vec", sci_mat_diag_from_vec as *const u8),
        ("sci_mat_diag_to_vec", sci_mat_diag_to_vec as *const u8),
        ("sci_mat_block_diag", sci_mat_block_diag as *const u8),
        ("sci_mat_vstack", sci_mat_vstack as *const u8),
        ("sci_mat_hstack", sci_mat_hstack as *const u8),
        ("sci_mat_shape", sci_mat_shape as *const u8),
        ("sci_mat_copy", sci_mat_copy as *const u8),
        ("sci_mat_eq", sci_mat_eq as *const u8),
        ("sci_mat_get", sci_mat_get as *const u8),
        ("sci_mat_set", sci_mat_set as *const u8),
        ("sci_mat_row", sci_mat_row as *const u8),
        ("sci_mat_col", sci_mat_col as *const u8),
        ("sci_mat_submat_range", sci_mat_submat_range as *const u8),
        ("sci_mat_row_range", sci_mat_row_range as *const u8),
        ("sci_mat_col_range", sci_mat_col_range as *const u8),
        ("sci_mat_submat_range_set", sci_mat_submat_range_set as *const u8),
        ("sci_mat_submat_range_set_scalar", sci_mat_submat_range_set_scalar as *const u8),
        ("sci_mat_row_range_set", sci_mat_row_range_set as *const u8),
        ("sci_mat_row_range_set_scalar", sci_mat_row_range_set_scalar as *const u8),
        ("sci_mat_col_range_set", sci_mat_col_range_set as *const u8),
        ("sci_mat_col_range_set_scalar", sci_mat_col_range_set_scalar as *const u8),
        ("sci_mat_gather", sci_mat_gather as *const u8),
        ("sci_mat_gather_row", sci_mat_gather_row as *const u8),
        ("sci_mat_gather_col", sci_mat_gather_col as *const u8),
        ("sci_mat_scatter", sci_mat_scatter as *const u8),
        ("sci_mat_scatter_scalar", sci_mat_scatter_scalar as *const u8),
        ("sci_mat_scatter_row", sci_mat_scatter_row as *const u8),
        ("sci_mat_scatter_row_scalar", sci_mat_scatter_row_scalar as *const u8),
        ("sci_mat_scatter_col", sci_mat_scatter_col as *const u8),
        ("sci_mat_scatter_col_scalar", sci_mat_scatter_col_scalar as *const u8),
        ("sci_mat_cmp", sci_mat_cmp as *const u8),
        ("sci_mat_cmp_scalar", sci_mat_cmp_scalar as *const u8),
        ("sci_mat_cmp_scalar_lhs", sci_mat_cmp_scalar_lhs as *const u8),
        ("sci_mat_add", sci_mat_add as *const u8),
        ("sci_mat_sub", sci_mat_sub as *const u8),
        ("sci_mat_mul_elem", sci_mat_mul_elem as *const u8),
        ("sci_mat_div_elem", sci_mat_div_elem as *const u8),
        ("sci_mat_scale", sci_mat_scale as *const u8),
        ("sci_mat_add_scalar", sci_mat_add_scalar as *const u8),
        ("sci_mat_pow_scalar", sci_mat_pow_scalar as *const u8),
        ("sci_mat_map_unary", sci_mat_map_unary as *const u8),
        ("sci_mat_sum", sci_mat_sum as *const u8),
        ("sci_mat_min", sci_mat_min as *const u8),
        ("sci_mat_max", sci_mat_max as *const u8),
        ("sci_mat_norm", sci_mat_norm as *const u8),
        ("sci_obj_vec_new", sci_obj_vec_new as *const u8),
        ("sci_obj_vec_len", sci_obj_vec_len as *const u8),
        ("sci_obj_vec_get", sci_obj_vec_get as *const u8),
        ("sci_obj_vec_set", sci_obj_vec_set as *const u8),
        ("sci_obj_vec_push", sci_obj_vec_push as *const u8),
        ("sci_obj_vec_pop", sci_obj_vec_pop as *const u8),
        ("sci_obj_vec_extend", sci_obj_vec_extend as *const u8),
        ("sci_obj_vec_clear", sci_obj_vec_clear as *const u8),
        ("sci_obj_vec_insert", sci_obj_vec_insert as *const u8),
        ("sci_obj_vec_remove", sci_obj_vec_remove as *const u8),
        ("sci_obj_vec_reverse", sci_obj_vec_reverse as *const u8),
        ("sci_obj_vec_concat", sci_obj_vec_concat as *const u8),
        ("sci_obj_vec_gather", sci_obj_vec_gather as *const u8),
        ("sci_obj_vec_mask_get", sci_obj_vec_mask_get as *const u8),
        ("sci_obj_vec_slice_set", sci_obj_vec_slice_set as *const u8),
        ("sci_obj_vec_scatter", sci_obj_vec_scatter as *const u8),
        ("sci_obj_vec_mask_set", sci_obj_vec_mask_set as *const u8),
        ("sci_obj_vec_slice", sci_obj_vec_slice as *const u8),
        ("sci_obj_vec_eq", sci_obj_vec_eq as *const u8),
        ("sci_str_vec_add", sci_str_vec_add as *const u8),
        ("sci_str_vec_add_scalar", sci_str_vec_add_scalar as *const u8),
        ("sci_str_vec_prepend_scalar", sci_str_vec_prepend_scalar as *const u8),
        ("sci_str_vec_eq", sci_str_vec_eq as *const u8),
        ("sci_print_str_vec", sci_print_str_vec as *const u8),
        ("sci_str_from_str_vec", sci_str_from_str_vec as *const u8),
        ("sci_print_obj_vec", sci_print_obj_vec as *const u8),
        ("sci_str_from_obj_vec", sci_str_from_obj_vec as *const u8),
    ];
    syms.extend(ad::ad_jit_symbols());
    syms.extend(vad::vad_jit_symbols());
    syms
}
