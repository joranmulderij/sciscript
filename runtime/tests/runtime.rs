use sciscript_rt::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn sci_str_lifecycle_concat_eq_len_and_null_safety() {
    let a_bytes = b"hello";
    let b_bytes = b" world";
    let a = sci_str_new(a_bytes.as_ptr(), a_bytes.len());
    let b = sci_str_new(b_bytes.as_ptr(), b_bytes.len());
    let ab = sci_str_concat(a, b);
    let expected = sci_str_new(b"hello world".as_ptr(), 11);

    assert_eq!(sci_str_len(a), 5);
    assert_eq!(sci_str_len(ab), 11);
    assert_eq!(sci_str_eq(ab, expected), 1);
    assert_eq!(sci_str_eq(a, b), 0);

    assert_eq!(sci_str_len(std::ptr::null_mut()), 0);
    let empty = sci_str_new(std::ptr::null(), 0);
    assert_eq!(sci_str_len(empty), 0);
    assert_eq!(sci_str_eq(empty, std::ptr::null_mut()), 1);
    let cat_null = sci_str_concat(a, std::ptr::null_mut());
    assert_eq!(sci_str_eq(cat_null, a), 1);

    let si = sci_str_from_i64(-42);
    let sf = sci_str_from_f64(2.5);
    let sff = sci_str_from_f64_fmt(3.14159, 2, 0);
    let sfe = sci_str_from_f64_fmt(1234.5, 2, 1);
    let sf_neg_prec = sci_str_from_f64_fmt(3.7, -5, 0);
    let sbt = sci_str_from_bool(1);
    let sbf = sci_str_from_bool(0);
    let v = SciVec::from_vec(vec![1.0, 2.5]);
    let sv = sci_str_from_vec(v);
    let sv_null = sci_str_from_vec(std::ptr::null_mut());

    unsafe {
        assert_eq!((&*si).as_str(), "-42");
        assert_eq!((&*sf).as_str(), "2.5");
        assert_eq!((&*sff).as_str(), "3.14");
        assert_eq!((&*sfe).as_str(), "1.23e3");
        assert_eq!((&*sf_neg_prec).as_str(), "4");
        assert_eq!((&*sbt).as_str(), "true");
        assert_eq!((&*sbf).as_str(), "false");
        assert_eq!((&*sv).as_str(), "[1.0000, 2.5000]");
        assert_eq!((&*sv_null).as_str(), "[]");
        for p in [
            a, b, ab, expected, empty, cat_null, si, sf, sff, sfe, sf_neg_prec, sbt, sbf, sv,
            sv_null,
        ] {
            drop(Box::from_raw(p));
        }
        drop(Box::from_raw(v));
    }
}

#[test]
fn sci_tuple_roundtrip_i64_f64_ptr_and_bool() {
    reset_live_objects();
    let t = sci_tuple_new(4);
    let s = sci_str_new(b"tag".as_ptr(), 3);
    assert_eq!(sci_live_objects(), 2);
    sci_tuple_set_i64(t, 0, -999);
    sci_tuple_set_f64(t, 1, 2.718281828);
    sci_tuple_set_ptr(t, 2, s as *mut u8);
    assert_eq!(sci_ref_count(s as *mut u8), 2);
    sci_tuple_set_bool(t, 3, 1);

    assert_eq!(sci_tuple_get_i64(t, 0), -999);
    assert!((sci_tuple_get_f64(t, 1) - 2.718281828).abs() < 1e-12);
    let ptr_back = sci_tuple_get_ptr(t, 2) as *mut SciStr;
    assert_eq!(ptr_back, s);
    assert_eq!(sci_ref_count(s as *mut u8), 3);
    assert_eq!(sci_tuple_get_bool(t, 3), 1);
    unsafe {
        assert_eq!((&*ptr_back).as_str(), "tag");
    }
    sci_release(ptr_back as *mut u8);
    sci_release(s as *mut u8);
    assert_eq!(sci_ref_count(s as *mut u8), 1);
    sci_release(t as *mut u8);
    assert_eq!(sci_live_objects(), 0);
}

#[test]
fn sci_vec_copy_negative_indexing_and_ops() {
    reset_live_objects();
    let v1 = sci_vec_new(3);
    assert_eq!(sci_vec_len(v1), 3);
    sci_vec_set(v1, 0, 10.0);
    sci_vec_set(v1, 1, 20.0);
    sci_vec_set(v1, -1, 30.0);

    assert_eq!(sci_vec_get(v1, 0), 10.0);
    assert_eq!(sci_vec_get(v1, -1), 30.0);
    assert_eq!(sci_vec_get(v1, -3), 10.0);

    let v2 = sci_vec_copy(v1);
    sci_vec_set(v2, 1, 99.0);
    assert_eq!(sci_vec_get(v1, 1), 20.0, "mutating explicit copy must not mutate original");
    assert_eq!(sci_vec_get(v2, 1), 99.0);

    assert_eq!(sci_vec_sum(v1), 60.0);
    assert_eq!(sci_vec_min(v1), 10.0);
    assert_eq!(sci_vec_max(v1), 30.0);

    let add = sci_vec_add(v1, v2);
    let sub = sci_vec_sub(v2, v1);
    let mul = sci_vec_mul(v1, v1);
    let div = sci_vec_div(v1, v1);
    let scaled = sci_vec_scale(v1, 2.5);
    let shifted = sci_vec_add_scalar(v1, -5.0);
    let powed = sci_vec_pow_scalar(v1, 2.0);
    unsafe {
        assert_eq!((*add).as_slice(), &[20.0, 119.0, 60.0]);
        assert_eq!((*sub).as_slice(), &[0.0, 79.0, 0.0]);
        assert_eq!((*mul).as_slice(), &[100.0, 400.0, 900.0]);
        assert_eq!((*div).as_slice(), &[1.0, 1.0, 1.0]);
        assert_eq!((*scaled).as_slice(), &[25.0, 50.0, 75.0]);
        assert_eq!((*shifted).as_slice(), &[5.0, 15.0, 25.0]);
        assert_eq!((*powed).as_slice(), &[100.0, 400.0, 900.0]);
    }
    for p in [v1, v2, add, sub, mul, div, scaled, shifted, powed] {
        sci_release(p as *mut u8);
    }
    assert_eq!(sci_live_objects(), 0);
}

#[test]
fn sci_vec_linspace_and_map_unary() {
    let empty = sci_vec_linspace(0.0, 10.0, 0);
    let neg = sci_vec_linspace(0.0, 10.0, -3);
    let one = sci_vec_linspace(5.0, 10.0, 1);
    let five = sci_vec_linspace(0.0, 1.0, 5);
    unsafe {
        assert_eq!((*empty).as_slice(), &[] as &[f64]);
        assert_eq!((*neg).as_slice(), &[] as &[f64]);
        assert_eq!((*one).as_slice(), &[5.0]);
        assert_eq!((*five).as_slice(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    let pos = SciVec::from_vec(vec![1.0, 4.0, 100.0]);
    for op in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99] {
        let mapped = sci_vec_map_unary(pos, op);
        unsafe {
            let s = (*mapped).as_slice();
            assert_eq!(s.len(), 3);
            match op {
                0 => assert!((s[0] - 1.0_f64.sin()).abs() < 1e-12),
                1 => assert!((s[0] - 1.0_f64.cos()).abs() < 1e-12),
                2 => assert!((s[0] - 1.0_f64.tan()).abs() < 1e-12),
                3 => assert!((s[0] - 1.0_f64.exp()).abs() < 1e-12),
                4 => assert!((s[0] - 1.0_f64.ln()).abs() < 1e-12),
                5 => assert!((s[1] - 2.0).abs() < 1e-12),
                6 => assert_eq!(s[1], 4.0),
                7 => assert!((s[2] - 2.0).abs() < 1e-12),
                8 => assert!((s[1] - 4.0_f64.cbrt()).abs() < 1e-12),
                9 => assert_eq!(s, &[1.0, 1.0, 1.0]),
                _ => assert_eq!(s, &[1.0, 4.0, 100.0]),
            }
            drop(Box::from_raw(mapped));
        }
    }
    unsafe {
        for p in [empty, neg, one, five, pos] {
            drop(Box::from_raw(p));
        }
    }
}

#[test]
#[should_panic(expected = "out of bounds")]
fn sci_vec_get_out_of_bounds_panics() {
    let v = sci_vec_new(2);
    let _ = std::panic::catch_unwind(|| sci_vec_get(v, 2)).unwrap_or_else(|e| {
        unsafe { drop(Box::from_raw(v)); }
        std::panic::resume_unwind(e);
    });
}

#[test]
#[should_panic(expected = "out of bounds")]
fn sci_vec_get_negative_out_of_bounds_panics() {
    let v = sci_vec_new(2);
    let _ = std::panic::catch_unwind(|| sci_vec_get(v, -3)).unwrap_or_else(|e| {
        unsafe { drop(Box::from_raw(v)); }
        std::panic::resume_unwind(e);
    });
}

#[test]
#[should_panic(expected = "length mismatch")]
fn sci_vec_add_length_mismatch_panics() {
    let a = sci_vec_new(2);
    let b = sci_vec_new(3);
    let res = std::panic::catch_unwind(|| sci_vec_add(a, b));
    unsafe {
        drop(Box::from_raw(a));
        drop(Box::from_raw(b));
    }
    if let Err(e) = res {
        std::panic::resume_unwind(e);
    }
}

#[test]
fn sci_mat_col_major_indexing_and_scale() {
    let m = sci_mat_new(2, 3);
    sci_mat_set(m, 0, 0, 1.0);
    sci_mat_set(m, 1, 0, 2.0);
    sci_mat_set(m, 0, 2, 5.0);
    sci_mat_set(m, -1, -1, 6.0);

    assert_eq!(sci_mat_get(m, 0, 0), 1.0);
    assert_eq!(sci_mat_get(m, 1, 0), 2.0);
    assert_eq!(sci_mat_get(m, 0, 2), 5.0);
    assert_eq!(sci_mat_get(m, 1, 2), 6.0);
    assert_eq!(sci_mat_get(m, -1, -1), 6.0);

    let scaled = sci_mat_scale(m, 3.0);
    assert_eq!(sci_mat_get(scaled, 1, 2), 18.0);
    unsafe {
        assert_eq!((*m).as_slice(), &[1.0, 2.0, 0.0, 0.0, 5.0, 6.0]);
        drop(Box::from_raw(m));
        drop(Box::from_raw(scaled));
    }
}

#[test]
fn sci_assert_passes_and_panics_with_message() {
    sci_assert(1, b"ok".as_ptr(), 2);
    let res = std::panic::catch_unwind(|| {
        sci_assert(0, b"boom".as_ptr(), 4);
    });
    assert!(res.is_err());
    let res_empty = std::panic::catch_unwind(|| {
        sci_assert(0, std::ptr::null(), 0);
    });
    assert!(res_empty.is_err());
}

#[test]
fn scalar_math_intrinsics_match_std() {
    assert!((sci_sin(0.5) - 0.5_f64.sin()).abs() < 1e-15);
    assert!((sci_cos(0.5) - 0.5_f64.cos()).abs() < 1e-15);
    assert!((sci_tan(0.5) - 0.5_f64.tan()).abs() < 1e-15);
    assert!((sci_asin(0.5) - 0.5_f64.asin()).abs() < 1e-15);
    assert!((sci_acos(0.5) - 0.5_f64.acos()).abs() < 1e-15);
    assert!((sci_atan(0.5) - 0.5_f64.atan()).abs() < 1e-15);
    assert!((sci_sinh(0.5) - 0.5_f64.sinh()).abs() < 1e-15);
    assert!((sci_cosh(0.5) - 0.5_f64.cosh()).abs() < 1e-15);
    assert!((sci_tanh(0.5) - 0.5_f64.tanh()).abs() < 1e-15);
    assert!((sci_exp(1.2) - 1.2_f64.exp()).abs() < 1e-15);
    assert!((sci_ln(2.5) - 2.5_f64.ln()).abs() < 1e-15);
    assert!((sci_log10(1000.0) - 3.0).abs() < 1e-15);
    assert!((sci_log2(8.0) - 3.0).abs() < 1e-15);
    assert!((sci_sqrt(9.0) - 3.0).abs() < 1e-15);
    assert_eq!(sci_abs(-7.5), 7.5);
    assert_eq!(sci_pow(2.0, 10.0), 1024.0);
    assert_eq!(sci_floor(2.9), 2.0);
    assert_eq!(sci_ceil(2.1), 3.0);
    assert_eq!(sci_round(2.6), 3.0);
}

#[test]
fn exit_hooks_register_once_and_run() {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    fn inc_hook() {
        COUNTER.fetch_add(1, Ordering::SeqCst);
    }
    COUNTER.store(0, Ordering::SeqCst);
    register_exit_hook(inc_hook);
    register_exit_hook(inc_hook);
    sci_rt_run_exit_hooks();
    assert_eq!(COUNTER.load(Ordering::SeqCst), 1);
}

#[test]
fn sci_copy_and_deepcopy_nested_containers_and_rc_leaks() {
    reset_live_objects();
    let v = SciVec::from_vec(vec![1.0, 2.0, 3.0]);
    let outer = sci_tuple_new(2);
    sci_tuple_set_f64(outer, 0, 42.0);
    sci_tuple_set_ptr(outer, 1, v as *mut u8);
    assert_eq!(sci_live_objects(), 2);
    assert_eq!(sci_ref_count(v as *mut u8), 2);

    // Shallow copy: new tuple, shared inner vector (rc becomes 3)
    let shallow = sci_copy(outer as *mut u8) as *mut SciTuple;
    assert_ne!(shallow, outer);
    assert_eq!(sci_live_objects(), 3);
    assert_eq!(sci_ref_count(v as *mut u8), 3);
    let sv = sci_tuple_get_ptr(shallow, 1) as *mut SciVec;
    assert_eq!(sv, v);
    sci_vec_set(sv, 0, 99.0);
    assert_eq!(sci_vec_get(v, 0), 99.0);
    sci_release(sv as *mut u8);

    // Deep copy: new tuple AND independent inner vector
    let deep = sci_deepcopy(outer as *mut u8) as *mut SciTuple;
    assert_ne!(deep, outer);
    assert_eq!(sci_live_objects(), 5);
    let dv = sci_tuple_get_ptr(deep, 1) as *mut SciVec;
    assert_ne!(dv, v);
    sci_vec_set(dv, 0, -5.0);
    assert_eq!(sci_vec_get(v, 0), 99.0, "deepcopy must not alias inner vector");
    assert_eq!(sci_vec_get(dv, 0), -5.0);
    sci_release(dv as *mut u8);

    // Release everything -> 0 live objects
    sci_release(deep as *mut u8);
    sci_release(shallow as *mut u8);
    sci_release(outer as *mut u8);
    sci_release(v as *mut u8);
    assert_eq!(sci_live_objects(), 0);
}

#[test]
fn sci_extern_wrap_drop_and_take_prevent_double_free() {
    static DROPS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn test_drop(p: *mut u8) {
        if !p.is_null() {
            DROPS.fetch_add(1, Ordering::SeqCst);
            unsafe { drop(Box::from_raw(p as *mut i64)) };
        }
    }

    reset_live_objects();
    DROPS.store(0, Ordering::SeqCst);

    // 1. Automatic drop when last reference is released
    let raw1 = Box::into_raw(Box::new(123_i64)) as *mut u8;
    let h1 = sci_extern_wrap(raw1, test_drop as *const u8);
    assert_eq!(sci_extern_unwrap(h1), raw1);
    sci_retain(h1 as *mut u8);
    sci_release(h1 as *mut u8);
    assert_eq!(DROPS.load(Ordering::SeqCst), 0);
    sci_release(h1 as *mut u8);
    assert_eq!(DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(sci_live_objects(), 0);

    // 2. Explicit take (manual .free()) nulls raw so automatic release does not double-free
    let raw2 = Box::into_raw(Box::new(456_i64)) as *mut u8;
    let h2 = sci_extern_wrap(raw2, test_drop as *const u8);
    let taken = sci_extern_take(h2);
    assert_eq!(taken, raw2);
    assert!(sci_extern_unwrap(h2).is_null());
    unsafe { test_drop(taken) };
    assert_eq!(DROPS.load(Ordering::SeqCst), 2);
    sci_release(h2 as *mut u8);
    assert_eq!(DROPS.load(Ordering::SeqCst), 2, "must not double-free after take");
    assert_eq!(sci_live_objects(), 0);
}

#[test]
fn runtime_capture_mode_never_crashes_on_null_oob_overflow_divzero_or_mismatch() {
    reset_live_objects();

    let check_err = |f: &dyn Fn(), expected: &str| {
        begin_runtime_capture();
        f();
        let err = end_runtime_capture();
        assert!(
            err.as_deref().is_some_and(|m| m.contains(expected)),
            "expected runtime error containing `{expected}`, got `{err:?}`"
        );
    };

    // Integer div/rem by zero and overflow
    check_err(&|| { assert_eq!(sci_idiv(10, 0), 0); }, "division by zero");
    check_err(&|| { assert_eq!(sci_idiv(i64::MIN, -1), 0); }, "overflow");
    check_err(&|| { assert_eq!(sci_irem(10, 0), 0); }, "remainder by zero");

    // Null pointers across Vec, Mat, Tuple
    check_err(&|| { assert_eq!(sci_vec_get(std::ptr::null_mut(), 0), 0.0); }, "null");
    check_err(&|| { sci_vec_set(std::ptr::null_mut(), 0, 1.0); }, "null");
    check_err(&|| { assert_eq!(sci_mat_get(std::ptr::null_mut(), 0, 0), 0.0); }, "null");
    check_err(&|| { sci_mat_set(std::ptr::null_mut(), 0, 0, 1.0); }, "null");
    check_err(&|| { assert_eq!(sci_tuple_get_i64(std::ptr::null_mut(), 0), 0); }, "null");

    // Negative / overflow allocations
    check_err(&|| {
        let v = sci_vec_new(-5);
        sci_release(v as *mut u8);
    }, "negative");
    check_err(&|| {
        let m = sci_mat_new(i64::MAX, i64::MAX);
        sci_release(m as *mut u8);
    }, "allocation limit");

    // OOB vector/matrix/tuple indexing & slicing & cross & shape mismatches
    let v2 = SciVec::from_vec(vec![1.0, 2.0]);
    let v3 = SciVec::from_vec(vec![1.0, 2.0, 3.0]);
    let m23 = sci_mat_new(2, 3);
    let m32 = sci_mat_new(3, 2);
    let tup = sci_tuple_new(1);

    check_err(&|| { assert_eq!(sci_vec_get(v2, 5), 0.0); }, "out of bounds");
    check_err(&|| { assert_eq!(sci_vec_get(v2, -3), 0.0); }, "out of bounds");
    check_err(&|| { sci_vec_set(v2, 2, 9.0); }, "out of bounds");
    check_err(&|| {
        let s = sci_vec_slice(v2, 0, 1, 10, 1, 0);
        sci_release(s as *mut u8);
    }, "slice bounds");
    check_err(&|| {
        let c = sci_vec_cross(v2, v3);
        sci_release(c as *mut u8);
    }, "3-element");
    check_err(&|| {
        let r = sci_vec_add(v2, v3);
        sci_release(r as *mut u8);
    }, "length mismatch");
    check_err(&|| { assert_eq!(sci_mat_get(m23, 2, 0), 0.0); }, "out of bounds");
    check_err(&|| { assert_eq!(sci_mat_get(m23, 0, -4), 0.0); }, "out of bounds");
    check_err(&|| {
        let r = sci_mat_add(m23, m32);
        sci_release(r as *mut u8);
    }, "shape mismatch");
    check_err(&|| { assert_eq!(sci_tuple_get_i64(tup, 5), 0); }, "out of bounds");

    sci_release(v2 as *mut u8);
    sci_release(v3 as *mut u8);
    sci_release(m23 as *mut u8);
    sci_release(m32 as *mut u8);
    sci_release(tup as *mut u8);
    assert_eq!(sci_live_objects(), 0, "no RC objects leaked during error capture");
}

#[test]
fn repr_c_layout_offsets_match_raw_memory_and_trap_helpers() {
    reset_live_objects();

    // 1. SciVec repr(C) raw field offsets
    let v = sci_vec_new(0);
    sci_vec_push(v, 10.5);
    sci_vec_push(v, 20.5);
    sci_vec_push(v, 30.5);
    unsafe {
        let base = v as *const u8;
        let cnt = *(base.offset(RC_HEADER_COUNT_OFFSET as isize) as *const usize);
        let ptr = *(base.offset(SCI_VEC_PTR_OFFSET as isize) as *const *const f64);
        let len = *(base.offset(SCI_VEC_LEN_OFFSET as isize) as *const usize);
        assert_eq!(cnt, 1);
        assert_eq!(len, 3);
        assert_eq!(*ptr.add(0), 10.5);
        assert_eq!(*ptr.add(1), 20.5);
        assert_eq!(*ptr.add(2), 30.5);
    }

    // 2. SciMat repr(C) raw field offsets (column-major)
    let m = sci_mat_new(2, 3);
    sci_mat_set(m, 1, 2, 77.25);
    unsafe {
        let base = m as *const u8;
        let ptr = *(base.offset(SCI_MAT_PTR_OFFSET as isize) as *const *const f64);
        let rows = *(base.offset(SCI_MAT_ROWS_OFFSET as isize) as *const usize);
        let cols = *(base.offset(SCI_MAT_COLS_OFFSET as isize) as *const usize);
        assert_eq!(rows, 2);
        assert_eq!(cols, 3);
        // col 2, row 1 -> index 2 * 2 + 1 = 5
        assert_eq!(*ptr.add(5), 77.25);
    }

    // 3. SciTuple repr(C) raw field offsets
    let t = sci_tuple_new(3);
    sci_tuple_set_f64(t, 0, -3.5);
    sci_tuple_set_i64(t, 1, 123456);
    sci_tuple_set_bool(t, 2, 1);
    unsafe {
        let base = t as *const u8;
        let slots_ptr = *(base.offset(SCI_TUPLE_SLOTS_PTR_OFFSET as isize) as *const *const u64);
        let len = *(base.offset(SCI_TUPLE_LEN_OFFSET as isize) as *const usize);
        assert_eq!(len, 3);
        assert_eq!(f64::from_bits(*slots_ptr.add(0)), -3.5);
        assert_eq!(*slots_ptr.add(1) as i64, 123456);
        assert_eq!(*slots_ptr.add(2), 1);
    }

    // 4. Cold trap helpers capture accurate error strings without crashing
    let trap_cases: [(fn(), &str); 9] = [
        (|| sci_oob_error(9, 3, 0), "vector"),
        (|| sci_oob_error(-4, 2, 1), "matrix row"),
        (|| sci_oob_error(5, 2, 2), "matrix column"),
        (|| sci_null_ptr_error(0), "null vector"),
        (|| sci_null_ptr_error(1), "null matrix"),
        (|| sci_null_ptr_error(2), "null tuple"),
        (|| sci_shape_mismatch_error(2, 5, 0), "vector length mismatch"),
        (|| sci_shape_mismatch_error(2, 3, 1), "matrix row mismatch"),
        (|| sci_shape_mismatch_error(4, 1, 2), "matrix column mismatch"),
    ];
    for (f, needle) in trap_cases {
        begin_runtime_capture();
        f();
        let err = end_runtime_capture().expect("expected captured runtime error");
        assert!(err.contains(needle), "expected `{needle}` in `{err}`");
    }

    sci_release(v as *mut u8);
    sci_release(m as *mut u8);
    sci_release(t as *mut u8);
    assert_eq!(sci_live_objects(), 0);
}


#[test]
fn growable_vec_and_obj_vec_operations_zero_leaks() {
    reset_live_objects();

    // Numeric SciVec: push, pop (Some/None), extend (incl. self-extend), insert, remove, reverse, clear, concat
    let v = SciVec::from_vec(vec![10.0, 20.0]);
    sci_vec_push(v, 30.0);
    sci_vec_insert(v, 0, 5.0);
    sci_vec_insert(v, -1, 25.0);
    unsafe {
        assert_eq!((*v).as_slice(), &[5.0, 10.0, 20.0, 25.0, 30.0]);
    }
    let rem = sci_vec_remove(v, -2);
    assert_eq!(rem, 25.0);
    sci_vec_reverse(v);
    unsafe {
        assert_eq!((*v).as_slice(), &[30.0, 20.0, 10.0, 5.0]);
    }
    let p1 = sci_vec_pop(v, 0);
    assert_eq!(sci_tuple_get_i64(p1, 0), 1);
    assert_eq!(sci_tuple_get_f64(p1, 1), 5.0);
    sci_release(p1 as *mut u8);

    // Self-extend must not alias UB
    sci_vec_extend(v, v);
    unsafe {
        assert_eq!((*v).as_slice(), &[30.0, 20.0, 10.0, 30.0, 20.0, 10.0]);
    }
    sci_vec_clear(v);
    assert_eq!(sci_vec_len(v), 0);
    let p_none = sci_vec_pop(v, 0);
    assert_eq!(sci_tuple_get_i64(p_none, 0), 0);
    sci_release(p_none as *mut u8);
    sci_release(v as *mut u8);

    // SciObjVec (RC strings): push, pop, insert, remove, extend (incl. self-extend), reverse, clear, concat
    let ov = sci_obj_vec_new(0, 1);
    let s_a = sci_str_new(b"a".as_ptr(), 1);
    let s_b = sci_str_new(b"b".as_ptr(), 1);
    let s_c = sci_str_new(b"c".as_ptr(), 1);
    sci_obj_vec_push(ov, s_a as *mut u8);
    sci_obj_vec_push(ov, s_c as *mut u8);
    sci_obj_vec_insert(ov, 1, s_b as *mut u8);
    assert_eq!(sci_obj_vec_len(ov), 3);
    sci_obj_vec_reverse(ov);
    let popped = sci_obj_vec_pop(ov);
    assert_eq!(sci_tuple_get_i64(popped, 0), 1);
    let got_a = sci_tuple_get_ptr(popped, 1) as *mut SciStr;
    assert_eq!(sci_str_eq(got_a, s_a), 1);
    sci_release(got_a as *mut u8);
    sci_release(popped as *mut u8);

    sci_obj_vec_extend(ov, ov);
    assert_eq!(sci_obj_vec_len(ov), 4);
    let removed = sci_obj_vec_remove(ov, 0);
    assert_eq!(sci_str_eq(removed as *mut SciStr, s_c), 1);
    sci_release(removed);

    let outer_list = sci_obj_vec_new(2, 1);
    sci_obj_vec_set(outer_list, 0, ov as *mut u8);
    sci_obj_vec_set(outer_list, 1, ov as *mut u8);
    let joined = sci_obj_vec_concat(outer_list, 1);
    assert_eq!(sci_obj_vec_len(joined), 6);

    sci_obj_vec_clear(ov);
    let empty_pop = sci_obj_vec_pop(ov);
    assert_eq!(sci_tuple_get_i64(empty_pop, 0), 0);
    sci_release(empty_pop as *mut u8);

    for p in [
        s_a as *mut u8,
        s_b as *mut u8,
        s_c as *mut u8,
        ov as *mut u8,
        outer_list as *mut u8,
        joined as *mut u8,
    ] {
        sci_release(p);
    }
    assert_eq!(sci_live_objects(), 0);
}

#[test]
fn slicing_gather_scatter_mask_and_aliasing_zero_leaks() {
    reset_live_objects();

    // Overlapping slice assignment (aliasing safety)
    let v = SciVec::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let sub = sci_vec_slice(v, 0, 1, 3, 1, 0);
    sci_vec_slice_set(v, 2, 1, 5, 1, 0, sub, 0);
    unsafe {
        assert_eq!((*v).as_slice(), &[1.0, 2.0, 1.0, 2.0, 3.0]);
    }
    // Duplicate index scatter with += (op=1) accumulates sequentially
    let idxs = SciVec::from_vec(vec![0.0, 0.0, -1.0]);
    let vals = SciVec::from_vec(vec![10.0, 5.0, 7.0]);
    sci_vec_scatter(v, idxs, vals, 1);
    unsafe {
        assert_eq!((*v).as_slice(), &[16.0, 2.0, 1.0, 2.0, 10.0]);
    }
    // Mask get and scalar mask assign
    let mask = sci_vec_cmp_scalar(v, 5.0, 4); // > 5.0
    let big = sci_vec_mask_get(v, mask);
    unsafe {
        assert_eq!((*big).as_slice(), &[16.0, 10.0]);
    }
    sci_vec_mask_set_scalar(v, mask, 2.0, 3); // *= 2.0
    unsafe {
        assert_eq!((*v).as_slice(), &[32.0, 2.0, 1.0, 2.0, 20.0]);
    }

    // Matrix builders: eye, outer, diag, block_diag, vstack, hstack
    let id3 = sci_mat_eye(3);
    let dv = sci_mat_diag_to_vec(id3);
    unsafe {
        assert_eq!((*dv).as_slice(), &[1.0, 1.0, 1.0]);
    }
    let dm = sci_mat_diag_from_vec(vals);
    assert_eq!(sci_mat_get(dm, 0, 0), 10.0);
    assert_eq!(sci_mat_get(dm, 2, 2), 7.0);
    assert_eq!(sci_mat_get(dm, 0, 2), 0.0);

    let a = SciVec::from_vec(vec![1.0, 2.0]);
    let b = SciVec::from_vec(vec![3.0, 4.0, 5.0]);
    let op = sci_vec_outer(a, b);
    assert_eq!(sci_mat_get(op, 1, 2), 10.0);

    // Matrix subrange slice & scatter with aliasing
    let m = sci_mat_new(3, 3);
    sci_mat_submat_range_set_scalar(m, 0, 1, 2, 1, 0, 0, 1, 2, 1, 0, 4.0, 0);
    let rows = SciVec::from_vec(vec![0.0, 2.0]);
    let cols = SciVec::from_vec(vec![0.0, 2.0]);
    sci_mat_scatter_scalar(m, rows, cols, 1.0, 1); // += 1.0
    assert_eq!(sci_mat_get(m, 0, 0), 5.0);
    assert_eq!(sci_mat_get(m, 2, 2), 1.0);

    // Error capture edge cases
    begin_runtime_capture();
    let _ = sci_clamp_f64(1.0, 5.0, 2.0);
    assert!(end_runtime_capture().unwrap().contains("clamp bounds"));

    begin_runtime_capture();
    sci_vec_mask_set_scalar(v, a, 1.0, 0);
    assert!(end_runtime_capture().unwrap().contains("boolean mask length"));

    for p in [
        v as *mut u8,
        sub as *mut u8,
        idxs as *mut u8,
        vals as *mut u8,
        mask as *mut u8,
        big as *mut u8,
        id3 as *mut u8,
        dv as *mut u8,
        dm as *mut u8,
        a as *mut u8,
        b as *mut u8,
        op as *mut u8,
        m as *mut u8,
        rows as *mut u8,
        cols as *mut u8,
    ] {
        sci_release(p);
    }
    assert_eq!(sci_live_objects(), 0);
}

#[test]
fn vectorized_ad_runtime_primitives_and_zero_leaks() {
    reset_live_objects();

    // 1. Basis seeding and scalar normalization (including null & k = 0)
    let x = SciVec::from_vec(vec![2.0, 3.0, 5.0]);
    let k = 3i64;
    let basis = sci_vad_basis_vec(x);
    unsafe {
        assert_eq!((*basis).as_slice().len(), 3);
        let e0 = (*basis).as_slice()[0] as *mut SciVec;
        let e1 = (*basis).as_slice()[1] as *mut SciVec;
        let e2 = (*basis).as_slice()[2] as *mut SciVec;
        assert_eq!((*e0).as_slice(), &[1.0, 0.0, 0.0]);
        assert_eq!((*e1).as_slice(), &[0.0, 1.0, 0.0]);
        assert_eq!((*e2).as_slice(), &[0.0, 0.0, 1.0]);
    }

    let z_from_null = sci_vad_scalar_to_vec(std::ptr::null_mut(), k);
    let z_empty = sci_vad_scalar_to_vec(std::ptr::null_mut(), 0);
    unsafe {
        assert_eq!((*z_from_null).as_slice(), &[0.0, 0.0, 0.0]);
        assert_eq!((*z_empty).as_slice(), &[] as &[f64]);
    }

    // 2. Scalar vectorized arithmetic + null collapsing
    let dx0 = sci_vad_vec_get(basis, 0, k);
    let dx1 = sci_vad_vec_get(basis, 1, k);
    let dx2 = sci_vad_vec_get(basis, 2, k);
    let sum01 = sci_vad_add(dx0, dx1, k);
    let diff = sci_vad_sub(sum01, dx2, k);
    let neg = sci_vad_neg(diff, k);
    let scaled = sci_vad_scale_f64(dx0, 4.0, k);
    let scaled_zero = sci_vad_scale_f64(dx0, 0.0, k);
    assert!(scaled_zero.is_null(), "scaling by 0.0 must collapse to null");
    let div_s = sci_vad_div_f64(scaled, 2.0, k);
    let lincomb = sci_vad_lincomb2(3.0, dx0, 2.0, dx1, k);
    let quot = sci_vad_div(2.0, dx0, 4.0, dx1, k); // (4*dx0 - 2*dx1)/16 = [0.25, -0.125, 0]
    let powd = sci_vad_pow_deriv(2.0, dx0, 3.0, dx1, k); // [3*4, 8*ln(2), 0]
    let absd = sci_vad_abs_deriv(-2.0, dx0, k);
    let hypd = sci_vad_hypot(3.0, dx0, 4.0, dx1, k); // [3/5, 4/5, 0]
    let atan2d = sci_vad_atan2(4.0, dx1, 3.0, dx0, k); // [-4/25, 3/25, 0]
    let cbrtd = sci_vad_cbrt(8.0, dx2, k); // [0, 0, 1/12]
    let clampd = sci_vad_clamp_f64(5.0, dx0, 0.0, dx1, 4.0, dx2, k); // x > hi -> dhi = dx2

    unsafe {
        assert_eq!((*diff).as_slice(), &[1.0, 1.0, -1.0]);
        assert_eq!((*neg).as_slice(), &[-1.0, -1.0, 1.0]);
        assert_eq!((*div_s).as_slice(), &[2.0, 0.0, 0.0]);
        assert_eq!((*lincomb).as_slice(), &[3.0, 2.0, 0.0]);
        assert_eq!((*quot).as_slice(), &[0.25, -0.125, 0.0]);
        assert!(((*powd).as_slice()[0] - 12.0).abs() < 1e-12);
        assert!(((*powd).as_slice()[1] - 8.0 * 2.0_f64.ln()).abs() < 1e-12);
        assert_eq!((*absd).as_slice(), &[-1.0, 0.0, 0.0]);
        assert!(((*hypd).as_slice()[0] - 0.6).abs() < 1e-12);
        assert!(((*hypd).as_slice()[1] - 0.8).abs() < 1e-12);
        assert!(((*atan2d).as_slice()[0] + 0.16).abs() < 1e-12);
        assert!(((*atan2d).as_slice()[1] - 0.12).abs() < 1e-12);
        assert!(((*cbrtd).as_slice()[2] - 1.0 / 12.0).abs() < 1e-12);
        assert_eq!((*clampd).as_slice(), &[0.0, 0.0, 1.0]);
    }

    // 3. Container shadow lifecycle: zero_like, ensure_shadow (partial null lanes), copy, mutate
    let v_primal = SciVec::from_vec(vec![10.0, 20.0, 30.0]);
    let dv = sci_vad_zero_like(v_primal as *mut u8, k);
    sci_vad_vec_set(dv, 1, lincomb, k);
    let dv_copy = sci_vad_copy(dv, k);
    sci_vad_vec_set(dv_copy, 0, dx2, k);
    let got_orig_0 = sci_vad_vec_get(dv, 0, k);
    let got_orig_1 = sci_vad_vec_get(dv, 1, k);
    let got_copy_0 = sci_vad_vec_get(dv_copy, 0, k);
    assert!(got_orig_0.is_null(), "copy must not mutate original lanes");
    unsafe {
        assert_eq!((*got_orig_1).as_slice(), &[3.0, 2.0, 0.0]);
        assert_eq!((*got_copy_0).as_slice(), &[0.0, 0.0, 1.0]);
    }

    // Partial-null ensure_shadow fills missing lanes in-place
    let partial = sci_obj_vec_new(k, 1);
    let ensured = sci_vad_ensure_shadow(v_primal as *mut u8, partial, k);
    assert_eq!(ensured, partial);
    sci_vad_vec_set(ensured, 2, dx0, k);
    let got_ensured_2 = sci_vad_vec_get(ensured, 2, k);
    unsafe {
        assert_eq!((*got_ensured_2).as_slice(), &[1.0, 0.0, 0.0]);
    }

    // 4. Tuple and Mat vectorized ops
    let tup = sci_tuple_new(2);
    let dtup = sci_vad_zero_like(tup as *mut u8, k);
    sci_vad_tuple_set_f64(dtup, 0, lincomb, k);
    sci_vad_tuple_set_ptr(dtup, 1, dv, k);
    let tf0 = sci_vad_tuple_get_f64(dtup, 0, k);
    let tp1 = sci_vad_tuple_get_ptr(dtup, 1, k);
    let tp1_elem1 = sci_vad_vec_get(tp1, 1, k);
    unsafe {
        assert_eq!((*tf0).as_slice(), &[3.0, 2.0, 0.0]);
        assert_eq!((*tp1_elem1).as_slice(), &[3.0, 2.0, 0.0]);
    }

    let m_primal = sci_mat_new(2, 2);
    let dm = sci_vad_zero_like(m_primal as *mut u8, k);
    sci_vad_mat_set(dm, 1, 0, dx1, k);
    sci_vad_mat_set(dm, 0, 1, dx2, k);
    let msum = sci_vad_mat_sum(dm, k);
    unsafe {
        assert_eq!((*msum).as_slice(), &[0.0, 1.0, 1.0]);
    }

    for p in [
        x as *mut u8,
        basis as *mut u8,
        z_from_null as *mut u8,
        z_empty as *mut u8,
        dx0 as *mut u8,
        dx1 as *mut u8,
        dx2 as *mut u8,
        sum01 as *mut u8,
        diff as *mut u8,
        neg as *mut u8,
        scaled as *mut u8,
        div_s as *mut u8,
        lincomb as *mut u8,
        quot as *mut u8,
        powd as *mut u8,
        absd as *mut u8,
        hypd as *mut u8,
        atan2d as *mut u8,
        cbrtd as *mut u8,
        clampd as *mut u8,
        v_primal as *mut u8,
        dv as *mut u8,
        dv_copy as *mut u8,
        got_orig_1 as *mut u8,
        got_copy_0 as *mut u8,
        partial as *mut u8,
        ensured as *mut u8,
        got_ensured_2 as *mut u8,
        tup as *mut u8,
        dtup as *mut u8,
        tf0 as *mut u8,
        tp1 as *mut u8,
        tp1_elem1 as *mut u8,
        m_primal as *mut u8,
        dm as *mut u8,
        msum as *mut u8,
    ] {
        sci_release(p);
    }
    assert_eq!(sci_live_objects(), 0, "vectorized AD runtime ops must have zero RC leaks");
}
