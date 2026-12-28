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
    let t = sci_tuple_new(4);
    let s = sci_str_new(b"tag".as_ptr(), 3);
    sci_tuple_set_i64(t, 0, -999);
    sci_tuple_set_f64(t, 1, 2.718281828);
    sci_tuple_set_ptr(t, 2, s as *mut u8);
    sci_tuple_set_bool(t, 3, 1);

    assert_eq!(sci_tuple_get_i64(t, 0), -999);
    assert!((sci_tuple_get_f64(t, 1) - 2.718281828).abs() < 1e-12);
    let ptr_back = sci_tuple_get_ptr(t, 2) as *mut SciStr;
    assert_eq!(ptr_back, s);
    assert_eq!(sci_tuple_get_bool(t, 3), 1);
    unsafe {
        assert_eq!((&*ptr_back).as_str(), "tag");
        drop(Box::from_raw(s));
        drop(Box::from_raw(t));
    }
}

#[test]
fn sci_vec_cow_clone_negative_indexing_and_ops() {
    let v1 = sci_vec_new(3);
    assert_eq!(sci_vec_len(v1), 3);
    sci_vec_set(v1, 0, 10.0);
    sci_vec_set(v1, 1, 20.0);
    sci_vec_set(v1, -1, 30.0);

    assert_eq!(sci_vec_get(v1, 0), 10.0);
    assert_eq!(sci_vec_get(v1, -1), 30.0);
    assert_eq!(sci_vec_get(v1, -3), 10.0);

    let v2 = sci_vec_clone(v1);
    sci_vec_set(v2, 1, 99.0);
    assert_eq!(sci_vec_get(v1, 1), 20.0, "mutating clone must not mutate original");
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
        for p in [v1, v2, add, sub, mul, div, scaled, shifted, powed] {
            drop(Box::from_raw(p));
        }
    }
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
    for op in 0..=8 {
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
