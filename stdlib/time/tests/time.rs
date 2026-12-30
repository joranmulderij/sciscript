//! Unit and C-ABI tests for `sciscript-time` (`std.time`).

use sciscript_rt::{SciStr, SciVec};
use sciscript_time::{
    compute_bench_stats, format_bench_summary, format_duration, jit_symbols, now_ns,
    sci_time_bench_summary, sci_time_format_duration, sci_time_now_ns, sci_time_samples_max,
    sci_time_samples_mean, sci_time_samples_median, sci_time_samples_min, sci_time_samples_std,
    sci_time_sleep, sleep_secs,
};

#[test]
fn now_ns_is_monotonic_and_advances_across_sleep() {
    let t0 = now_ns();
    sleep_secs(0.015);
    let t1 = now_ns();
    assert!(t1 >= t0, "monotonic clock went backwards: t0={t0}, t1={t1}");
    let elapsed_ms = ((t1 - t0) as f64) * 1e-6;
    assert!(
        elapsed_ms >= 10.0,
        "expected >= 10 ms after 15 ms sleep, got {elapsed_ms:.3} ms"
    );
}

#[test]
fn sleep_secs_ignores_non_positive_and_non_finite() {
    let t0 = now_ns();
    sleep_secs(0.0);
    sleep_secs(-1.0);
    sleep_secs(f64::NAN);
    sleep_secs(f64::INFINITY);
    sleep_secs(f64::NEG_INFINITY);
    let elapsed_ms = ((now_ns() - t0) as f64) * 1e-6;
    assert!(
        elapsed_ms < 50.0,
        "non-positive/non-finite sleep should be a no-op, took {elapsed_ms:.3} ms"
    );
}

#[test]
fn format_duration_uses_adaptive_units() {
    assert_eq!(format_duration(0.0), "0.00 ns");
    assert_eq!(format_duration(250e-9), "250.00 ns");
    assert_eq!(format_duration(12.5e-6), "12.50 µs");
    assert_eq!(format_duration(42.25e-3), "42.25 ms");
    assert_eq!(format_duration(1.5), "1.500 s");
    assert_eq!(format_duration(125.5), "2m 5.50s");
    assert_eq!(format_duration(-0.005), "-5.00 ms");
    assert!(format_duration(f64::NAN).contains("NaN"));
}

#[test]
fn compute_bench_stats_handles_empty_single_odd_and_even_samples() {
    let empty = compute_bench_stats(&[]);
    assert_eq!(empty.min, 0.0);
    assert_eq!(empty.max, 0.0);
    assert_eq!(empty.mean, 0.0);
    assert_eq!(empty.median, 0.0);
    assert_eq!(empty.std, 0.0);

    let single = compute_bench_stats(&[0.25]);
    assert_eq!(single.min, 0.25);
    assert_eq!(single.max, 0.25);
    assert_eq!(single.mean, 0.25);
    assert_eq!(single.median, 0.25);
    assert_eq!(single.std, 0.0);

    // Odd count (unsorted): [1.0, 2.0, 3.0, 4.0, 5.0]
    let odd = compute_bench_stats(&[4.0, 1.0, 5.0, 2.0, 3.0]);
    assert!((odd.min - 1.0).abs() < 1e-12);
    assert!((odd.max - 5.0).abs() < 1e-12);
    assert!((odd.mean - 3.0).abs() < 1e-12);
    assert!((odd.median - 3.0).abs() < 1e-12);
    // Sample variance of [1,2,3,4,5] = 10 / 4 = 2.5 -> std = sqrt(2.5)
    assert!((odd.std - 2.5_f64.sqrt()).abs() < 1e-12);

    // Even count (unsorted): [1.0, 2.0, 4.0, 9.0] -> median = 3.0, mean = 4.0
    let even = compute_bench_stats(&[9.0, 1.0, 4.0, 2.0]);
    assert!((even.min - 1.0).abs() < 1e-12);
    assert!((even.max - 9.0).abs() < 1e-12);
    assert!((even.mean - 4.0).abs() < 1e-12);
    assert!((even.median - 3.0).abs() < 1e-12);
}

#[test]
fn format_bench_summary_includes_label_runs_and_stats() {
    let s = format_bench_summary("FEM solve", 10, 0.015, 0.014, 0.013, 0.018, 0.001);
    assert!(s.starts_with("FEM solve (10 runs): "));
    assert!(s.contains("mean=15.00 ms"));
    assert!(s.contains("median=14.00 ms"));
    assert!(s.contains("min=13.00 ms"));
    assert!(s.contains("max=18.00 ms"));
    assert!(s.contains("std=1.00 ms"));

    let unnamed = format_bench_summary("", 5, 1e-6, 1e-6, 1e-6, 1e-6, 0.0);
    assert!(unnamed.starts_with("bench (5 runs): "));
}

#[test]
fn c_abi_exports_and_jit_symbols_work() {
    let t0 = sci_time_now_ns();
    sci_time_sleep(0.002);
    let t1 = sci_time_now_ns();
    assert!(t1 >= t0);

    let fmt_ptr = sci_time_format_duration(0.0125);
    assert!(!fmt_ptr.is_null());
    let fmt_str = unsafe { (*fmt_ptr).as_str() };
    assert_eq!(fmt_str, "12.50 ms");

    let v = SciVec::from_vec(vec![0.03, 0.01, 0.02, 0.04]);
    assert!((sci_time_samples_min(v) - 0.01).abs() < 1e-12);
    assert!((sci_time_samples_max(v) - 0.04).abs() < 1e-12);
    assert!((sci_time_samples_mean(v) - 0.025).abs() < 1e-12);
    assert!((sci_time_samples_median(v) - 0.025).abs() < 1e-12);
    assert!(sci_time_samples_std(v) > 0.0);

    let lbl = SciStr::from_string("kernel".to_owned());
    let summary_ptr = sci_time_bench_summary(lbl, 4, 0.025, 0.025, 0.01, 0.04, 0.0129);
    assert!(!summary_ptr.is_null());
    let summary = unsafe { (*summary_ptr).as_str() };
    assert!(summary.contains("kernel (4 runs)"));

    let syms = jit_symbols();
    assert_eq!(syms.len(), 9);
    for (_, ptr) in syms {
        assert!(!ptr.is_null());
    }
}
