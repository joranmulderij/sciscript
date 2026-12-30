//! Monotonic wall-clock timing, duration formatting, and benchmark statistics for SciScript (`std.time`).

use sciscript_rt::{sci_runtime_error, SciStr, SciVec};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Returns monotonic nanoseconds elapsed since the process-local epoch.
pub fn now_ns() -> i64 {
    let elapsed = EPOCH.get_or_init(Instant::now).elapsed().as_nanos();
    elapsed.min(i64::MAX as u128) as i64
}

/// Sleeps the current thread for `secs` seconds (no-op for non-positive or non-finite values).
pub fn sleep_secs(secs: f64) {
    if secs.is_finite() && secs > 0.0 {
        std::thread::sleep(Duration::from_secs_f64(secs));
    }
}

/// Formats a duration in seconds using adaptive units (`ns`, `µs`, `ms`, `s`, or `m s`).
pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() {
        return secs.to_string();
    }
    let sign = if secs < 0.0 { "-" } else { "" };
    let abs = secs.abs();
    if abs == 0.0 {
        format!("{sign}0.00 ns")
    } else if abs < 1e-6 {
        format!("{sign}{:.2} ns", abs * 1e9)
    } else if abs < 1e-3 {
        format!("{sign}{:.2} µs", abs * 1e6)
    } else if abs < 1.0 {
        format!("{sign}{:.2} ms", abs * 1e3)
    } else if abs < 60.0 {
        format!("{sign}{abs:.3} s")
    } else {
        let mins = (abs / 60.0).floor() as u64;
        let rem = abs - (mins as f64) * 60.0;
        format!("{sign}{mins}m {rem:.2}s")
    }
}

/// Summary statistics over a slice of timing samples (in seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchStats {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub median: f64,
    pub std: f64,
}

/// Computes `min`, `max`, `mean`, `median`, and sample `std` for a slice of durations.
pub fn compute_bench_stats(samples: &[f64]) -> BenchStats {
    if samples.is_empty() {
        return BenchStats {
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            median: 0.0,
            std: 0.0,
        };
    }

    let mut sorted: Vec<f64> = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let n = sorted.len();
    let min = sorted[0];
    let max = sorted[n - 1];
    let mean = sorted.iter().sum::<f64>() / (n as f64);
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let std = if n < 2 {
        0.0
    } else {
        let var = sorted.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / ((n - 1) as f64);
        var.sqrt()
    };

    BenchStats {
        min,
        max,
        mean,
        median,
        std,
    }
}

/// Formats a human-readable single-line benchmark summary.
pub fn format_bench_summary(
    label: &str,
    runs: i64,
    mean: f64,
    median: f64,
    min: f64,
    max: f64,
    std: f64,
) -> String {
    let prefix = if label.is_empty() {
        format!("bench ({runs} runs)")
    } else {
        format!("{label} ({runs} runs)")
    };
    format!(
        "{prefix}: mean={}, median={}, min={}, max={}, std={}",
        format_duration(mean),
        format_duration(median),
        format_duration(min),
        format_duration(max),
        format_duration(std),
    )
}

// ============================================================================
// C ABI Exports & JIT Symbol Table (`stdlib/time/time.sci`)
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_now_ns() -> i64 {
    now_ns()
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_sleep(secs: f64) {
    sleep_secs(secs);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_format_duration(secs: f64) -> *mut SciStr {
    SciStr::from_string(format_duration(secs))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_samples_min(v: *mut SciVec) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `time.bench`");
        return 0.0;
    }
    compute_bench_stats(unsafe { (*v).as_slice() }).min
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_samples_max(v: *mut SciVec) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `time.bench`");
        return 0.0;
    }
    compute_bench_stats(unsafe { (*v).as_slice() }).max
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_samples_mean(v: *mut SciVec) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `time.bench`");
        return 0.0;
    }
    compute_bench_stats(unsafe { (*v).as_slice() }).mean
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_samples_median(v: *mut SciVec) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `time.bench`");
        return 0.0;
    }
    compute_bench_stats(unsafe { (*v).as_slice() }).median
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_samples_std(v: *mut SciVec) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `time.bench`");
        return 0.0;
    }
    compute_bench_stats(unsafe { (*v).as_slice() }).std
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_time_bench_summary(
    label: *mut SciStr,
    runs: i64,
    mean: f64,
    median: f64,
    min: f64,
    max: f64,
    std: f64,
) -> *mut SciStr {
    let label_str = if label.is_null() {
        ""
    } else {
        unsafe { (*label).as_str() }
    };
    SciStr::from_string(format_bench_summary(label_str, runs, mean, median, min, max, std))
}

pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_time_now_ns", sci_time_now_ns as *const u8),
        ("sci_time_sleep", sci_time_sleep as *const u8),
        ("sci_time_format_duration", sci_time_format_duration as *const u8),
        ("sci_time_samples_min", sci_time_samples_min as *const u8),
        ("sci_time_samples_max", sci_time_samples_max as *const u8),
        ("sci_time_samples_mean", sci_time_samples_mean as *const u8),
        ("sci_time_samples_median", sci_time_samples_median as *const u8),
        ("sci_time_samples_std", sci_time_samples_std as *const u8),
        ("sci_time_bench_summary", sci_time_bench_summary as *const u8),
    ]
}
