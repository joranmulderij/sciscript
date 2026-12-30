//! End-to-end JIT tests for `std.time`.

use sciscript_driver::{check_source, run_source};

fn run_ok(name: &str, src: &str) {
    let checked = check_source(name, src);
    assert!(
        !checked.diags.has_errors(),
        "static analysis errors in `{name}`:\n{}",
        checked.diags.render_all(&checked.sources)
    );
    run_source(name, src).unwrap_or_else(|e| panic!("JIT execution failed for `{name}`: {e}"));
}

#[test]
fn std_time_duration_and_instant_e2e() {
    run_ok(
        "time_duration_instant.sci",
        r#"
use std.time
use std.time.{Duration, Instant}

fn main() {
    let d1 = Duration.from_secs(1.5)
    assert abs(d1.secs - 1.5) < 1e-12
    assert abs(d1.ms() - 1500.0) < 1e-9
    assert abs(d1.us() - 1.5e6) < 1e-6
    assert abs(d1.ns() - 1.5e9) < 1e-3
    assert d1.format() == "1.500 s"

    let d2 = Duration.from_ms(12.5)
    assert abs(d2.secs - 0.0125) < 1e-12
    assert d2.format() == "12.50 ms"

    let t0 = Instant.now()
    time.sleep(0.015)
    let t1 = Instant.now()

    let dt = t1.since(t0)
    assert dt.secs >= 0.010
    assert dt.ms() >= 10.0

    let elapsed = t0.elapsed()
    assert elapsed.secs >= dt.secs

    // Reversed `since` clamps to 0.0
    let clamped = t0.since(t1)
    assert clamped.secs == 0.0
}
"#,
    );
}

#[test]
fn std_time_measure_and_timed_e2e() {
    run_ok(
        "time_measure_timed.sci",
        r#"
use std.time.{measure, timed, sleep}

fn work(n: int) -> int {
    var s = 0
    for i in 1..=n {
        s = s + i
    }
    s
}

fn main() {
    let (sum, dt) = measure(|| {
        sleep(0.01)
        work(100)
    })
    assert sum == 5050
    assert dt.secs >= 0.005

    let (val, dt2) = measure(|| 3.25 * 4.0)
    assert abs(val - 13.0) < 1e-12
    assert dt2.secs >= 0.0

    let res = timed("work(50)", || work(50))
    assert res == 1275
}
"#,
    );
}

#[test]
fn std_time_bench_e2e() {
    run_ok(
        "time_bench.sci",
        r#"
use std.time.{bench, sleep}

fn dot_work(n: int) -> float {
    var acc = 0.0
    for i in 0..n {
        acc = acc + (i as float) * 0.5
    }
    acc
}

fn main() {
    // Default arguments (runs = 10, warmup = 1)
    let b_default = bench(|| dot_work(200))
    assert b_default.runs == 10
    assert b_default.min >= 0.0
    assert b_default.min <= b_default.median
    assert b_default.median <= b_default.max
    assert b_default.min <= b_default.mean
    assert b_default.mean <= b_default.max
    assert b_default.std >= 0.0

    // Custom runs and warmup with a measurable sleep
    let b_sleep = bench(|| { sleep(0.005); 1 }, runs: 3, warmup: 1)
    assert b_sleep.runs == 3
    assert b_sleep.min >= 0.003
    assert b_sleep.max >= b_sleep.min

    // Single run -> std == 0.0
    let b_one = bench(|| dot_work(50), runs: 1, warmup: 0)
    assert b_one.runs == 1
    assert b_one.std == 0.0
    assert abs(b_one.min - b_one.max) < 1e-15

    let s = b_sleep.summary("sleep_5ms")
    assert s.len() > 0
}
"#,
    );
}

#[test]
fn std_time_named_fn_captures_and_qualified_calls_e2e() {
    run_ok(
        "time_captures_and_named.sci",
        r#"
use std.time

fn compute_answer() -> int {
    42
}

fn main() {
    // Named function (no closure)
    let (ans, dt) = time.measure(compute_answer)
    assert ans == 42
    assert dt.secs >= 0.0

    let ans2 = time.timed("compute_answer", compute_answer)
    assert ans2 == 42

    let b_named = time.bench(compute_answer, runs: 4, warmup: 1)
    assert b_named.runs == 4

    // Closure capturing local immutable & mutable variables
    let factor = 7
    var calls = 0
    let (prod, _) = time.measure(|| {
        calls = calls + 1
        6 * factor
    })
    assert prod == 42
    assert calls == 1

    // Verify exact invocation count = warmup (2) + runs (5) = 7
    var bench_calls = 0
    let b_cap = time.bench(|| {
        bench_calls = bench_calls + 1
        bench_calls * factor
    }, runs: 5, warmup: 2)
    assert b_cap.runs == 5
    assert bench_calls == 7
}
"#,
    );
}

