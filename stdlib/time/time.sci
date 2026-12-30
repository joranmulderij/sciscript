// Execution timing and lightweight benchmarking (`std.time`).

extern "C" fn sci_time_now_ns() -> int
extern "C" fn sci_time_sleep(secs: float)
extern "C" fn sci_time_format_duration(secs: float) -> str
extern "C" fn sci_time_samples_min(samples: Vec<float, ?>) -> float
extern "C" fn sci_time_samples_max(samples: Vec<float, ?>) -> float
extern "C" fn sci_time_samples_mean(samples: Vec<float, ?>) -> float
extern "C" fn sci_time_samples_median(samples: Vec<float, ?>) -> float
extern "C" fn sci_time_samples_std(samples: Vec<float, ?>) -> float
extern "C" fn sci_time_bench_summary(
    label: str,
    runs: int,
    mean: float,
    median: float,
    min: float,
    max: float,
    std: float,
) -> str

/// Elapsed wall-clock duration stored in seconds.
pub struct Duration {
    /// Duration in seconds.
    pub secs: float
}

impl Duration {
    /// Constructs a duration from seconds.
    pub fn from_secs(secs: float) -> Self {
        Duration { secs: secs }
    }

    /// Constructs a duration from milliseconds.
    pub fn from_ms(ms: float) -> Self {
        Duration { secs: ms * 1e-3 }
    }

    /// Returns the duration in milliseconds.
    pub fn ms(self) -> float {
        self.secs * 1e3
    }

    /// Returns the duration in microseconds.
    pub fn us(self) -> float {
        self.secs * 1e6
    }

    /// Returns the duration in nanoseconds.
    pub fn ns(self) -> float {
        self.secs * 1e9
    }

    /// Formats the duration with adaptive units (`ns`, `µs`, `ms`, `s`, or `m s`).
    pub fn format(self) -> str {
        sci_time_format_duration(self.secs)
    }
}

/// Monotonic clock timestamp for measuring elapsed execution time.
pub struct Instant {
    nanos: int
}

impl Instant {
    /// Captures the current monotonic timestamp.
    pub fn now() -> Self {
        Instant { nanos: sci_time_now_ns() }
    }

    /// Returns the duration elapsed since this timestamp was captured.
    pub fn elapsed(self) -> Duration {
        let now = sci_time_now_ns()
        let diff = now - self.nanos
        if diff <= 0 {
            return Duration { secs: 0.0 }
        }
        Duration { secs: (diff as float) * 1e-9 }
    }

    /// Returns the duration elapsed between `earlier` and `self` (clamped at `0.0`).
    pub fn since(self, earlier: Instant) -> Duration {
        let diff = self.nanos - earlier.nanos
        if diff <= 0 {
            return Duration { secs: 0.0 }
        }
        Duration { secs: (diff as float) * 1e-9 }
    }
}

/// Sleeps the current thread for `secs` seconds.
pub fn sleep(secs: float) {
    sci_time_sleep(secs)
}

/// Executes `f`, returning `(result, elapsed)`.
pub fn measure<T>(f: fn() -> T) -> (T, Duration) {
    let t0 = Instant.now()
    let result = f()
    let dt = t0.elapsed()
    (result, dt)
}

/// Executes `f`, prints `"${label}: ${elapsed.format()}"`, and returns its result.
pub fn timed<T>(label: str, f: fn() -> T) -> T {
    let t0 = Instant.now()
    let result = f()
    let dt = t0.elapsed()
    print("${label}: ${dt.format()}")
    result
}

/// Summary statistics from `time.bench` (all durations in seconds).
pub struct BenchResult {
    /// Number of timed runs.
    pub runs: int
    /// Minimum run duration in seconds.
    pub min: float
    /// Maximum run duration in seconds.
    pub max: float
    /// Arithmetic mean run duration in seconds.
    pub mean: float
    /// Median run duration in seconds.
    pub median: float
    /// Sample standard deviation in seconds (`0.0` when `runs < 2`).
    pub std: float
}

impl BenchResult {
    /// Returns a human-readable single-line summary of the benchmark statistics.
    pub fn summary(self, label: str = "") -> str {
        sci_time_bench_summary(
            label,
            self.runs,
            self.mean,
            self.median,
            self.min,
            self.max,
            self.std,
        )
    }
}

/// Benchmarks `f` over `runs` timed iterations after `warmup` untimed iterations.
pub fn bench<T>(
    f: fn() -> T,
    runs: int = 10,
    warmup: int = 1,
) -> BenchResult {
    for _ in 0..warmup {
        let _ = f()
    }
    let n = if runs > 0 { runs } else { 0 }
    let samples = [for _ in 0..n {
        let t0 = Instant.now()
        let _ = f()
        t0.elapsed().secs
    }]
    BenchResult {
        runs: n,
        min: sci_time_samples_min(samples),
        max: sci_time_samples_max(samples),
        mean: sci_time_samples_mean(samples),
        median: sci_time_samples_median(samples),
        std: sci_time_samples_std(samples),
    }
}
