//! Pure-Rust signal processing, statistics, and PCG64 RNG for SciScript (`std.signal`, `std.stats`).

/// Single-sided discrete Fourier transform magnitude spectrum of real signal `x`.
pub fn fft_mag(x: &[f64]) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let n = x.len();
    let half = n / 2 + 1;
    let mut mags = vec![0.0; half];
    for (k, mag) in mags.iter_mut().enumerate() {
        let mut re = 0.0;
        let mut im = 0.0;
        let angle_step = -std::f64::consts::TAU * (k as f64) / (n.max(1) as f64);
        for (j, &xj) in x.iter().enumerate() {
            let a = angle_step * (j as f64);
            re += xj * a.cos();
            im += xj * a.sin();
        }
        *mag = (re * re + im * im).sqrt();
    }
    mags
}

/// Arithmetic mean of a slice (`0.0` for empty input).
pub fn mean(s: &[f64]) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    s.iter().sum::<f64>() / (s.len() as f64)
}

/// Sample standard deviation (Bessel-corrected, `n - 1` denominator).
pub fn std_dev(s: &[f64]) -> f64 {
    if s.len() < 2 {
        return 0.0;
    }
    let m = mean(s);
    let var = s.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / ((s.len() - 1) as f64);
    var.sqrt()
}

/// Deterministic PCG32-backed pseudorandom number generator.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    inc: u64,
}

impl Rng {
    pub fn from_seed(seed: i64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: 0xda3e39cb94b95bdb,
        };
        let _ = rng.next_u32();
        rng.state = rng.state.wrapping_add(seed as u64);
        let _ = rng.next_u32();
        rng
    }

    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6364136223846793005)
            .wrapping_add(self.inc | 1);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    pub fn next_f64(&mut self) -> f64 {
        let a = self.next_u32() as u64;
        let b = self.next_u32() as u64;
        let bits = ((a << 21) ^ b) & ((1u64 << 53) - 1);
        (bits as f64) / ((1u64 << 53) as f64)
    }

    pub fn next_normal(&mut self, mean: f64, std: f64) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let z0 = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        mean + std * z0
    }

    pub fn normal_vec(&mut self, mean: f64, std: f64, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.next_normal(mean, std)).collect()
    }
}

// ============================================================================
// C ABI Exports & JIT Symbol Table (`signal.sci`, `stats.sci`, `rng.sci`)
// ============================================================================

use sciscript_rt::{sci_runtime_error, SciVec};

#[unsafe(no_mangle)]
pub extern "C" fn sci_fft_mag(v: *mut SciVec) -> *mut SciVec {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `fft_mag`");
        return SciVec::from_vec(Vec::new());
    }
    SciVec::from_vec(fft_mag(unsafe { (*v).as_slice() }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_stats_mean(v: *mut SciVec) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `stats.mean`");
        return 0.0;
    }
    mean(unsafe { (*v).as_slice() })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_stats_std(v: *mut SciVec) -> f64 {
    if v.is_null() {
        sci_runtime_error("null vector pointer in `stats.std`");
        return 0.0;
    }
    std_dev(unsafe { (*v).as_slice() })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_rng_new(seed: i64) -> *mut Rng {
    Box::into_raw(Box::new(Rng::from_seed(seed)))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_rng_free(rng: *mut Rng) {
    if !rng.is_null() {
        unsafe { drop(Box::from_raw(rng)) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_rng_normal_vec(rng: *mut Rng, mean: f64, std: f64, n: i64) -> *mut SciVec {
    if rng.is_null() {
        sci_runtime_error("null Rng pointer in `normal_vec`");
        return SciVec::from_vec(Vec::new());
    }
    if n < 0 {
        sci_runtime_error(&format!("negative sample count {n} in `normal_vec`"));
        return SciVec::from_vec(Vec::new());
    }
    let r = unsafe { &mut *rng };
    SciVec::from_vec(r.normal_vec(mean, std, (n as usize).min(64 * 1024 * 1024)))
}

pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_fft_mag", sci_fft_mag as *const u8),
        ("sci_stats_mean", sci_stats_mean as *const u8),
        ("sci_stats_std", sci_stats_std as *const u8),
        ("sci_rng_new", sci_rng_new as *const u8),
        ("sci_rng_free", sci_rng_free as *const u8),
        ("sci_rng_normal_vec", sci_rng_normal_vec as *const u8),
    ]
}
