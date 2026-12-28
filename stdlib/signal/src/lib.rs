//! Pure-Rust signal processing, statistics, and PCG64 RNG for SciScript (`std.signal`, `std.stats`).

/// Single-sided discrete Fourier transform magnitude spectrum of real signal `x`.
pub fn fft_mag(x: &[f64]) -> Vec<f64> {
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
        Self {
            state: (seed as u64).wrapping_add(0x853c49e6748fea9b),
            inc: 0xda3e39cb94b95bdb,
        }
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

use sciscript_rt::SciVec;

#[unsafe(no_mangle)]
pub extern "C" fn sci_fft_mag(v: *mut SciVec) -> *mut SciVec {
    SciVec::from_vec(fft_mag(unsafe { (*v).as_slice() }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_stats_mean(v: *mut SciVec) -> f64 {
    mean(unsafe { (*v).as_slice() })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_stats_std(v: *mut SciVec) -> f64 {
    std_dev(unsafe { (*v).as_slice() })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_rng_new(seed: i64) -> *mut Rng {
    Box::into_raw(Box::new(Rng::from_seed(seed)))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_rng_normal_vec(rng: *mut Rng, mean: f64, std: f64, n: i64) -> *mut SciVec {
    let r = unsafe { &mut *rng };
    SciVec::from_vec(r.normal_vec(mean, std, n.max(0) as usize))
}

pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_fft_mag", sci_fft_mag as *const u8),
        ("sci_stats_mean", sci_stats_mean as *const u8),
        ("sci_stats_std", sci_stats_std as *const u8),
        ("sci_rng_new", sci_rng_new as *const u8),
        ("sci_rng_normal_vec", sci_rng_normal_vec as *const u8),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_detects_pure_cosine_bin() {
        let n = 64;
        let x: Vec<f64> = (0..n)
            .map(|i| (std::f64::consts::TAU * 5.0 * (i as f64) / (n as f64)).cos())
            .collect();
        let mags = fft_mag(&x);
        let peak = mags
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(peak, 5);
    }

    #[test]
    fn mean_and_std_are_accurate() {
        let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!((mean(&data) - 5.0).abs() < 1e-12);
        assert!((std_dev(&data) - (32.0_f64 / 7.0).sqrt()).abs() < 1e-12);
    }
}
