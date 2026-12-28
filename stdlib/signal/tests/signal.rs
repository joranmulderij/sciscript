use sciscript_rt::SciVec;
use sciscript_signal::{
    fft_mag, mean, sci_fft_mag, sci_rng_new, sci_rng_normal_vec, sci_stats_mean, sci_stats_std,
    std_dev, Rng,
};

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

#[test]
fn stats_and_fft_edge_cases() {
    assert_eq!(mean(&[]), 0.0);
    assert_eq!(mean(&[42.0]), 42.0);
    assert_eq!(std_dev(&[]), 0.0);
    assert_eq!(std_dev(&[42.0]), 0.0);

    assert_eq!(fft_mag(&[]), Vec::<f64>::new());
    let dc = fft_mag(&[3.0; 5]);
    assert_eq!(dc.len(), 3);
    assert!((dc[0] - 15.0).abs() < 1e-12);
    assert!(dc[1] < 1e-12 && dc[2] < 1e-12);
}

#[test]
fn rng_determinism_seed_separation_and_normal_distribution() {
    let mut r1 = Rng::from_seed(42);
    let mut r2 = Rng::from_seed(42);
    let mut r3 = Rng::from_seed(43);

    let v1: Vec<u32> = (0..10).map(|_| r1.next_u32()).collect();
    let v2: Vec<u32> = (0..10).map(|_| r2.next_u32()).collect();
    let v3: Vec<u32> = (0..10).map(|_| r3.next_u32()).collect();
    assert_eq!(v1, v2, "same seed must be deterministic");
    assert_ne!(v1[0], v3[0], "adjacent seeds should diverge immediately");

    for _ in 0..1000 {
        let u = r1.next_f64();
        assert!((0.0..1.0).contains(&u), "next_f64 out of [0,1): {u}");
    }

    let samples = r1.normal_vec(10.0, 2.5, 4000);
    assert_eq!(samples.len(), 4000);
    let m = mean(&samples);
    let s = std_dev(&samples);
    assert!((m - 10.0).abs() < 0.2, "normal mean off: {m}");
    assert!((s - 2.5).abs() < 0.2, "normal std off: {s}");
    assert_eq!(r1.normal_vec(0.0, 1.0, 0).len(), 0);
}

#[test]
fn c_abi_signal_stats_rng_exports() {
    let v = SciVec::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
    assert!((sci_stats_mean(v) - 2.5).abs() < 1e-12);
    assert!((sci_stats_std(v) - (5.0_f64 / 3.0).sqrt()).abs() < 1e-12);
    let spec = sci_fft_mag(v);
    let rng = sci_rng_new(123);
    let samples = sci_rng_normal_vec(rng, 5.0, 0.0, 4);
    unsafe {
        assert_eq!((*spec).as_slice().len(), 3);
        assert_eq!((*samples).as_slice(), &[5.0, 5.0, 5.0, 5.0]);
        for p in [v, spec, samples] {
            drop(Box::from_raw(p));
        }
        drop(Box::from_raw(rng));
    }
}
