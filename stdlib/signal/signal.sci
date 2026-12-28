// Signal processing primitives (`signal.fft_mag`).

extern "C" fn sci_fft_mag(x: Vec<float, ?>) -> Vec<float, ?>

/// Computes the FFT magnitude spectrum of real signal `x`.
pub fn fft_mag(x: Vec<float, ?>) -> Vec<float, ?> {
    sci_fft_mag(x)
}
