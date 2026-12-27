// Signal Processing & Statistics Demo — Broadcasted Waveforms + FFT + Stats
use std.signal
use std.stats

fn main() {
    let t = linspace(0.0 [s], 1.0 [s], 128)
    let wave = sin.(2.0 * PI * 8.0 [Hz] * t) .+ 0.5 * cos.(2.0 * PI * 20.0 [Hz] * t)

    let spec = signal.fft_mag(wave)
    print("Signal mean = ${stats.mean(wave):.4f}, std = ${stats.std(wave):.4f}")
    print("FFT peak magnitude = ${max(spec):.2f}")
}
