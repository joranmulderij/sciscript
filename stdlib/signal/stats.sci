// Descriptive statistics preserving SI physical units (`stats.mean`, `stats.std`).

extern "C" fn sci_stats_mean<dim D>(x: Vec<float[D], ?>) -> float[D]
extern "C" fn sci_stats_std<dim D>(x: Vec<float[D], ?>) -> float[D]

/// Computes the arithmetic mean of vector `x` (preserving physical units).
pub fn mean<dim D>(x: Vec<float[D], ?>) -> float[D] {
    sci_stats_mean(x)
}

/// Computes the standard deviation of vector `x` (preserving physical units).
pub fn std<dim D>(x: Vec<float[D], ?>) -> float[D] {
    sci_stats_std(x)
}
