// Pseudorandom number generation (`rng.new`, `Rng.normal_vec`).

/// Deterministic PCG pseudorandom number generator handle.
@drop("sci_rng_free")
pub extern type Rng

extern "C" fn sci_rng_new(seed: int) -> Rng
extern "C" fn sci_rng_normal_vec(rng: Rng, mean: float, std: float, n: int) -> Vec<float, ?>

/// Creates a seeded pseudorandom number generator.
pub fn new(seed: int = 0) -> Rng {
    sci_rng_new(seed)
}

impl Rng {
    /// Generates a vector of `n` normally distributed samples with given `mean` and `std`.
    pub fn normal_vec(self, n: int, mean: float = 0.0, std: float = 1.0) -> Vec<float, ?> {
        sci_rng_normal_vec(self, mean, std, n)
    }
}
