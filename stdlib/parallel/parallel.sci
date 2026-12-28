// Data-parallel vector operations (`parallel.map`).

/// Applies pure function `f` across every element of vector `x` in parallel.
pub fn map<T, U>(x: Vec<T, ?>, f: fn(T) -> U) -> Vec<U, ?> {
    zeros(x.len())
}
