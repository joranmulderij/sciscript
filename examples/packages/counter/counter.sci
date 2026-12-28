// Minimal Rust-backed object-oriented package (`counter`).
// Wraps the `Counter` struct from `src/lib.rs` via `extern type` and `extern "C" fn`.

/// Opaque handle to a Rust `Counter`.
pub extern type Counter {
    /// Current counter value (backed by `counter_value` in Rust).
    @get("counter_value")
    pub value: int,
}

extern "C" fn counter_new(start: int) -> Counter
extern "C" fn counter_add(c: Counter, delta: int) -> int
extern "C" fn counter_reset(c: Counter)
extern "C" fn counter_free(c: Counter)

impl Counter {
    /// Creates a new `Counter` initialized to `start`.
    pub fn new(start: int = 0) -> Self {
        counter_new(start)
    }

    /// Adds `by` to the counter and returns the new value.
    pub fn increment(self, by: int = 1) -> int {
        counter_add(self, by)
    }

    /// Resets the counter back to `0`.
    pub fn reset(self) {
        counter_reset(self)
    }

    /// Frees the underlying Rust object.
    pub fn free(self) {
        counter_free(self)
    }
}

@test
fn test_counter_ops() {
    let c = Counter.new(start: 10)
    assert c.value == 10
    assert c.increment() == 11
    assert c.increment(by: 4) == 15
    c.reset()
    assert c.value == 0
    c.free()
}
