// Minimal demo of the Rust-backed `counter` package.
//
// Run with:
//   sciscript run examples/packages/counter/demo.sci

use counter

fn main() {
    let c: counter.Counter = counter.Counter.new(start: 10)
    print("Start: ${c.value}")

    let _ = c.increment()
    let _ = c.increment(by: 5)
    print("After +1, +5: ${c.value}")

    c.reset()
    print("After reset: ${c.value}")

    assert c.value == 0
    c.free()
}
