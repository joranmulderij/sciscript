// Newton-Raphson Root Finding Powered by Compiler-Native Forward-Mode Autodiff

use std.ad
use std.rng

/// Docstring
/// `x`: x input
fn f(x: float) -> float {
    let g = rng.new()
    var total = 0.0
    for i in 0..10 {
        total += cos(x) - x + log10(x)
    }
    return total
}

fn main() {
    var x = 0.5
    for iter in 0..8 {
        let fx = f(x)
        let dfx = ad.deriv(f, x)      // exact compiler-synthesized dual derivative!
        x = x - fx / dfx
        print("iter ${iter}: x = ${x:.10f}, |f(x)| = ${abs(f(x)):.12e}")
    }
    assert abs(f(x)) < 1e-12, "Newton solver did not converge"
}
