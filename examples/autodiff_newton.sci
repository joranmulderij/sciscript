// Newton-Raphson Root Finding Powered by Compiler-Native Forward-Mode Autodiff

/// Docstring
/// `x`: x input
fn f(x: float) -> float {
    cos(x) - x
}

fn main() {
    var x = 0.5
    for iter in 0..8 {
        let fx = f(x)
        let dfx = ad.deriv(f, x)      // exact compiler-synthesized dual derivative!
        x = x - fx / dfx
        print("iter ${iter}: x = ${x:.10f}, |f(x)| = ${abs(f(x)):.12e}")
    }
    assert abs(cos(x) - x) < 1e-12, "Newton solver did not converge"
}
