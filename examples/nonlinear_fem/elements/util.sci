// Domain-specific math helpers for the nonlinear FEM solver.

/// Wraps an angle in radians into `[-PI, PI)` matching Python's `(a + pi) % (2*pi) - pi`.
/// Written without `floor` so forward-mode AD preserves the exact local derivative `da/dangle = 1`.
pub fn wrap_angle(angle: float) -> float {
    var a = angle
    while a >= PI {
        a -= TAU
    }
    while a < -PI {
        a += TAU
    }
    a
}

/// Returns all real roots of the cubic polynomial `a*y^3 + b*y^2 + c*y + d = 0`,
/// gracefully handling degenerate quadratic, linear, and constant cases.
pub fn solve_cubic_real_roots(a: float, b: float, c: float, d: float) -> Vec<float, ?> {
    let scale = abs(a) + abs(b) + abs(c) + abs(d)
    if scale == 0.0 {
        return []
    }
    if abs(a) <= 1e-30 * scale {
        if abs(b) <= 1e-30 * scale {
            return if abs(c) <= 1e-30 * scale { [] } else { [-d / c] }
        }
        let disc = c * c - 4.0 * b * d
        if disc < 0.0 {
            return []
        }
        let s = sqrt(disc)
        return [(-c - s) / (2.0 * b), (-c + s) / (2.0 * b)]
    }

    // Depressed cubic: t^3 + P*t + Q = 0, y = t - shift
    let p = b / a
    let q = c / a
    let r = d / a
    let shift = p / 3.0
    let P = q - p * p / 3.0
    let Q = 2.0 * p * p * p / 27.0 - p * q / 3.0 + r
    let h = 0.5 * Q
    let D = h * h + (P / 3.0)^3

    if D > 0.0 {
        let s = sqrt(D)
        return [cbrt(-h + s) + cbrt(-h - s) - shift]
    }
    if P == 0.0 {
        return [-cbrt(Q) - shift]
    }
    let rho = 2.0 * sqrt(-P / 3.0)
    let theta = acos(clamp(-h / sqrt((-P / 3.0)^3), -1.0, 1.0))
    [for k in 0..3 { rho * cos((theta + k * TAU) / 3.0) - shift }]
}
