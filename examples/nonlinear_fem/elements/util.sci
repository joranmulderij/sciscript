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

/// One Newton-Raphson polishing pass on a real root of `a*y^3 + b*y^2 + c*y + d = 0`.
fn polish_cubic_root(a: float, b: float, c: float, d: float, y0: float) -> float {
    var y = y0
    for _ in 0..4 {
        let f = ((a * y + b) * y + c) * y + d
        let df = (3.0 * a * y + 2.0 * b) * y + c
        if abs(df) < 1e-30 {
            break
        }
        let dy = f / df
        y = y - dy
        if abs(dy) <= 1e-15 * (1.0 + abs(y)) {
            break
        }
    }
    y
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
            if abs(c) <= 1e-30 * scale {
                return []
            }
            return [-d / c]
        }
        let disc = c * c - 4.0 * b * d
        let disc_scale = c * c + abs(4.0 * b * d)
        if disc < -1e-15 * disc_scale {
            return []
        }
        let s = sqrt(max(disc, 0.0))
        return [(-c - s) / (2.0 * b), (-c + s) / (2.0 * b)]
    }

    let p = b / a
    let q = c / a
    let r = d / a

    // Depressed cubic t^3 + P*t + Q = 0 where y = t - p/3
    let P = q - p * p / 3.0
    let Q = 2.0 * p * p * p / 27.0 - p * q / 3.0 + r

    let half_q = 0.5 * Q
    let third_p = P / 3.0
    let D = half_q * half_q + third_p * third_p * third_p
    let d_scale = half_q * half_q + abs(third_p * third_p * third_p)
    let shift = p / 3.0

    if D > 1e-24 * d_scale {
        let s = sqrt(D)
        let t = cbrt(-half_q + s) + cbrt(-half_q - s)
        let y = polish_cubic_root(a, b, c, d, t - shift)
        return [y]
    }

    if abs(P) <= 1e-30 * (1.0 + abs(Q)) {
        let y = polish_cubic_root(a, b, c, d, -cbrt(Q) - shift)
        return [y]
    }

    let neg_third_p = max(-third_p, 0.0)
    let rho = 2.0 * sqrt(neg_third_p)
    let denom = sqrt(neg_third_p * neg_third_p * neg_third_p)
    let cos_arg = clamp(if denom > 0.0 { -half_q / denom } else { 0.0 }, -1.0, 1.0)
    let theta = acos(cos_arg)
    let y0 = polish_cubic_root(a, b, c, d, rho * cos(theta / 3.0) - shift)
    let y1 = polish_cubic_root(a, b, c, d, rho * cos((theta + TAU) / 3.0) - shift)
    let y2 = polish_cubic_root(a, b, c, d, rho * cos((theta + 2.0 * TAU) / 3.0) - shift)
    [y0, y1, y2]
}
