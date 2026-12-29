// Math, vector, and matrix utilities for the nonlinear FEM solver.

/// Overflow-safe Euclidean distance `sqrt(x^2 + y^2)`.
pub fn hypot(x: float, y: float) -> float {
    let ax = abs(x)
    let ay = abs(y)
    if ax == 0.0 && ay == 0.0 {
        return 0.0
    }
    if ax >= ay {
        let r = ay / ax
        return ax * sqrt(1.0 + r * r)
    }
    let r = ax / ay
    ay * sqrt(1.0 + r * r)
}

/// Four-quadrant arctangent in `[-PI, PI]`.
pub fn atan2(y: float, x: float) -> float {
    if x > 0.0 {
        return atan(y / x)
    }
    if x < 0.0 {
        if y >= 0.0 {
            return atan(y / x) + PI
        }
        return atan(y / x) - PI
    }
    if y > 0.0 {
        return 0.5 * PI
    }
    if y < 0.0 {
        return -0.5 * PI
    }
    0.0
}

/// Wraps an angle in radians into `[-PI, PI)` matching Python's `(a + pi) % (2*pi) - pi`.
pub fn wrap_angle(angle: float) -> float {
    let shifted = angle + PI
    let turns = floor(shifted / TAU)
    (shifted - turns * TAU) - PI
}

/// Real cube root that handles negative arguments cleanly.
pub fn cbrt(x: float) -> float {
    if x == 0.0 {
        return 0.0
    }
    if x > 0.0 {
        return x ^ (1.0 / 3.0)
    }
    -((-x) ^ (1.0 / 3.0))
}

/// Outer product `M[i, j] = a[i] * b[j]`.
pub fn outer(a: Vec<float, ?>, b: Vec<float, ?>) -> Mat<float, ?, ?> {
    let m = a.len()
    let n = b.len()
    var out = zeros(m, n)
    for i in 0..m {
        let ai = a[i]
        for j in 0..n {
            out[i, j] = ai * b[j]
        }
    }
    out
}

/// `n x n` identity matrix.
pub fn eye(n: int) -> Mat<float, ?, ?> {
    var out = zeros(n, n)
    for i in 0..n {
        out[i, i] = 1.0
    }
    out
}

/// Assembles a block-diagonal matrix from a vector of square/rectangular blocks.
pub fn block_diag(blocks: Vec<Mat<float, ?, ?>, ?>) -> Mat<float, ?, ?> {
    var total_rows = 0
    var total_cols = 0
    for k in 0..blocks.len() {
        let (r, c) = blocks[k].shape()
        total_rows += r
        total_cols += c
    }
    var out = zeros(total_rows, total_cols)
    var r_off = 0
    var c_off = 0
    for k in 0..blocks.len() {
        let blk = blocks[k]
        let (r, c) = blk.shape()
        for i in 0..r {
            for j in 0..c {
                out[r_off + i, c_off + j] = blk[i, j]
            }
        }
        r_off += r
        c_off += c
    }
    out
}

/// Gathers `v[idxs]`.
pub fn subvec(v: Vec<float, ?>, idxs: Vec<int, ?>) -> Vec<float, ?> {
    let n = idxs.len()
    var out = zeros(n)
    for i in 0..n {
        out[i] = v[idxs[i]]
    }
    out
}

/// Gathers submatrix `m[rows, cols]` (equivalent to `m[np.ix_(rows, cols)]`).
pub fn submat(m: Mat<float, ?, ?>, rows: Vec<int, ?>, cols: Vec<int, ?>) -> Mat<float, ?, ?> {
    let nr = rows.len()
    let nc = cols.len()
    var out = zeros(nr, nc)
    for i in 0..nr {
        let r = rows[i]
        for j in 0..nc {
            out[i, j] = m[r, cols[j]]
        }
    }
    out
}

/// Gathers columns `m[:, cols]`.
pub fn submat_cols(m: Mat<float, ?, ?>, cols: Vec<int, ?>) -> Mat<float, ?, ?> {
    let (nr, _) = m.shape()
    let nc = cols.len()
    var out = zeros(nr, nc)
    for i in 0..nr {
        for j in 0..nc {
            out[i, j] = m[i, cols[j]]
        }
    }
    out
}

/// Gathers rows `m[rows, :]`.
pub fn submat_rows(m: Mat<float, ?, ?>, rows: Vec<int, ?>) -> Mat<float, ?, ?> {
    let (_, nc) = m.shape()
    let nr = rows.len()
    var out = zeros(nr, nc)
    for i in 0..nr {
        let r = rows[i]
        for j in 0..nc {
            out[i, j] = m[r, j]
        }
    }
    out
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
        let s = sqrt(if disc > 0.0 { disc } else { 0.0 })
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

    let neg_third_p = if -third_p > 0.0 { -third_p } else { 0.0 }
    let rho = 2.0 * sqrt(neg_third_p)
    let denom = sqrt(neg_third_p * neg_third_p * neg_third_p)
    var cos_arg = if denom > 0.0 { -half_q / denom } else { 0.0 }
    if cos_arg > 1.0 {
        cos_arg = 1.0
    } else if cos_arg < -1.0 {
        cos_arg = -1.0
    }
    let theta = acos(cos_arg)
    let y0 = polish_cubic_root(a, b, c, d, rho * cos(theta / 3.0) - shift)
    let y1 = polish_cubic_root(a, b, c, d, rho * cos((theta + TAU) / 3.0) - shift)
    let y2 = polish_cubic_root(a, b, c, d, rho * cos((theta + 2.0 * TAU) / 3.0) - shift)
    [y0, y1, y2]
}
