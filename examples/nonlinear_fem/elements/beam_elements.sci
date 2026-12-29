// Beam element formulations:
// - RigidBeamElementBehavior
// - RectRigidBeamElementBehavior
// - RectFlexBeamElementBehavior (Timoshenko shear-deformable beam with large rotations)
// - Rectangular cross-section von Mises stress and analytical adjoint gradients

use util

fn validate_length(L0: float) {
    assert L0 > 0.0, "Element length must be positive."
}

/// Computes generalized beam strains `De` (length 3) and strain Jacobian `De_x_hat` (3x6)
/// with second-order bending shortening and large-rotation corrections.
pub fn beam_D_matrices(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> (Vec<float, ?>, Mat<float, ?, ?>) {
    let L = util.hypot(dx, dy)
    let epsilon1 = L - L0
    let beta_p = beta0 + phi_p
    let beta_q = beta0 + phi_q
    let sinbeta_p = sin(beta_p)
    let cosbeta_p = cos(beta_p)
    let sinbeta_q = sin(beta_q)
    let cosbeta_q = cos(beta_q)

    let epsilon2 = dx * sinbeta_p - dy * cosbeta_p
    let epsilon3 = -dx * sinbeta_q + dy * cosbeta_q

    // Updated generalized bending strains for large deformations (Eq. 3.2.37)
    let epsilon2hat = epsilon2 * L0 / L
    let epsilon3hat = epsilon3 * L0 / L
    // Updated axial strain including second-order bending shortening (Eq. 3.2.35)
    let bend_term = 2.0 * epsilon2hat * epsilon2hat + epsilon2hat * epsilon3hat + 2.0 * epsilon3hat * epsilon3hat
    let epsilon1hat = epsilon1 + bend_term / (30.0 * L0)
    let De: Vec<float, ?> = [epsilon1hat, epsilon2hat, epsilon3hat]

    // Strain Jacobian D^e_,x (Eq. 3.2.29a)
    let sinbeta = dy / L
    let cosbeta = dx / L
    let De_1_i = [-cosbeta, -sinbeta, 0.0, cosbeta, sinbeta, 0.0]
    let De_2_i = [
        -sinbeta_p,
        cosbeta_p,
        dx * cosbeta_p + dy * sinbeta_p,
        sinbeta_p,
        -cosbeta_p,
        0.0,
    ]
    let De_3_i = [
        sinbeta_q,
        -cosbeta_q,
        0.0,
        -sinbeta_q,
        cosbeta_q,
        -dx * cosbeta_q - dy * sinbeta_q,
    ]

    var De_x_hat = zeros(3, 6)
    let inv_L = 1.0 / L
    let scale = L0 * inv_L
    let inv_30_L0 = 1.0 / (30.0 * L0)
    let c2 = 4.0 * epsilon2hat + epsilon3hat
    let c3 = epsilon2hat + 4.0 * epsilon3hat

    for j in 0..6 {
        // Corrections as in Eq. 3.2.39a
        let d2 = De_2_i[j] * scale - inv_L * epsilon2hat * De_1_i[j]
        let d3 = De_3_i[j] * scale - inv_L * epsilon3hat * De_1_i[j]
        // Correction as in Eq. 3.2.36a
        let d1 = De_1_i[j] + inv_30_L0 * (c2 * d2 + c3 * d3)
        De_x_hat[0, j] = d1
        De_x_hat[1, j] = d2
        De_x_hat[2, j] = d3
    }

    (De, De_x_hat)
}

/// Computes the three 6x6 strain Hessian matrices `[H1, He2, He3]` for a beam element.
pub fn beam_hessian_matrices(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> Vec<Mat<float, ?, ?>, ?> {
    let L = util.hypot(dx, dy)
    let L3 = L * L * L
    let L5 = L3 * L * L
    let r: Vec<float, ?> = [dx, dy]

    let beta_p = beta0 + phi_p
    let beta_q = beta0 + phi_q
    let sp = sin(beta_p)
    let cp = cos(beta_p)
    let sq = sin(beta_q)
    let cq = cos(beta_q)

    let C2: Vec<float, ?> = [sp, -cp]
    let C2p: Vec<float, ?> = [cp, sp]
    let C3: Vec<float, ?> = [-sq, cq]
    let C3q: Vec<float, ?> = [-cq, -sq]

    let T2 = dot(C2, r)
    let T3 = dot(C3, r)
    let T2p = dot(C2p, r)
    let T3q = dot(C3q, r)
    let e2 = T2 * L0 / L
    let e3 = T3 * L0 / L

    let rr = util.outer(r, r)
    let I2 = util.eye(2)

    // Build He2 (6x6)
    let C2r = util.outer(C2, r)
    let rC2 = util.outer(r, C2)
    let H2 = L0 * (-(C2r + rC2) / L3 - (T2 / L3) * I2 + (3.0 * T2 / L5) * rr)

    var He2 = zeros(6, 6)
    for i in 0..2 {
        for j in 0..2 {
            let h = H2[i, j]
            He2[i, j] = h
            He2[i, 3 + j] = -h
            He2[3 + i, j] = -h
            He2[3 + i, 3 + j] = h
        }
    }
    let He2p = L0 * (C2p / L - (T2p / L3) * r)
    for i in 0..2 {
        let hp = He2p[i]
        He2[i, 2] = -hp
        He2[3 + i, 2] = hp
        He2[2, i] = -hp
        He2[2, 3 + i] = hp
    }
    He2[2, 2] = -e2

    // Build He3 (6x6)
    let C3r = util.outer(C3, r)
    let rC3 = util.outer(r, C3)
    let H3 = L0 * (-(C3r + rC3) / L3 - (T3 / L3) * I2 + (3.0 * T3 / L5) * rr)

    var He3 = zeros(6, 6)
    for i in 0..2 {
        for j in 0..2 {
            let h = H3[i, j]
            He3[i, j] = h
            He3[i, 3 + j] = -h
            He3[3 + i, j] = -h
            He3[3 + i, 3 + j] = h
        }
    }
    let He3q = L0 * (C3q / L - (T3q / L3) * r)
    for i in 0..2 {
        let hq = He3q[i]
        He3[i, 5] = -hq
        He3[3 + i, 5] = hq
        He3[5, i] = -hq
        He3[5, 3 + i] = hq
    }
    He3[5, 5] = -e3

    // Build H1 (6x6)
    let De1: Vec<float, ?> = [-dx / L, -dy / L, 0.0, dx / L, dy / L, 0.0]
    let De2: Vec<float, ?> = [-sp, cp, dx * cp + dy * sp, sp, -cp, 0.0]
    let De3: Vec<float, ?> = [sq, -cq, 0.0, -sq, cq, -dx * cq - dy * sq]
    let De2hat = De2 * (L0 / L) - (e2 / L) * De1
    let De3hat = De3 * (L0 / L) - (e3 / L) * De1

    let n: Vec<float, ?> = [-dy, dx, 0.0, dy, -dx, 0.0]
    let h_bend_a = (4.0 * e2 + e3) * He2 + (e2 + 4.0 * e3) * He3
    let h_bend_b = 4.0 * util.outer(De2hat, De2hat) + util.outer(De2hat, De3hat)
    let h_bend_c = util.outer(De3hat, De2hat) + 4.0 * util.outer(De3hat, De3hat)
    let H1 = util.outer(n, n) / L3 + (h_bend_a + h_bend_b + h_bend_c) / (30.0 * L0)

    [H1, He2, He3]
}

/// Computes initial-geometry partial derivatives `(dD/dL0, dD/dbeta0, dD_x/dL0, dD_x/dbeta0)`
/// at fixed deformed coordinates.
pub fn beam_D_geometry_derivatives(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> (Vec<float, ?>, Vec<float, ?>, Mat<float, ?, ?>, Mat<float, ?, ?>) {
    let L = util.hypot(dx, dy)
    let (De, De_x_hat) = beam_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    let He = beam_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)

    let De_1_i = [-dx / L, -dy / L, 0.0, dx / L, dy / L, 0.0]
    let dD_dL0: Vec<float, ?> = [
        -1.0 + (De[0] - (L - L0)) / L0,
        De[1] / L0,
        De[2] / L0,
    ]

    var dDx_dL0 = zeros(3, 6)
    for j in 0..6 {
        dDx_dL0[0, j] = (De_x_hat[0, j] - De_1_i[j]) / L0
        dDx_dL0[1, j] = De_x_hat[1, j] / L0
        dDx_dL0[2, j] = De_x_hat[2, j] / L0
    }

    // beta0 enters exclusively through beta_p = beta0 + phi_p and beta_q = beta0 + phi_q
    var dD_dbeta0 = zeros(3)
    var dDx_dbeta0 = zeros(3, 6)
    for a in 0..3 {
        dD_dbeta0[a] = De_x_hat[a, 2] + De_x_hat[a, 5]
        let Ha = He[a]
        for j in 0..6 {
            dDx_dbeta0[a, j] = Ha[j, 2] + Ha[j, 5]
        }
    }

    (dD_dL0, dD_dbeta0, dDx_dL0, dDx_dbeta0)
}

/// Zero 3x3 stiffness matrix for rigid beam elements.
pub fn rigid_beam_stiffness_matrix(L0: float) -> Mat<float, ?, ?> {
    zeros(3, 3)
}

/// 3x3 Timoshenko beam stiffness matrix for a rectangular flexible beam (Eq. 4.3.16).
pub fn rect_flex_beam_stiffness_matrix(
    E: float,
    G: float,
    width: float,
    height: float,
    L0: float,
) -> Mat<float, ?, ?> {
    validate_length(L0)
    let A = width * height
    let I = width * height^3 / 12.0
    let nu = E / (2.0 * G) - 1.0
    let k = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu)
    let EA = E * A
    let EI = E * I
    let EI_GAk = EI / (G * A * k)
    let phi = 12.0 * EI_GAk / (L0 * L0)
    let diag = (4.0 + phi) * EI / ((1.0 + phi) * L0^3)
    let off = (-2.0 + phi) * EI / ((1.0 + phi) * L0^3)

    var S = zeros(3, 3)
    S[0, 0] = EA / L0
    S[1, 1] = diag
    S[1, 2] = off
    S[2, 1] = off
    S[2, 2] = diag
    S
}

/// Partial derivative `dS_e / d(parameter)` for a rectangular flexible beam.
/// Returns `(has_derivative, dS)` where `has_derivative == false` if independent.
pub fn rect_flex_beam_stiffness_matrix_derivative(
    E: float,
    G: float,
    width: float,
    height: float,
    L0: float,
    parameter: str,
) -> (bool, Mat<float, ?, ?>) {
    validate_length(L0)
    if parameter != "width"
        && parameter != "height"
        && parameter != "E"
        && parameter != "G"
        && parameter != "L0"
    {
        return (false, zeros(3, 3))
    }

    let w = width
    let h = height
    let A = w * h
    let I = w * h^3 / 12.0
    let nu = E / (2.0 * G) - 1.0
    let k = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu)
    let dk_dnu = 10.0 / (12.0 + 11.0 * nu)^2
    let EI = E * I
    let phi = 12.0 * EI / (G * A * k * L0^2)

    let c_diag = (4.0 + phi) / (1.0 + phi)
    let c_off = (-2.0 + phi) / (1.0 + phi)
    let dc_diag_dphi = -3.0 / (1.0 + phi)^2
    let dc_off_dphi = 3.0 / (1.0 + phi)^2

    if parameter == "L0" {
        let dphi = -2.0 * phi / L0
        let dS00 = -E * A / (L0^2)
        let diag = (dc_diag_dphi * dphi - 3.0 * c_diag / L0) * EI / (L0^3)
        let off = (dc_off_dphi * dphi - 3.0 * c_off / L0) * EI / (L0^3)
        var dS = zeros(3, 3)
        dS[0, 0] = dS00
        dS[1, 1] = diag
        dS[1, 2] = off
        dS[2, 1] = off
        dS[2, 2] = diag
        return (true, dS)
    }

    var dEA = 0.0
    var dEI = 0.0
    var dphi = 0.0
    if parameter == "width" {
        dEA = E * h
        dEI = E * h^3 / 12.0
        dphi = 0.0
    } else if parameter == "height" {
        dEA = E * w
        dEI = E * w * h^2 / 4.0
        dphi = 2.0 * phi / h
    } else if parameter == "E" {
        dEA = A
        dEI = I
        dphi = phi * (1.0 / E - (dk_dnu / k) * (1.0 / (2.0 * G)))
    } else if parameter == "G" {
        dEA = 0.0
        dEI = 0.0
        dphi = phi * (-1.0 / G - (dk_dnu / k) * (-E / (2.0 * G^2)))
    }

    let diag = (dc_diag_dphi * dphi * EI + c_diag * dEI) / (L0^3)
    let off = (dc_off_dphi * dphi * EI + c_off * dEI) / (L0^3)
    var dS = zeros(3, 3)
    dS[0, 0] = dEA / L0
    dS[1, 1] = diag
    dS[1, 2] = off
    dS[2, 1] = off
    dS[2, 2] = diag
    (true, dS)
}

/// Mass of a rectangular beam segment of length `L0`.
pub fn rect_beam_mass(width: float, height: float, density: float, L0: float) -> float {
    validate_length(L0)
    density * width * height * L0
}

/// Partial derivative `dm / d(parameter)` for a rectangular beam segment.
pub fn rect_beam_mass_derivative(
    width: float,
    height: float,
    density: float,
    L0: float,
    parameter: str,
) -> float {
    validate_length(L0)
    match parameter {
        "width" => density * height * L0
        "height" => density * width * L0
        "density" => width * height * L0
        "L0" => density * width * height
        _ => 0.0
    }
}

/// Detailed cross-section stress state at normalized coordinate `xi in [0, 1]`.
pub struct RectBeamStressState {
    pub force_at_start: Vec<float, ?>
    pub moment: float
    pub N: float
    pub Q: float
    pub tangent: Vec<float, ?>
    pub normal: Vec<float, ?>
    pub y_star: float
    pub sigma_x: float
    pub tau_xy: float
    pub sigma_vm: float
}

fn eval_section_stresses(
    N: float,
    Q: float,
    moment: float,
    width: float,
    height: float,
    y: float,
) -> (float, float, float) {
    let sigma_x = N / (width * height) - 12.0 * moment * y / (width * height^3)
    let tau_xy = 3.0 * Q / (2.0 * width * height) * (1.0 - 4.0 * y * y / (height * height))
    let sigma_vm = sqrt(sigma_x * sigma_x + 3.0 * tau_xy * tau_xy)
    (sigma_x, tau_xy, sigma_vm)
}

/// Computes internal forces, critical fiber position `y_star`, and maximum von Mises stress
/// in a rectangular beam cross section at normalized position `xi in [0, 1]`.
pub fn rect_beam_stress_state(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
    sigma: Vec<float, ?>,
    width: float,
    height: float,
    xi: float,
) -> RectBeamStressState {
    assert width > 0.0 && height > 0.0, "Section width and height must be positive."
    let L = util.hypot(dx, dy)
    assert L0 > 0.0 && L > 0.0 && xi >= 0.0 && xi <= 1.0, "Section position must be within a positive-length element."
    assert sigma.len() == 3, "Element output does not contain 3 generalized stresses."

    let sigma1_hat = sigma[0]
    let sigma2_hat = sigma[1]
    let sigma3_hat = sigma[2]

    let beta = util.atan2(dy, dx)
    let beta_p = beta0 + phi_p
    let beta_q = beta0 + phi_q
    let epsilon2_hat = L0 * sin(beta_p - beta)
    let epsilon3_hat = L0 * sin(beta - beta_q)

    let sigma2 = sigma2_hat + sigma1_hat * (4.0 * epsilon2_hat + epsilon3_hat) / (30.0 * L0)
    let sigma3 = sigma3_hat + sigma1_hat * (epsilon2_hat + 4.0 * epsilon3_hat) / (30.0 * L0)
    let sigma1 = sigma1_hat - (epsilon2_hat * sigma2 + epsilon3_hat * sigma3) / L

    let force_at_start: Vec<float, ?> = [
        -sigma1 * cos(beta) - sigma2 * L0 / L * sin(beta_p) + sigma3 * L0 / L * sin(beta_q),
        -sigma1 * sin(beta) + sigma2 * L0 / L * cos(beta_p) - sigma3 * L0 / L * cos(beta_q),
    ]
    let moment_at_start = sigma2 * L0 / L * (dx * cos(beta_p) + dy * sin(beta_p))
    let moment = moment_at_start - xi * (dx * force_at_start[1] - dy * force_at_start[0])

    let angle_delta = util.wrap_angle(phi_q - phi_p)
    let angle = beta_p + xi * angle_delta
    let tangent: Vec<float, ?> = [cos(angle), sin(angle)]
    let normal: Vec<float, ?> = [-sin(angle), cos(angle)]
    let N = dot(force_at_start, tangent)
    let Q = dot(force_at_start, normal)

    let c3 = 36.0 * Q * Q
    let c1 = 24.0 * moment * moment - 9.0 * Q * Q * height * height
    let c0 = -2.0 * N * moment * height * height
    let roots = if c3 != 0.0 || c1 != 0.0 || c0 != 0.0 {
        util.solve_cubic_real_roots(c3, 0.0, c1, c0)
    } else {
        []
    }

    let half_h = 0.5 * height
    var best_y = -half_h
    let (sx0, txy0, vm0) = eval_section_stresses(N, Q, moment, width, height, best_y)
    var best_sx = sx0
    var best_txy = txy0
    var best_vm = vm0

    let (sx_top, txy_top, vm_top) = eval_section_stresses(N, Q, moment, width, height, half_h)
    if vm_top > best_vm {
        best_y = half_h
        best_sx = sx_top
        best_txy = txy_top
        best_vm = vm_top
    }

    for i in 0..roots.len() {
        let ry = roots[i]
        if abs(ry) <= half_h {
            let (sx_r, txy_r, vm_r) = eval_section_stresses(N, Q, moment, width, height, ry)
            if vm_r > best_vm {
                best_y = ry
                best_sx = sx_r
                best_txy = txy_r
                best_vm = vm_r
            }
        }
    }

    RectBeamStressState {
        force_at_start: force_at_start,
        moment: moment,
        N: N,
        Q: Q,
        tangent: tangent,
        normal: normal,
        y_star: best_y,
        sigma_x: best_sx,
        tau_xy: best_txy,
        sigma_vm: best_vm,
    }
}

fn rect_beam_stress_adjoints(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
    sigma: Vec<float, ?>,
    width: float,
    height: float,
    xi: float,
) -> (RectBeamStressState, float, float, Vec<float, ?>, float) {
    let state = rect_beam_stress_state(dx, dy, phi_p, phi_q, L0, beta0, sigma, width, height, xi)
    if state.sigma_vm == 0.0 {
        return (state, 0.0, 0.0, zeros(3), 0.0)
    }

    let bar_sigma_x = state.sigma_x / state.sigma_vm
    let bar_tau_xy = 3.0 * state.tau_xy / state.sigma_vm

    let bar_N = bar_sigma_x / (width * height)
    let bar_M = -12.0 * state.y_star / (width * height^3) * bar_sigma_x
    let bar_Q = 3.0 / (2.0 * width * height) * (1.0 - 4.0 * state.y_star^2 / height^2) * bar_tau_xy

    let bar_F_p = bar_N * state.tangent + bar_Q * state.normal + xi * bar_M * [dy, -dx]
    let bar_fp: Vec<float, ?> = [bar_F_p[0], bar_F_p[1], bar_M]
    let bar_theta = bar_N * state.Q - bar_Q * state.N
    (state, bar_sigma_x, bar_M, bar_fp, bar_theta)
}

/// Maximum von Mises stress in the rectangular cross section at normalized position `xi in [0, 1]`.
pub fn rect_beam_stress_at(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
    sigma: Vec<float, ?>,
    width: float,
    height: float,
    xi: float,
) -> float {
    rect_beam_stress_state(dx, dy, phi_p, phi_q, L0, beta0, sigma, width, height, xi).sigma_vm
}

/// Analytical gradients `(d_stress/d_coords, d_stress/d_sigma)` with respect to
/// deformed element coordinates `[x_p, y_p, phi_p, x_q, y_q, phi_q]` and generalized stresses.
pub fn rect_beam_stress_state_vector_gradient_at(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
    sigma: Vec<float, ?>,
    width: float,
    height: float,
    xi: float,
) -> (Vec<float, ?>, Vec<float, ?>) {
    let (state, _, bar_M, bar_fp, bar_theta) = rect_beam_stress_adjoints(dx, dy, phi_p, phi_q, L0, beta0, sigma, width, height, xi)
    let (_, De_x_hat) = beam_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    let He = beam_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)

    var KG = zeros(6, 6)
    for a in 0..3 {
        let sa = sigma[a]
        let Ha = He[a]
        for i in 0..6 {
            for j in 0..6 {
                KG[i, j] += sa * Ha[i, j]
            }
        }
    }

    let F_px = state.force_at_start[0]
    let F_py = state.force_at_start[1]

    var kg_top = zeros(3, 6)
    for i in 0..3 {
        for j in 0..6 {
            kg_top[i, j] = KG[i, j]
        }
    }
    let t1 = kg_top.T * bar_fp
    let t2 = xi * bar_M * [F_py, -F_px, 0.0, -F_py, F_px, 0.0]
    let t3 = bar_theta * [0.0, 0.0, 1.0 - xi, 0.0, 0.0, xi]
    let coord_grad = t1 + t2 + t3

    var dx_left = zeros(3, 3)
    for i in 0..3 {
        for j in 0..3 {
            dx_left[i, j] = De_x_hat[i, j]
        }
    }
    let sigma_grad = dx_left * bar_fp
    (coord_grad, sigma_grad)
}

/// Analytical initial-geometry partial derivatives `(d_stress/dL0, d_stress/dbeta0)`
/// at fixed deformed coordinates and generalized stresses.
pub fn rect_beam_stress_geometry_gradient_at(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
    sigma: Vec<float, ?>,
    width: float,
    height: float,
    xi: float,
) -> (float, float) {
    let (_, _, _, bar_fp, bar_theta) = rect_beam_stress_adjoints(dx, dy, phi_p, phi_q, L0, beta0, sigma, width, height, xi)
    let (_, _, dDx_dL0, dDx_dbeta0) = beam_D_geometry_derivatives(dx, dy, phi_p, phi_q, L0, beta0)

    var dL0_left = zeros(3, 3)
    var db0_left = zeros(3, 3)
    for i in 0..3 {
        for j in 0..3 {
            dL0_left[i, j] = dDx_dL0[i, j]
            db0_left[i, j] = dDx_dbeta0[i, j]
        }
    }
    let d_L0 = dot(sigma, dL0_left * bar_fp)
    let d_beta0 = dot(sigma, db0_left * bar_fp) + bar_theta
    (d_L0, d_beta0)
}

/// Analytical explicit partial derivative of stress with respect to section `"width"` or `"height"`.
pub fn rect_beam_stress_property_gradient_at(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
    sigma: Vec<float, ?>,
    width: float,
    height: float,
    xi: float,
    parameter: str,
) -> float {
    let (state, bar_sigma_x, _, _, _) = rect_beam_stress_adjoints(dx, dy, phi_p, phi_q, L0, beta0, sigma, width, height, xi)
    match parameter {
        "width" => -state.sigma_vm / width
        "height" => -state.sigma_vm / height + bar_sigma_x * 12.0 * state.moment * state.y_star / (width * height^4)
        _ => 0.0
    }
}
