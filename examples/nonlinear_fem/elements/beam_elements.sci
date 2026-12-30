// Beam element formulations:
// - Beam enum (Rigid, RectRigid, RectFlex) implementing `ElementBehavior`
// - Timoshenko shear-deformable beam with large rotations
// - Rectangular cross-section von Mises stress

use model.{ElementBehavior}
use util

/// Beam element behavior (3 generalized strains per element).
pub enum BeamElementCollection {
    /// Rigid beam element behavior without mass or stress calculations.
    Rigid
    /// Rigid beam element behavior with rectangular cross-section and density.
    RectRigid(width: float, height: float, density: float)
    /// Flexible Timoshenko beam element behavior with rectangular cross-section.
    RectFlex(E: float, G: float, width: float, height: float, density: float)
}

impl ElementBehavior for BeamElementCollection {
    fn free_generalized_strains(self) -> Vec<bool, ?> {
        match self {
            RectFlex(..) => [true, true, true]
            Rigid | RectRigid(..) => [false, false, false]
        }
    }

    fn stiffness_matrix(self, L0: float) -> Mat<float, ?, ?> {
        match self {
            RectFlex(E, G, width, height, _) =>
            rect_flex_beam_stiffness_matrix(E, G, width, height, L0)
            Rigid | RectRigid(..) => rigid_beam_stiffness_matrix(L0)
        }
    }

    fn mass(self, L0: float) -> float {
        match self {
            RectRigid(width, height, density) | RectFlex(_, _, width, height, density) =>
            rect_beam_mass(width, height, density, L0)
            Rigid => 0.0
        }
    }

    fn element_D_matrices(
        self,
        dx: float,
        dy: float,
        phi_p: float,
        phi_q: float,
        L0: float,
        beta0: float,
    ) -> (Vec<float, ?>, Mat<float, ?, ?>) {
        beam_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    }

    fn element_hessian_matrices(
        self,
        dx: float,
        dy: float,
        phi_p: float,
        phi_q: float,
        L0: float,
        beta0: float,
    ) -> Vec<Mat<float, ?, ?>, ?> {
        beam_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    }

    fn stress_at(
        self,
        dx: float,
        dy: float,
        phi_p: float,
        phi_q: float,
        L0: float,
        beta0: float,
        sigma: Vec<float, ?>,
        xi: float,
    ) -> float {
        match self {
            RectRigid(width, height, _) | RectFlex(_, _, width, height, _) =>
            rect_beam_stress_at(dx, dy, phi_p, phi_q, L0, beta0, sigma, width, height, xi)
            Rigid => panic("Rigid beam element does not support stress calculations.")
        }
    }
}

fn validate_length(L0: float) {
    assert L0 > 0.0, "Element length must be positive."
}

/// Computes generalized beam strains `De` (length 3) and strain Jacobian `De_x_hat` (3x6)
/// with second-order bending shortening and large-rotation corrections.
fn beam_D_matrices(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> (Vec<float, ?>, Mat<float, ?, ?>) {
    let L = hypot(dx, dy)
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
    let bend_term = 2.0 * epsilon2hat^2 + epsilon2hat * epsilon3hat + 2.0 * epsilon3hat^2
    let epsilon1hat = epsilon1 + bend_term / (30.0 * L0)
    let De: Vec<float, ?> = [epsilon1hat, epsilon2hat, epsilon3hat]

    // Strain Jacobian D^e_,x (Eq. 3.2.29a)
    let sinbeta = dy / L
    let cosbeta = dx / L
    let De_1_i = [-cosbeta, -sinbeta, 0.0, cosbeta, sinbeta, 0.0]
    let De_2_i = [-sinbeta_p, cosbeta_p, dx * cosbeta_p + dy * sinbeta_p, sinbeta_p, -cosbeta_p, 0.0]
    let De_3_i = [sinbeta_q, -cosbeta_q, 0.0, -sinbeta_q, cosbeta_q, -dx * cosbeta_q - dy * sinbeta_q]

    // Corrections as in Eq. 3.2.39a and Eq. 3.2.36a
    let d2 = De_2_i * (L0 / L) - (epsilon2hat / L) * De_1_i
    let d3 = De_3_i * (L0 / L) - (epsilon3hat / L) * De_1_i
    let d1 = De_1_i + ((4.0 * epsilon2hat + epsilon3hat) * d2 + (epsilon2hat + 4.0 * epsilon3hat) * d3) / (30.0 * L0)

    var De_x_hat = zeros(3, 6)
    De_x_hat[0, ..] = d1
    De_x_hat[1, ..] = d2
    De_x_hat[2, ..] = d3

    (De, De_x_hat)
}

/// Computes the three 6x6 strain Hessian matrices `[H1, He2, He3]` for a beam element.
fn beam_hessian_matrices(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> Vec<Mat<float, ?, ?>, ?> {
    let L = hypot(dx, dy)
    let L3 = L^3
    let L5 = L3 * L^2
    let r = [dx, dy]

    let beta_p = beta0 + phi_p
    let beta_q = beta0 + phi_q
    let sp = sin(beta_p)
    let cp = cos(beta_p)
    let sq = sin(beta_q)
    let cq = cos(beta_q)

    let C2 = [sp, -cp]
    let C2p = [cp, sp]
    let C3 = [-sq, cq]
    let C3q = [-cq, -sq]

    let T2 = dot(C2, r)
    let T3 = dot(C3, r)
    let T2p = dot(C2p, r)
    let T3q = dot(C3q, r)
    let e2 = T2 * L0 / L
    let e3 = T3 * L0 / L

    let rr = outer(r, r)
    let I2 = eye(2)

    // Build He2 (6x6)
    let H2 = L0 * (-(outer(C2, r) + outer(r, C2)) / L3 - (T2 / L3) * I2 + (3.0 * T2 / L5) * rr)
    var He2 = zeros(6, 6)
    He2[0..2, 0..2] = H2
    He2[0..2, 3..5] = -H2
    He2[3..5, 0..2] = -H2
    He2[3..5, 3..5] = H2

    let He2p = L0 * (C2p / L - (T2p / L3) * r)
    He2[0..2, 2] = -He2p
    He2[3..5, 2] = He2p
    He2[2, 0..2] = -He2p
    He2[2, 3..5] = He2p
    He2[2, 2] = -e2

    // Build He3 (6x6)
    let H3 = L0 * (-(outer(C3, r) + outer(r, C3)) / L3 - (T3 / L3) * I2 + (3.0 * T3 / L5) * rr)
    var He3 = zeros(6, 6)
    He3[0..2, 0..2] = H3
    He3[0..2, 3..5] = -H3
    He3[3..5, 0..2] = -H3
    He3[3..5, 3..5] = H3

    let He3q = L0 * (C3q / L - (T3q / L3) * r)
    He3[0..2, 5] = -He3q
    He3[3..5, 5] = He3q
    He3[5, 0..2] = -He3q
    He3[5, 3..5] = He3q
    He3[5, 5] = -e3

    // Build H1 (6x6)
    let De1 = [-dx / L, -dy / L, 0.0, dx / L, dy / L, 0.0]
    let De2 = [-sp, cp, dx * cp + dy * sp, sp, -cp, 0.0]
    let De3 = [sq, -cq, 0.0, -sq, cq, -dx * cq - dy * sq]
    let De2hat = De2 * (L0 / L) - (e2 / L) * De1
    let De3hat = De3 * (L0 / L) - (e3 / L) * De1

    let n = [-dy, dx, 0.0, dy, -dx, 0.0]
    let h_bend = (4.0 * e2 + e3) * He2 +
        (e2 + 4.0 * e3) * He3 +
        4.0 * outer(De2hat, De2hat) +
        outer(De2hat, De3hat) +
        outer(De3hat, De2hat) +
        4.0 * outer(De3hat, De3hat)
    let H1 = outer(n, n) / L3 + h_bend / (30.0 * L0)

    [H1, He2, He3]
}

/// Zero 3x3 stiffness matrix for rigid beam elements.
fn rigid_beam_stiffness_matrix(L0: float) -> Mat<float, ?, ?> {
    zeros(3, 3)
}

/// 3x3 Timoshenko beam stiffness matrix for a rectangular flexible beam (Eq. 4.3.16).
fn rect_flex_beam_stiffness_matrix(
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
    let phi = 12.0 * EI / (G * A * k * L0^2)
    let diag = (4.0 + phi) * EI / ((1.0 + phi) * L0^3)
    let off = (-2.0 + phi) * EI / ((1.0 + phi) * L0^3)

    [
        EA / L0, 0.0, 0.0;
        0.0, diag, off;
        0.0, off, diag;
    ]
}

/// Mass of a rectangular beam segment of length `L0`.
fn rect_beam_mass(width: float, height: float, density: float, L0: float) -> float {
    validate_length(L0)
    density * width * height * L0
}

fn eval_section_von_mises(
    N: float,
    Q: float,
    moment: float,
    width: float,
    height: float,
    y: float,
) -> float {
    let sigma_x = N / (width * height) - 12.0 * moment * y / (width * height^3)
    let tau_xy = 3.0 * Q / (2.0 * width * height) * (1.0 - 4.0 * y * y / (height * height))
    sqrt(sigma_x * sigma_x + 3.0 * tau_xy * tau_xy)
}

/// Maximum von Mises stress in the rectangular cross section at normalized position `xi in [0, 1]`.
fn rect_beam_stress_at(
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
    assert width > 0.0 && height > 0.0, "Section width and height must be positive."
    let L = hypot(dx, dy)
    assert L0 > 0.0 && L > 0.0 && xi >= 0.0 && xi <= 1.0, "Section position must be within a positive-length element."
    assert sigma.len() == 3, "Element output does not contain 3 generalized stresses."

    let sigma1_hat = sigma[0]
    let sigma2_hat = sigma[1]
    let sigma3_hat = sigma[2]

    let beta = atan2(dy, dx)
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
    var best_vm = eval_section_von_mises(N, Q, moment, width, height, -half_h)

    var candidates: Vec<float, ?> = [half_h]
    for ry in roots {
        if abs(ry) <= half_h {
            candidates.push(ry)
        }
    }
    for cy in candidates {
        let vm_c = eval_section_von_mises(N, Q, moment, width, height, cy)
        if vm_c > best_vm {
            best_vm = vm_c
        }
    }

    best_vm
}
