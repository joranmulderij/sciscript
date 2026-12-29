// Truss element formulations:
// - RigidTrussElementBehavior
// - PhysicalRigidTrussElementBehavior
// - FlexTrussElementBehavior
// - Axial stress and analytical gradients

use util

fn validate_length(L0: float) {
    assert L0 > 0.0, "Element length must be positive."
}

/// Computes generalized truss strain `[L - L0]` and 1x6 strain Jacobian `De_x`.
pub fn truss_D_matrices(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> (Vec<float, ?>, Mat<float, ?, ?>) {
    let L = util.hypot(dx, dy)
    let epsilon: Vec<float, ?> = [L - L0]
    var De_x = zeros(1, 6)
    De_x[0, 0] = -dx / L
    De_x[0, 1] = -dy / L
    De_x[0, 3] = dx / L
    De_x[0, 4] = dy / L
    (epsilon, De_x)
}

/// Computes initial-geometry partial derivatives `(dD/dL0, dD/dbeta0, dD_x/dL0, dD_x/dbeta0)`.
pub fn truss_D_geometry_derivatives(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> (Vec<float, ?>, Vec<float, ?>, Mat<float, ?, ?>, Mat<float, ?, ?>) {
    let dD_dL0: Vec<float, ?> = [-1.0]
    let dD_dbeta0: Vec<float, ?> = [0.0]
    let dDx_dL0 = zeros(1, 6)
    let dDx_dbeta0 = zeros(1, 6)
    (dD_dL0, dD_dbeta0, dDx_dL0, dDx_dbeta0)
}

/// Computes the single 6x6 axial strain Hessian `[H1]` for a truss element.
pub fn truss_hessian_matrices(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> Vec<Mat<float, ?, ?>, ?> {
    let L = util.hypot(dx, dy)
    let n: Vec<float, ?> = [-dy, dx, 0.0, dy, -dx, 0.0]
    let H1 = util.outer(n, n) / (L * L * L)
    [H1]
}

/// Zero 1x1 stiffness matrix for rigid truss elements.
pub fn rigid_truss_stiffness_matrix(L0: float) -> Mat<float, ?, ?> {
    zeros(1, 1)
}

/// 1x1 axial stiffness matrix `[[E * A / L0]]` for a flexible truss element.
pub fn flex_truss_stiffness_matrix(E: float, A: float, L0: float) -> Mat<float, ?, ?> {
    validate_length(L0)
    var S = zeros(1, 1)
    S[0, 0] = E * A / L0
    S
}

/// Partial derivative `dS_e / d(parameter)` for a flexible truss element.
pub fn flex_truss_stiffness_matrix_derivative(
    E: float,
    A: float,
    L0: float,
    parameter: str,
) -> (bool, Mat<float, ?, ?>) {
    validate_length(L0)
    var dS = zeros(1, 1)
    if parameter == "A" {
        dS[0, 0] = E / L0
        return (true, dS)
    }
    if parameter == "E" {
        dS[0, 0] = A / L0
        return (true, dS)
    }
    if parameter == "L0" {
        dS[0, 0] = -E * A / (L0 * L0)
        return (true, dS)
    }
    (false, dS)
}

/// Mass of a truss element with cross-sectional area `A` and density.
pub fn truss_mass(A: float, density: float, L0: float) -> float {
    validate_length(L0)
    density * A * L0
}

/// Partial derivative `dm / d(parameter)` for a truss element.
pub fn truss_mass_derivative(A: float, density: float, L0: float, parameter: str) -> float {
    validate_length(L0)
    match parameter {
        "A" => density * L0
        "density" => A * L0
        "L0" => density * A
        _ => 0.0
    }
}

/// Axial stress `sigma[0] / A` for a truss element.
pub fn truss_stress_at(sigma: Vec<float, ?>, A: float, xi: float) -> float {
    assert A > 0.0, "Cross-sectional area A must be positive."
    sigma[0] / A
}

/// Analytical gradients `(d_stress/d_coords, d_stress/d_sigma)` for a truss element.
pub fn truss_stress_state_vector_gradient_at(A: float, xi: float) -> (Vec<float, ?>, Vec<float, ?>) {
    assert A > 0.0, "Cross-sectional area A must be positive."
    (zeros(6), [1.0 / A])
}

/// Analytical explicit partial derivative of truss stress with respect to `"A"`.
pub fn truss_stress_property_gradient_at(
    sigma: Vec<float, ?>,
    A: float,
    xi: float,
    parameter: str,
) -> float {
    assert A > 0.0, "Cross-sectional area A must be positive."
    if parameter == "A" {
        return -sigma[0] / (A * A)
    }
    0.0
}
