// Truss element formulations:
// - Truss enum (Rigid, PhysicalRigid, Flex) implementing `ElementBehavior`
// - Axial stress

use model.{ElementBehavior}

/// Truss element behavior (1 generalized axial strain per element).
pub enum Truss {
    /// Rigid truss element behavior without mass or stress calculations.
    Rigid
    /// Rigid truss element behavior with cross-sectional area `A` and density.
    PhysicalRigid(A: float, density: float)
    /// Flexible axial truss element behavior.
    Flex(E: float, A: float, density: float)
}

impl ElementBehavior for Truss {
    fn free_generalized_strains(self) -> Vec<bool, ?> {
        match self {
            Flex(..) => [true]
            Rigid | PhysicalRigid(..) => [false]
        }
    }

    fn stiffness_matrix(self, L0: float) -> Mat<float, ?, ?> {
        match self {
            Flex(E, A, _) => flex_truss_stiffness_matrix(E, A, L0)
            Rigid | PhysicalRigid(..) => rigid_truss_stiffness_matrix(L0)
        }
    }

    fn mass(self, L0: float) -> float {
        match self {
            PhysicalRigid(A, density) | Flex(_, A, density) => truss_mass(A, density, L0)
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
        truss_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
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
        truss_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)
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
            PhysicalRigid(A, _) | Flex(_, A, _) => truss_stress_at(sigma, A, xi)
            Rigid => panic("Rigid truss element does not support stress calculations.")
        }
    }
}

fn validate_length(L0: float) {
    assert L0 > 0.0, "Element length must be positive."
}

/// Computes generalized truss strain `[L - L0]` and 1x6 strain Jacobian `De_x`.
fn truss_D_matrices(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> (Vec<float, ?>, Mat<float, ?, ?>) {
    let L = hypot(dx, dy)
    let epsilon: Vec<float, ?> = [L - L0]
    var De_x = zeros(1, 6)
    De_x[0, ..] = [-dx / L, -dy / L, 0.0, dx / L, dy / L, 0.0]
    (epsilon, De_x)
}

/// Computes the single 6x6 axial strain Hessian `[H1]` for a truss element.
fn truss_hessian_matrices(
    dx: float,
    dy: float,
    phi_p: float,
    phi_q: float,
    L0: float,
    beta0: float,
) -> Vec<Mat<float, ?, ?>, ?> {
    let L = hypot(dx, dy)
    let n = [-dy, dx, 0.0, dy, -dx, 0.0]
    [outer(n, n) / (L^3)]
}

/// Zero 1x1 stiffness matrix for rigid truss elements.
fn rigid_truss_stiffness_matrix(L0: float) -> Mat<float, ?, ?> {
    zeros(1, 1)
}

/// 1x1 axial stiffness matrix `[[E * A / L0]]` for a flexible truss element.
fn flex_truss_stiffness_matrix(E: float, A: float, L0: float) -> Mat<float, ?, ?> {
    validate_length(L0)
    var S = zeros(1, 1)
    S[0, 0] = E * A / L0
    S
}

/// Mass of a truss element with cross-sectional area `A` and density.
fn truss_mass(A: float, density: float, L0: float) -> float {
    validate_length(L0)
    density * A * L0
}

/// Axial stress `sigma[0] / A` for a truss element.
fn truss_stress_at(sigma: Vec<float, ?>, A: float, xi: float) -> float {
    assert A > 0.0, "Cross-sectional area A must be positive."
    sigma[0] / A
}
