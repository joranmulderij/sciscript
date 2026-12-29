// Unified ElementBehavior abstraction dispatching to beam and truss element modules.

use beam_elements
use truss_elements

pub const KIND_RIGID_BEAM: int = 0
pub const KIND_RECT_RIGID_BEAM: int = 1
pub const KIND_RECT_FLEX_BEAM: int = 2
pub const KIND_RIGID_TRUSS: int = 3
pub const KIND_PHYSICAL_RIGID_TRUSS: int = 4
pub const KIND_FLEX_TRUSS: int = 5

/// Polymorphic element behavior supporting all beam and truss formulations:
/// - `ElementBehavior.rigid_beam()`
/// - `ElementBehavior.rect_rigid_beam(width, height, density)`
/// - `ElementBehavior.rect_flex_beam(E, G, width, height, density)`
/// - `ElementBehavior.rigid_truss()`
/// - `ElementBehavior.physical_rigid_truss(A, density)`
/// - `ElementBehavior.flex_truss(E, A, density)`
pub struct ElementBehavior {
    pub kind: int
    pub E: float = 0.0
    pub G: float = 0.0
    pub width: float = 0.0
    pub height: float = 0.0
    pub A: float = 0.0
    pub density: float = 0.0
}

impl ElementBehavior {
    /// Rigid beam element behavior without mass or stress calculations.
    pub fn rigid_beam() -> Self {
        ElementBehavior { kind: KIND_RIGID_BEAM }
    }

    /// Rigid beam element behavior with rectangular cross-section and density.
    pub fn rect_rigid_beam(width: float, height: float, density: float) -> Self {
        assert width > 0.0 && height > 0.0, "Section width and height must be positive."
        ElementBehavior {
            kind: KIND_RECT_RIGID_BEAM,
            width: width,
            height: height,
            density: density,
        }
    }

    /// Flexible Timoshenko beam element behavior with rectangular cross-section.
    pub fn rect_flex_beam(E: float, G: float, width: float, height: float, density: float) -> Self {
        assert width > 0.0 && height > 0.0, "Section width and height must be positive."
        ElementBehavior {
            kind: KIND_RECT_FLEX_BEAM,
            E: E,
            G: G,
            width: width,
            height: height,
            density: density,
        }
    }

    /// Rigid truss element behavior without mass or stress calculations.
    pub fn rigid_truss() -> Self {
        ElementBehavior { kind: KIND_RIGID_TRUSS }
    }

    /// Rigid truss element behavior with cross-sectional area `A` and density.
    pub fn physical_rigid_truss(A: float, density: float) -> Self {
        assert A > 0.0, "Cross-sectional area A must be positive."
        ElementBehavior {
            kind: KIND_PHYSICAL_RIGID_TRUSS,
            A: A,
            density: density,
        }
    }

    /// Flexible axial truss element behavior.
    pub fn flex_truss(E: float, A: float, density: float) -> Self {
        assert A > 0.0, "Cross-sectional area A must be positive."
        ElementBehavior {
            kind: KIND_FLEX_TRUSS,
            E: E,
            A: A,
            density: density,
        }
    }

    /// Returns `true` for beam elements (3 generalized strains).
    pub fn is_beam(self) -> bool {
        self.kind == KIND_RIGID_BEAM
            || self.kind == KIND_RECT_RIGID_BEAM
            || self.kind == KIND_RECT_FLEX_BEAM
    }

    /// Returns `true` for truss elements (1 generalized strain).
    pub fn is_truss(self) -> bool {
        !self.is_beam()
    }

    /// Returns a boolean mask indicating which generalized strains are free (`true`)
    /// vs prescribed (`false`).
    pub fn free_generalized_strains(self) -> Vec<bool, ?> {
        if self.kind == KIND_RECT_FLEX_BEAM {
            return [true, true, true]
        }
        if self.kind == KIND_RIGID_BEAM || self.kind == KIND_RECT_RIGID_BEAM {
            return [false, false, false]
        }
        if self.kind == KIND_FLEX_TRUSS {
            return [true]
        }
        [false]
    }

    /// Returns the elemental stiffness matrix `S_e` for initial length `L0`.
    pub fn stiffness_matrix(self, L0: float) -> Mat<float, ?, ?> {
        if self.kind == KIND_RECT_FLEX_BEAM {
            return beam_elements.rect_flex_beam_stiffness_matrix(
                self.E,
                self.G,
                self.width,
                self.height,
                L0,
            )
        }
        if self.kind == KIND_RIGID_BEAM || self.kind == KIND_RECT_RIGID_BEAM {
            return beam_elements.rigid_beam_stiffness_matrix(L0)
        }
        if self.kind == KIND_FLEX_TRUSS {
            return truss_elements.flex_truss_stiffness_matrix(self.E, self.A, L0)
        }
        truss_elements.rigid_truss_stiffness_matrix(L0)
    }

    /// Returns `(has_derivative, dS_e / d(parameter))` for initial length `L0`.
    pub fn stiffness_matrix_derivative(self, L0: float, parameter: str) -> (bool, Mat<float, ?, ?>) {
        if self.kind == KIND_RECT_FLEX_BEAM {
            return beam_elements.rect_flex_beam_stiffness_matrix_derivative(
                self.E,
                self.G,
                self.width,
                self.height,
                L0,
                parameter,
            )
        }
        if self.kind == KIND_FLEX_TRUSS {
            return truss_elements.flex_truss_stiffness_matrix_derivative(
                self.E,
                self.A,
                L0,
                parameter,
            )
        }
        if self.is_beam() {
            return (false, zeros(3, 3))
        }
        (false, zeros(1, 1))
    }

    /// Returns the element mass for initial length `L0`.
    pub fn mass(self, L0: float) -> float {
        if self.kind == KIND_RECT_RIGID_BEAM || self.kind == KIND_RECT_FLEX_BEAM {
            return beam_elements.rect_beam_mass(self.width, self.height, self.density, L0)
        }
        if self.kind == KIND_PHYSICAL_RIGID_TRUSS || self.kind == KIND_FLEX_TRUSS {
            return truss_elements.truss_mass(self.A, self.density, L0)
        }
        0.0
    }

    /// Returns the partial derivative `dm / d(parameter)` for initial length `L0`.
    pub fn mass_derivative(self, L0: float, parameter: str) -> float {
        if self.kind == KIND_RECT_RIGID_BEAM || self.kind == KIND_RECT_FLEX_BEAM {
            return beam_elements.rect_beam_mass_derivative(
                self.width,
                self.height,
                self.density,
                L0,
                parameter,
            )
        }
        if self.kind == KIND_PHYSICAL_RIGID_TRUSS || self.kind == KIND_FLEX_TRUSS {
            return truss_elements.truss_mass_derivative(self.A, self.density, L0, parameter)
        }
        0.0
    }

    /// Computes element generalized strains `De` and Jacobian `De_x`.
    pub fn element_D_matrices(
        self,
        dx: float,
        dy: float,
        phi_p: float,
        phi_q: float,
        L0: float,
        beta0: float,
    ) -> (Vec<float, ?>, Mat<float, ?, ?>) {
        if self.is_beam() {
            return beam_elements.beam_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
        }
        truss_elements.truss_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    }

    /// Computes `(dD/dL0, dD/dbeta0, dD_x/dL0, dD_x/dbeta0)` at fixed deformed coordinates.
    pub fn element_D_geometry_derivatives(
        self,
        dx: float,
        dy: float,
        phi_p: float,
        phi_q: float,
        L0: float,
        beta0: float,
    ) -> (Vec<float, ?>, Vec<float, ?>, Mat<float, ?, ?>, Mat<float, ?, ?>) {
        if self.is_beam() {
            return beam_elements.beam_D_geometry_derivatives(dx, dy, phi_p, phi_q, L0, beta0)
        }
        truss_elements.truss_D_geometry_derivatives(dx, dy, phi_p, phi_q, L0, beta0)
    }

    /// Returns one 6x6 strain Hessian matrix per generalized strain.
    pub fn element_hessian_matrices(
        self,
        dx: float,
        dy: float,
        phi_p: float,
        phi_q: float,
        L0: float,
        beta0: float,
    ) -> Vec<Mat<float, ?, ?>, ?> {
        if self.is_beam() {
            return beam_elements.beam_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)
        }
        truss_elements.truss_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    }
}
