// Enum-based ElementBehavior abstraction dispatching to beam and truss element modules.

use beam_elements
use truss_elements

/// Section metadata attached to an `ElementOutput` for stress and gradient post-processing.
pub enum ElementSection {
    /// Element without physical section properties (no stress output).
    NoSection
    /// Rectangular beam cross-section (`width`, `height`).
    RectBeam(width: float, height: float)
    /// Truss cross-sectional area (`A`).
    Truss(A: float)
}

/// Polymorphic element behavior supporting all beam and truss formulations,
/// with each variant storing only the properties required by that element type.
pub enum ElementBehavior {
    /// Rigid beam element behavior without mass or stress calculations.
    RigidBeam
    /// Rigid beam element behavior with rectangular cross-section and density.
    RectRigidBeam(width: float, height: float, density: float)
    /// Flexible Timoshenko beam element behavior with rectangular cross-section.
    RectFlexBeam(E: float, G: float, width: float, height: float, density: float)
    /// Rigid truss element behavior without mass or stress calculations.
    RigidTruss
    /// Rigid truss element behavior with cross-sectional area `A` and density.
    PhysicalRigidTruss(A: float, density: float)
    /// Flexible axial truss element behavior.
    FlexTruss(E: float, A: float, density: float)
}

impl ElementBehavior {
    /// Returns `true` for beam elements (3 generalized strains).
    pub fn is_beam(self) -> bool {
        match self {
            RigidBeam => true
            RectRigidBeam(_, _, _) => true
            RectFlexBeam(_, _, _, _, _) => true
            _ => false
        }
    }

    /// Returns `true` for truss elements (1 generalized strain).
    pub fn is_truss(self) -> bool {
        !self.is_beam()
    }

    /// Returns the section descriptor used by `ElementOutput` for stress calculations.
    pub fn section(self) -> ElementSection {
        match self {
            RectRigidBeam(width, height, _) => ElementSection.RectBeam(width, height)
            RectFlexBeam(_, _, width, height, _) => ElementSection.RectBeam(width, height)
            PhysicalRigidTruss(A, _) => ElementSection.Truss(A)
            FlexTruss(_, A, _) => ElementSection.Truss(A)
            _ => ElementSection.NoSection
        }
    }

    /// Returns a boolean mask indicating which generalized strains are free (`true`)
    /// vs prescribed (`false`).
    pub fn free_generalized_strains(self) -> Vec<bool, ?> {
        match self {
            RectFlexBeam(_, _, _, _, _) => [true, true, true]
            RigidBeam => [false, false, false]
            RectRigidBeam(_, _, _) => [false, false, false]
            FlexTruss(_, _, _) => [true]
            RigidTruss => [false]
            PhysicalRigidTruss(_, _) => [false]
        }
    }

    /// Returns the elemental stiffness matrix `S_e` for initial length `L0`.
    pub fn stiffness_matrix(self, L0: float) -> Mat<float, ?, ?> {
        match self {
            RectFlexBeam(E, G, width, height, _) => beam_elements.rect_flex_beam_stiffness_matrix(E, G, width, height, L0)
            RigidBeam => beam_elements.rigid_beam_stiffness_matrix(L0)
            RectRigidBeam(_, _, _) => beam_elements.rigid_beam_stiffness_matrix(L0)
            FlexTruss(E, A, _) => truss_elements.flex_truss_stiffness_matrix(E, A, L0)
            RigidTruss => truss_elements.rigid_truss_stiffness_matrix(L0)
            PhysicalRigidTruss(_, _) => truss_elements.rigid_truss_stiffness_matrix(L0)
        }
    }

    /// Returns `(has_derivative, dS_e / d(parameter))` for initial length `L0`.
    pub fn stiffness_matrix_derivative(self, L0: float, parameter: str) -> (bool, Mat<float, ?, ?>) {
        match self {
            RectFlexBeam(E, G, width, height, _) => beam_elements.rect_flex_beam_stiffness_matrix_derivative(E, G, width, height, L0, parameter)
            FlexTruss(E, A, _) => truss_elements.flex_truss_stiffness_matrix_derivative(E, A, L0, parameter)
            RigidBeam => (false, zeros(3, 3))
            RectRigidBeam(_, _, _) => (false, zeros(3, 3))
            RigidTruss => (false, zeros(1, 1))
            PhysicalRigidTruss(_, _) => (false, zeros(1, 1))
        }
    }

    /// Returns the element mass for initial length `L0`.
    pub fn mass(self, L0: float) -> float {
        match self {
            RectRigidBeam(width, height, density) => beam_elements.rect_beam_mass(width, height, density, L0)
            RectFlexBeam(_, _, width, height, density) => beam_elements.rect_beam_mass(width, height, density, L0)
            PhysicalRigidTruss(A, density) => truss_elements.truss_mass(A, density, L0)
            FlexTruss(_, A, density) => truss_elements.truss_mass(A, density, L0)
            _ => 0.0
        }
    }

    /// Returns the partial derivative `dm / d(parameter)` for initial length `L0`.
    pub fn mass_derivative(self, L0: float, parameter: str) -> float {
        match self {
            RectRigidBeam(width, height, density) => beam_elements.rect_beam_mass_derivative(width, height, density, L0, parameter)
            RectFlexBeam(_, _, width, height, density) => beam_elements.rect_beam_mass_derivative(width, height, density, L0, parameter)
            PhysicalRigidTruss(A, density) => truss_elements.truss_mass_derivative(A, density, L0, parameter)
            FlexTruss(_, A, density) => truss_elements.truss_mass_derivative(A, density, L0, parameter)
            _ => 0.0
        }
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
