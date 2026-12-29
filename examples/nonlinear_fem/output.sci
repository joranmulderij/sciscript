// Solver output data structures and element stress / gradient post-processing.

use elements.beam_elements
use elements.truss_elements
use elements.elements.{ElementSection}

/// Deformed state of a single solver node at a load step.
pub struct NodeOutput {
    pub x: float
    pub y: float
    pub rotation: float
    pub label: str
    /// Original model node index (`-1` for intermediate `nbeams` subdivision nodes).
    pub node_id: int
}

/// Deformed state, generalized strains/stresses, and section metadata for a single element.
pub struct ElementOutput {
    pub node1: int
    pub node2: int
    pub dx: float
    pub dy: float
    pub phi_p: float
    pub phi_q: float
    pub L0: float
    pub beta0: float
    pub epsilon: Vec<float, ?>
    pub sigma: Vec<float, ?>
    pub section: ElementSection = ElementSection.NoSection
}

impl ElementOutput {
    /// Computes maximum von Mises stress (rectangular beam) or axial stress (truss)
    /// at normalized longitudinal position `xi in [0, 1]`.
    pub fn get_stress_at(self, xi: float) -> float {
        match self.section {
            ElementSection.RectBeam(width, height) => beam_elements.rect_beam_stress_at(self.dx, self.dy, self.phi_p, self.phi_q, self.L0, self.beta0, self.sigma, width, height, xi)
            ElementSection.Truss(A) => truss_elements.truss_stress_at(self.sigma, A, xi)
            ElementSection.NoSection => {
                assert false, "Element type does not support stress calculations."
                0.0
            }
        }
    }

    /// Returns `(d_stress/d_coords, d_stress/d_sigma)` with respect to deformed element
    /// coordinates `[x_p, y_p, phi_p, x_q, y_q, phi_q]` and generalized stresses.
    pub fn get_stress_state_vector_gradient_at(
        self,
        xi: float,
    ) -> (Vec<float, ?>, Vec<float, ?>) {
        match self.section {
            ElementSection.RectBeam(width, height) => beam_elements.rect_beam_stress_state_vector_gradient_at(self.dx, self.dy, self.phi_p, self.phi_q, self.L0, self.beta0, self.sigma, width, height, xi)
            ElementSection.Truss(A) => truss_elements.truss_stress_state_vector_gradient_at(A, xi)
            ElementSection.NoSection => {
                assert false, "Element type does not support analytical stress gradients."
                (zeros(6), zeros(0))
            }
        }
    }

    /// Returns explicit partial derivatives `(d_stress/dL0, d_stress/dbeta0)` at fixed
    /// deformed coordinates and generalized stresses.
    pub fn get_stress_geometry_gradient_at(self, xi: float) -> (float, float) {
        match self.section {
            ElementSection.RectBeam(width, height) => beam_elements.rect_beam_stress_geometry_gradient_at(self.dx, self.dy, self.phi_p, self.phi_q, self.L0, self.beta0, self.sigma, width, height, xi)
            _ => (0.0, 0.0)
        }
    }

    /// Returns explicit partial derivative of stress at `xi` with respect to an element property.
    pub fn get_stress_property_gradient_at(self, xi: float, parameter: str) -> float {
        match self.section {
            ElementSection.RectBeam(width, height) => beam_elements.rect_beam_stress_property_gradient_at(self.dx, self.dy, self.phi_p, self.phi_q, self.L0, self.beta0, self.sigma, width, height, xi, parameter)
            ElementSection.Truss(A) => truss_elements.truss_stress_property_gradient_at(self.sigma, A, xi, parameter)
            ElementSection.NoSection => 0.0
        }
    }
}

/// Complete equilibrium state at a single load step.
pub struct StepOutput {
    pub nodes: Vec<NodeOutput, ?>
    pub elements: Vec<ElementOutput, ?>
    pub has_jacobian: bool
    pub jacobian: Mat<float, ?, ?>
    pub iterations: int
}

impl StepOutput {
    /// Finds a node output by its string label.
    pub fn get_node_by_label(self, label: str) -> NodeOutput {
        for i in 0..self.nodes.len() {
            if self.nodes[i].label == label {
                return self.nodes[i]
            }
        }
        assert false, "Node with label not found in step output."
        self.nodes[0]
    }

    /// Finds a node output by its original integer index in `Model.nodes`.
    pub fn get_node_by_id(self, node_id: int) -> NodeOutput {
        for i in 0..self.nodes.len() {
            if self.nodes[i].node_id == node_id {
                return self.nodes[i]
            }
        }
        assert false, "Node with id not found in step output."
        self.nodes[0]
    }
}

/// Trajectory of equilibrium states across all load steps (step 0 is the unloaded state).
pub struct SolverOutput {
    pub steps: Vec<StepOutput, ?>
}

impl SolverOutput {
    /// Returns the final converged load step.
    pub fn last_step(self) -> StepOutput {
        self.steps[-1]
    }
}
