// Solver output data structures and element stress post-processing.

use elements.beam_elements
use elements.truss_elements
use elements.elements.{ElementSection}

/// Deformed state of a single solver node at a load step.
pub struct NodeOutput {
    pub x: float
    pub y: float
    pub rotation: float
    pub label: Option<str>
    /// Original model node index (`None` for intermediate `nbeams` subdivision nodes).
    pub node_id: Option<int>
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
            ElementSection.NoSection => panic("Element type does not support stress calculations.")
        }
    }
}

/// Complete equilibrium state at a single load step.
pub struct StepOutput {
    pub nodes: Vec<NodeOutput, ?>
    pub elements: Vec<ElementOutput, ?>
    pub iterations: int
    /// Converged mixed state vector `p = [x_f, epsilon_f, sigma_p, sigma_f]` for this step.
    pub p: Vec<float, ?> = []
    /// Tangent Jacobian `J(p, mu)` at convergence (used for single-solve implicit sensitivities).
    pub J: Mat<float, ?, ?> = zeros(0, 0)
}

impl StepOutput {
    /// Finds a node output by its string label.
    pub fn get_node_by_label(self, label: str) -> NodeOutput {
        for nd in self.nodes {
            if nd.label == Some(label) {
                return nd
            }
        }
        panic("Node with label '${label}' not found in step output.")
    }

    /// Finds a node output by its original integer index in `Model.nodes`.
    pub fn get_node_by_id(self, node_id: int) -> NodeOutput {
        for nd in self.nodes {
            if nd.node_id == Some(node_id) {
                return nd
            }
        }
        panic("Node with id ${node_id} not found in step output.")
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
