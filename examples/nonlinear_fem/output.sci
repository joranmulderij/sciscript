// Solver output data structures and element stress post-processing.

use model.{ElementBehavior}

/// Deformed state of a single solver node at a load step.
pub struct NodeOutput {
    pub x: float
    pub y: float
    pub rotation: float
    pub label: Option<str>
    /// Original model node index (`None` for intermediate `nbeams` subdivision nodes).
    pub node_id: Option<int>
}

/// Deformed state, generalized strains/stresses, and element behavior for a single element.
pub struct ElementOutput<E: ElementBehavior> {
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
    pub element: E
}

impl<E: ElementBehavior> ElementOutput<E> {
    /// Computes element stress at normalized longitudinal position `xi in [0, 1]`.
    pub fn get_stress_at(self, xi: float) -> float {
        self.element.stress_at(
            self.dx,
            self.dy,
            self.phi_p,
            self.phi_q,
            self.L0,
            self.beta0,
            self.sigma,
            xi,
        )
    }
}

/// Complete equilibrium state at a single load step.
pub struct StepOutput<E: ElementBehavior> {
    pub nodes: Vec<NodeOutput, ?>
    pub elements: Vec<ElementOutput<E>, ?>
    pub iterations: int
}

impl<E: ElementBehavior> StepOutput<E> {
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
pub struct SolverOutput<E: ElementBehavior> {
    pub steps: Vec<StepOutput<E>, ?>
}

impl<E: ElementBehavior> SolverOutput<E> {
    /// Returns the final converged load step.
    pub fn last_step(self) -> StepOutput<E> {
        self.steps[-1]
    }
}
