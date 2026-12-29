// Structural model definitions: Node, Element, and Model.

use elements.elements.{ElementBehavior}

/// A 2D structural node with position, applied loads, boundary conditions, and optional label.
pub struct Node {
    pub x: float
    pub y: float
    pub fx: float = 0.0
    pub fy: float = 0.0
    pub moment: float = 0.0
    pub fix_x: bool = false
    pub fix_y: bool = false
    pub fix_rot: bool = false
    pub label: str = ""
}

impl Node {
    /// Constructs a node; setting `fix_pos: true` fixes both `x` and `y` translations.
    pub fn new(
        x: float,
        y: float,
        fx: float = 0.0,
        fy: float = 0.0,
        moment: float = 0.0,
        fix_pos: bool = false,
        fix_x: bool = false,
        fix_y: bool = false,
        fix_rot: bool = false,
        label: str = "",
    ) -> Self {
        Node {
            x: x,
            y: y,
            fx: fx,
            fy: fy,
            moment: moment,
            fix_x: fix_pos || fix_x,
            fix_y: fix_pos || fix_y,
            fix_rot: fix_rot,
            label: label,
        }
    }
}

/// A structural element connecting two model nodes (referenced by index or by string label),
/// optionally subdivided into `nbeams` equal-length segments.
pub struct Element {
    pub node1_idx: int = -1
    pub node2_idx: int = -1
    pub node1_label: str = ""
    pub node2_label: str = ""
    pub properties: ElementBehavior
    pub nbeams: int = 1
}

impl Element {
    /// Connects two nodes specified by their integer indices in `Model.nodes`.
    pub fn by_index(
        node1: int,
        node2: int,
        properties: ElementBehavior,
        nbeams: int = 1,
    ) -> Self {
        assert nbeams >= 1, "nbeams must be at least 1."
        Element {
            node1_idx: node1,
            node2_idx: node2,
            properties: properties,
            nbeams: nbeams,
        }
    }

    /// Connects two nodes specified by their string `Node.label`s.
    pub fn by_label(
        node1: str,
        node2: str,
        properties: ElementBehavior,
        nbeams: int = 1,
    ) -> Self {
        assert nbeams >= 1, "nbeams must be at least 1."
        Element {
            node1_label: node1,
            node2_label: node2,
            properties: properties,
            nbeams: nbeams,
        }
    }
}

/// Complete 2D nonlinear finite-element structural model.
pub struct Model {
    pub nodes: Vec<Node, ?>
    pub elements: Vec<Element, ?>
}

impl Model {
    pub fn new(nodes: Vec<Node, ?>, elements: Vec<Element, ?>) -> Self {
        Model {
            nodes: nodes,
            elements: elements,
        }
    }

    /// Resolves a node reference given either a non-negative index or a non-empty label.
    pub fn resolve_node_index(self, idx: int, label: str) -> int {
        if idx >= 0 {
            assert idx < self.nodes.len(), "Node index out of bounds."
            return idx
        }
        assert label != "", "Element endpoint must specify a node index or label."
        for i in 0..self.nodes.len() {
            if self.nodes[i].label == label {
                return i
            }
        }
        assert false, "Node with label not found."
        -1
    }

    /// Returns the node at integer index `idx`.
    pub fn get_node_by_index(self, idx: int) -> Node {
        self.nodes[idx]
    }

    /// Returns the first node matching string `label`.
    pub fn get_node_by_label(self, label: str) -> Node {
        let idx = self.resolve_node_index(-1, label)
        self.nodes[idx]
    }
}
