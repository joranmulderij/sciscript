// Structural model definitions: Node, Element, and Model.

use elements.elements.{ElementBehavior}

/// Reference to a node in a `Model`, either by integer index or by string label.
pub enum NodeRef {
    Index(idx: int)
    Label(label: str)
}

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
    pub label: Option<str> = None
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
        let opt_label = if label == "" { None } else { Some(label) }
        Node {
            x: x,
            y: y,
            fx: fx,
            fy: fy,
            moment: moment,
            fix_x: fix_pos || fix_x,
            fix_y: fix_pos || fix_y,
            fix_rot: fix_rot,
            label: opt_label,
        }
    }
}

/// A structural element connecting two model nodes (referenced by index or by string label),
/// optionally subdivided into `nbeams` equal-length segments.
pub struct Element {
    pub node1: NodeRef
    pub node2: NodeRef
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
            node1: NodeRef.Index(node1),
            node2: NodeRef.Index(node2),
            properties: properties,
            nbeams: nbeams,
        }
    }

    /// Connects two nodes specified by their string `Node.label`s.
    pub fn by_labels(
        node1: str,
        node2: str,
        properties: ElementBehavior,
        nbeams: int = 1,
    ) -> Self {
        assert nbeams >= 1, "nbeams must be at least 1."
        Element {
            node1: NodeRef.Label(node1),
            node2: NodeRef.Label(node2),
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

    /// Resolves a `NodeRef` to its integer index in `self.nodes`.
    pub fn resolve_node_index(self, node_ref: NodeRef) -> int {
        match node_ref {
            NodeRef.Index(idx) => {
                assert idx >= 0 && idx < self.nodes.len(), "Node index out of bounds."
                idx
            }
            NodeRef.Label(label) => {
                for (i, nd) in enumerate(self.nodes) {
                    if nd.label == Some(label) {
                        return i
                    }
                }
                panic("Node with label '${label}' not found.")
            }
        }
    }

    /// Returns the node at integer index `idx`.
    pub fn get_node_by_index(self, idx: int) -> Node {
        self.nodes[idx]
    }

    /// Returns the first node matching string `label`.
    pub fn get_node_by_label(self, label: str) -> Node {
        self.nodes[self.resolve_node_index(NodeRef.Label(label))]
    }

    /// Returns the total mass of all elements in the model.
    pub fn mass(self) -> float {
        var total = 0.0
        for el in self.elements {
            let n1 = self.nodes[self.resolve_node_index(el.node1)]
            let n2 = self.nodes[self.resolve_node_index(el.node2)]
            let L0 = hypot(n2.x - n1.x, n2.y - n1.y)
            total = total + el.properties.mass(L0)
        }
        total
    }
}
