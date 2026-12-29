// Geometrically nonlinear 2D finite-element Newton-Raphson solver.
//
// Solves the mixed equilibrium / constitutive / compatibility system in state vector
// `p = [x_f, epsilon_f, sigma_p, sigma_f]` over incremental load steps `mu in (0, 1]`.

use elements.util
use elements.elements.{ElementBehavior}
use model.{Model, Node}
use output.{SolverOutput, StepOutput, NodeOutput, ElementOutput}

/// Configuration parameters for incremental Newton-Raphson load stepping.
pub struct SolverOptions {
    pub max_iterations: int = 10
    pub tolerance: float = 5.0e-7
    pub load_steps: int = 10
    pub silent: bool = false
}

impl SolverOptions {
    pub fn default() -> Self {
        SolverOptions {
            max_iterations: 10,
            tolerance: 5.0e-7,
            load_steps: 10,
            silent: false,
        }
    }
}

/// Compiled numerical representation of a nonlinear FEM `Model`.
pub struct Solver {
    pub nnodes: int
    pub ndof: int
    pub ne: int
    pub node_labels: Vec<str, ?>
    pub node_ids: Vec<int, ?>
    pub model_node_to_solver_node: Vec<int, ?>
    pub element_behaviors: Vec<ElementBehavior, ?>
    pub x0: Vec<float, ?>
    pub forces: Vec<float, ?>
    pub pidx: Vec<int, ?>
    pub fidx: Vec<int, ?>
    pub nf: int
    pub edofs: Vec<Vec<int, ?>, ?>
    pub enodes1: Vec<int, ?>
    pub enodes2: Vec<int, ?>
    pub e_epsilon_start: Vec<int, ?>
    pub e_epsilon_len: Vec<int, ?>
    pub L0: Vec<float, ?>
    pub beta0: Vec<float, ?>
    pub S: Mat<float, ?, ?>
    pub n_epsilon: int
    pub n_epsilon_p: int
    pub n_epsilon_f: int
    pub epidx: Vec<int, ?>
    pub efidx: Vec<int, ?>
    pub nep: int
    pub nef: int
    pub Sff: Mat<float, ?, ?>
    pub Sfp: Mat<float, ?, ?>
}

impl Solver {
    /// Converts an object-oriented `Model` (expanding `nbeams` subdivisions) into the
    /// numerical arrays and stiffness matrices used by the Newton-Raphson solver.
    pub fn new(model: Model) -> Self {
        let n_model_nodes = model.nodes.len()
        let n_model_elems = model.elements.len()
        assert n_model_elems > 0, "Model must contain at least one element."

        // Pass 1: count solver nodes and subdivided elements
        var seen = [for _ in 0..n_model_nodes { false }]
        var nnodes = 0
        var ne = 0
        for e in 0..n_model_elems {
            let el = model.elements[e]
            let m1 = model.resolve_node_index(el.node1_idx, el.node1_label)
            let m2 = model.resolve_node_index(el.node2_idx, el.node2_label)
            if !seen[m1] {
                seen[m1] = true
                nnodes += 1
            }
            nnodes += el.nbeams - 1
            if !seen[m2] {
                seen[m2] = true
                nnodes += 1
            }
            ne += el.nbeams
        }

        // Pass 2: build subdivided node and element arrays in exact model traversal order
        let dummy_node = Node { x: 0.0, y: 0.0 }
        var new_nodes = [for _ in 0..nnodes { dummy_node }]
        var node_labels = [for _ in 0..nnodes { "" }]
        var node_ids = [for _ in 0..nnodes { -1 }]
        var model_node_to_solver_node = [for _ in 0..n_model_nodes { -1 }]

        let dummy_behavior = ElementBehavior.RigidTruss
        var element_behaviors = [for _ in 0..ne { dummy_behavior }]
        var enodes1 = [for _ in 0..ne { 0 }]
        var enodes2 = [for _ in 0..ne { 0 }]

        var n_cursor = 0
        var e_cursor = 0
        for e in 0..n_model_elems {
            let el = model.elements[e]
            let el_behavior = el.properties
            let m1 = model.resolve_node_index(el.node1_idx, el.node1_label)
            let m2 = model.resolve_node_index(el.node2_idx, el.node2_label)
            let node1 = model.nodes[m1]
            let node2 = model.nodes[m2]

            if model_node_to_solver_node[m1] < 0 {
                model_node_to_solver_node[m1] = n_cursor
                new_nodes[n_cursor] = copy(node1)
                node_labels[n_cursor] = node1.label
                node_ids[n_cursor] = m1
                n_cursor += 1
            }
            var last_idx = model_node_to_solver_node[m1]

            for k in 0..(el.nbeams - 1) {
                let frac = ((k + 1) as float) / (el.nbeams as float)
                let mid = Node {
                    x: node1.x + (node2.x - node1.x) * frac,
                    y: node1.y + (node2.y - node1.y) * frac,
                }
                let mid_idx = n_cursor
                new_nodes[mid_idx] = copy(mid)
                node_labels[mid_idx] = ""
                node_ids[mid_idx] = -1
                n_cursor += 1

                enodes1[e_cursor] = last_idx
                enodes2[e_cursor] = mid_idx
                element_behaviors[e_cursor] = el_behavior
                e_cursor += 1
                last_idx = mid_idx
            }

            if model_node_to_solver_node[m2] < 0 {
                model_node_to_solver_node[m2] = n_cursor
                new_nodes[n_cursor] = copy(node2)
                node_labels[n_cursor] = node2.label
                node_ids[n_cursor] = m2
                n_cursor += 1
            }
            let n2_idx = model_node_to_solver_node[m2]
            enodes1[e_cursor] = last_idx
            enodes2[e_cursor] = n2_idx
            element_behaviors[e_cursor] = el_behavior
            e_cursor += 1
        }

        // Transform nodes into DOF vectors
        let ndof = nnodes * 3
        var x0 = zeros(ndof)
        var forces = zeros(ndof)
        var fixed = [for _ in 0..ndof { false }]

        for i in 0..nnodes {
            let nd = new_nodes[i]
            x0[3 * i] = nd.x
            x0[3 * i + 1] = nd.y
            forces[3 * i] = nd.fx
            forces[3 * i + 1] = nd.fy
            forces[3 * i + 2] = nd.moment
            fixed[3 * i] = nd.fix_x
            fixed[3 * i + 1] = nd.fix_y
            fixed[3 * i + 2] = nd.fix_rot
        }

        let pidx = [for i in 0..ndof if fixed[i] == true { i }]
        let fidx = [for i in 0..ndof if fixed[i] == false { i }]
        let nf = fidx.len()

        // Transform elements into DOF maps, initial geometry, and elemental stiffness blocks
        var edofs = [for _ in 0..ne { [0, 0, 0, 0, 0, 0] }]
        var e_epsilon_start = [for _ in 0..ne { 0 }]
        var e_epsilon_len = [for _ in 0..ne { 0 }]
        var L0 = zeros(ne)
        var beta0 = zeros(ne)
        let dummy_mat: Mat<float, ?, ?> = zeros(1, 1)
        var Se_list: Vec<Mat<float, ?, ?>, ?> = [for _ in 0..ne { dummy_mat }]

        var n_epsilon = 0
        for i in 0..ne {
            let el_behavior = element_behaviors[i]
            let n1idx = enodes1[i]
            let n2idx = enodes2[i]
            let n1 = new_nodes[n1idx]
            let n2 = new_nodes[n2idx]

            edofs[i] = [
                3 * n1idx,
                3 * n1idx + 1,
                3 * n1idx + 2,
                3 * n2idx,
                3 * n2idx + 1,
                3 * n2idx + 2,
            ]
            let dx0 = n2.x - n1.x
            let dy0 = n2.y - n1.y
            let len0 = util.hypot(dx0, dy0)
            L0[i] = len0
            beta0[i] = util.atan2(dy0, dx0)

            let elem_free = el_behavior.free_generalized_strains()
            let n_eps_e = elem_free.len()
            e_epsilon_start[i] = n_epsilon
            e_epsilon_len[i] = n_eps_e
            n_epsilon += n_eps_e

            Se_list[i] = el_behavior.stiffness_matrix(len0)
        }

        var free_strains = [for _ in 0..n_epsilon { false }]
        for i in 0..ne {
            let elem_free = element_behaviors[i].free_generalized_strains()
            let start = e_epsilon_start[i]
            for j in 0..elem_free.len() {
                free_strains[start + j] = elem_free[j]
            }
        }

        let S = util.block_diag(Se_list)
        let epidx = [for i in 0..n_epsilon if free_strains[i] == false { i }]
        let efidx = [for i in 0..n_epsilon if free_strains[i] == true { i }]
        let nep = epidx.len()
        let nef = efidx.len()
        let Sff = util.submat(S, efidx, efidx)
        let Sfp = util.submat(S, efidx, epidx)

        Solver {
            nnodes: nnodes,
            ndof: ndof,
            ne: ne,
            node_labels: node_labels,
            node_ids: node_ids,
            model_node_to_solver_node: model_node_to_solver_node,
            element_behaviors: element_behaviors,
            x0: x0,
            forces: forces,
            pidx: pidx,
            fidx: fidx,
            nf: nf,
            edofs: edofs,
            enodes1: enodes1,
            enodes2: enodes2,
            e_epsilon_start: e_epsilon_start,
            e_epsilon_len: e_epsilon_len,
            L0: L0,
            beta0: beta0,
            S: S,
            n_epsilon: n_epsilon,
            n_epsilon_p: nep,
            n_epsilon_f: nef,
            epidx: epidx,
            efidx: efidx,
            nep: nep,
            nef: nef,
            Sff: Sff,
            Sfp: Sfp,
        }
    }

    /// Returns the unloaded initial state vector `p = [x_f, epsilon_f, sigma_p, sigma_f]`.
    pub fn initial_p(self) -> Vec<float, ?> {
        let total = self.nf + 2 * self.nef + self.nep
        var p = zeros(total)
        for i in 0..self.nf {
            p[i] = self.x0[self.fidx[i]]
        }
        p
    }

    /// Decomposes `p = [x_f, epsilon_f, sigma_p, sigma_f]`.
    pub fn unpack_p(
        self,
        p: Vec<float, ?>,
    ) -> (Vec<float, ?>, Vec<float, ?>, Vec<float, ?>, Vec<float, ?>) {
        let x_end = self.nf
        let eps_end = x_end + self.nef
        let sp_end = eps_end + self.nep
        (p[0..x_end], p[x_end..eps_end], p[eps_end..sp_end], p[sp_end..])
    }

    fn get_full_sigma(self, sigma_p: Vec<float, ?>, sigma_f: Vec<float, ?>) -> Vec<float, ?> {
        var sigma = zeros(self.n_epsilon)
        for i in 0..self.nep {
            sigma[self.epidx[i]] = sigma_p[i]
        }
        for i in 0..self.nef {
            sigma[self.efidx[i]] = sigma_f[i]
        }
        sigma
    }

    fn get_full_x(self, x_f: Vec<float, ?>) -> Vec<float, ?> {
        var x = copy(self.x0)
        for i in 0..self.nf {
            x[self.fidx[i]] = x_f[i]
        }
        x
    }

    fn assemble_step_output(
        self,
        p: Vec<float, ?>,
        has_jacobian: bool,
        J: Mat<float, ?, ?>,
        iterations: int,
    ) -> StepOutput {
        let (x_f, epsilon_f, sigma_p, sigma_f) = self.unpack_p(p)
        let sigma = self.get_full_sigma(sigma_p, sigma_f)
        var epsilon = zeros(self.n_epsilon)
        for i in 0..self.nef {
            epsilon[self.efidx[i]] = epsilon_f[i]
        }

        let x = self.get_full_x(x_f)

        let dummy_el = ElementOutput {
            node1: 0,
            node2: 0,
            dx: 0.0,
            dy: 0.0,
            phi_p: 0.0,
            phi_q: 0.0,
            L0: 0.0,
            beta0: 0.0,
            epsilon: zeros(0),
            sigma: zeros(0),
        }
        var element_outputs = [for _ in 0..self.ne { dummy_el }]
        for i in 0..self.ne {
            let beh = self.element_behaviors[i]
            let s0 = self.e_epsilon_start[i]
            let slen = self.e_epsilon_len[i]
            let epsilon_e = epsilon[s0..(s0 + slen)]
            let sigma_e = sigma[s0..(s0 + slen)]
            let n1idx = self.enodes1[i]
            let n2idx = self.enodes2[i]
            let dx = x[3 * n2idx] - x[3 * n1idx]
            let dy = x[3 * n2idx + 1] - x[3 * n1idx + 1]
            element_outputs[i] = ElementOutput {
                node1: n1idx,
                node2: n2idx,
                dx: dx,
                dy: dy,
                phi_p: x[3 * n1idx + 2],
                phi_q: x[3 * n2idx + 2],
                L0: self.L0[i],
                beta0: self.beta0[i],
                epsilon: epsilon_e,
                sigma: sigma_e,
                section: beh.section(),
            }
        }

        let dummy_nd = NodeOutput {
            x: 0.0,
            y: 0.0,
            rotation: 0.0,
            label: "",
            node_id: -1,
        }
        var node_outputs = [for _ in 0..self.nnodes { dummy_nd }]
        for i in 0..self.nnodes {
            node_outputs[i] = NodeOutput {
                x: x[3 * i],
                y: x[3 * i + 1],
                rotation: x[3 * i + 2],
                label: self.node_labels[i],
                node_id: self.node_ids[i],
            }
        }

        StepOutput {
            nodes: node_outputs,
            elements: element_outputs,
            has_jacobian: has_jacobian,
            jacobian: J,
            iterations: iterations,
        }
    }

    /// Runs incremental load stepping from `mu = 0` to `mu = 1` and returns every step output.
    pub fn solve(self, options: SolverOptions = SolverOptions.default()) -> SolverOutput {
        assert options.load_steps >= 1, "load_steps must be at least 1."
        var p = self.initial_p()
        let step0 = self.assemble_step_output(p, false, zeros(0, 0), 0)

        var step_outputs = [for _ in 0..(options.load_steps + 1) { step0 }]
        for i in 0..options.load_steps {
            let mu = ((i + 1) as float) / (options.load_steps as float)
            let (p_next, J, its) = self.solve_step(p, mu, options)
            p = copy(p_next)
            step_outputs[i + 1] = self.assemble_step_output(p, true, J, its)
            if !options.silent {
                print("Finished step ${i + 1}")
            }
        }
        SolverOutput { steps: step_outputs }
    }

    fn solve_step(
        self,
        p_init: Vec<float, ?>,
        mu: float,
        options: SolverOptions,
    ) -> (Vec<float, ?>, Mat<float, ?, ?>, int) {
        var p = copy(p_init)
        for it in 1..=options.max_iterations {
            let (r, J) = self.compute_residuals(p, mu)
            let res_norm = norm(r)
            if res_norm < options.tolerance {
                return (p, J, it)
            }
            let dp = J \ (-r)
            p += dp
        }
        assert false, "Max iterations exceeded in Newton loop"
        (p, zeros(0, 0), options.max_iterations)
    }

    /// Computes residual vector `r` and exact analytical tangent Jacobian `J`
    /// at state `p` and load factor `mu`.
    pub fn compute_residuals(
        self,
        p: Vec<float, ?>,
        mu: float,
    ) -> (Vec<float, ?>, Mat<float, ?, ?>) {
        let (x_f, epsilon_f, sigma_p, sigma_f) = self.unpack_p(p)
        let sigma = self.get_full_sigma(sigma_p, sigma_f)
        let x = self.get_full_x(x_f)

        let (D, Dx) = self.assemble_D_matrices(x)
        let Dxf = util.submat_cols(Dx, self.fidx)
        let Dxf_f = util.submat_rows(Dxf, self.efidx)
        let Dxf_p = util.submat_rows(Dxf, self.epidx)
        let ff = mu * util.subvec(self.forces, self.fidx)

        let KG = self.assemble_geometric_stiffness_matrix(x, sigma)
        let KGff = util.submat(KG, self.fidx, self.fidx)

        let nf = self.nf
        let nef = self.nef
        let nep = self.nep
        let n_total = nf + 2 * nef + nep

        // Residual blocks:
        //   [0 .. nf)                      : Dxf^T * sigma - ff        (equilibrium)
        //   [nf .. nf+nef)                 : Sff * epsilon_f - sigma_f (constitutive)
        //   [nf+nef .. nf+nef+nep)         : D[epidx]                  (prescribed compatibility)
        //   [nf+nef+nep .. nf+2*nef+nep)   : D[efidx] - epsilon_f      (free compatibility)
        var r = zeros(n_total)
        let eq_res = Dxf.T * sigma - ff
        for i in 0..nf {
            r[i] = eq_res[i]
        }
        if nef > 0 {
            let const_res = self.Sff * epsilon_f - sigma_f
            for i in 0..nef {
                r[nf + i] = const_res[i]
            }
        }
        let prescribed_start = nf + nef
        for i in 0..nep {
            r[prescribed_start + i] = D[self.epidx[i]]
        }
        let free_start = prescribed_start + nep
        for i in 0..nef {
            r[free_start + i] = D[self.efidx[i]] - epsilon_f[i]
        }

        // Exact tangent Jacobian J
        let epsilon_start = nf
        let sigma_p_start = epsilon_start + nef
        let sigma_f_start = sigma_p_start + nep

        var J = zeros(n_total, n_total)
        for i in 0..nf {
            for j in 0..nf {
                J[i, j] = KGff[i, j]
            }
            for j in 0..nep {
                J[i, sigma_p_start + j] = Dxf_p[j, i]
            }
            for j in 0..nef {
                J[i, sigma_f_start + j] = Dxf_f[j, i]
            }
        }
        for i in 0..nef {
            for j in 0..nef {
                J[nf + i, epsilon_start + j] = self.Sff[i, j]
            }
            J[nf + i, sigma_f_start + i] = -1.0
        }
        for i in 0..nep {
            for j in 0..nf {
                J[prescribed_start + i, j] = Dxf_p[i, j]
            }
        }
        for i in 0..nef {
            for j in 0..nf {
                J[free_start + i, j] = Dxf_f[i, j]
            }
            J[free_start + i, epsilon_start + i] = -1.0
        }

        (r, J)
    }

    /// Assembles the global geometric stiffness matrix `KG(x, sigma)`.
    pub fn assemble_geometric_stiffness_matrix(
        self,
        x: Vec<float, ?>,
        sigma: Vec<float, ?>,
    ) -> Mat<float, ?, ?> {
        var KG = zeros(self.ndof, self.ndof)
        for e in 0..self.ne {
            let dofs = self.edofs[e]
            let hessians = self.assemble_element_hessian_matrices(e, x)
            let s0 = self.e_epsilon_start[e]
            let slen = self.e_epsilon_len[e]
            for a in 0..slen {
                let sa = sigma[s0 + a]
                let Ha = hessians[a]
                for i in 0..6 {
                    let gi = dofs[i]
                    for j in 0..6 {
                        KG[gi, dofs[j]] += sa * Ha[i, j]
                    }
                }
            }
        }
        KG
    }

    /// Evaluates the elemental 6x6 strain Hessians for element `e` at configuration `x`.
    pub fn assemble_element_hessian_matrices(
        self,
        e: int,
        x: Vec<float, ?>,
    ) -> Vec<Mat<float, ?, ?>, ?> {
        let dofs = self.edofs[e]
        let dx = x[dofs[3]] - x[dofs[0]]
        let dy = x[dofs[4]] - x[dofs[1]]
        let phi_p = x[dofs[2]]
        let phi_q = x[dofs[5]]
        self.element_behaviors[e].element_hessian_matrices(
            dx,
            dy,
            phi_p,
            phi_q,
            self.L0[e],
            self.beta0[e],
        )
    }

    /// Assembles the global generalized strain vector `D` and strain Jacobian `Dx`.
    pub fn assemble_D_matrices(
        self,
        x: Vec<float, ?>,
    ) -> (Vec<float, ?>, Mat<float, ?, ?>) {
        var D = zeros(self.n_epsilon)
        var Dx = zeros(self.n_epsilon, self.ndof)
        for e in 0..self.ne {
            let dofs = self.edofs[e]
            let dx = x[dofs[3]] - x[dofs[0]]
            let dy = x[dofs[4]] - x[dofs[1]]
            let phi_p = x[dofs[2]]
            let phi_q = x[dofs[5]]
            let (De, De_x) = self.element_behaviors[e].element_D_matrices(
                dx,
                dy,
                phi_p,
                phi_q,
                self.L0[e],
                self.beta0[e],
            )
            let s0 = self.e_epsilon_start[e]
            let slen = self.e_epsilon_len[e]
            for a in 0..slen {
                D[s0 + a] = De[a]
                for j in 0..6 {
                    Dx[s0 + a, dofs[j]] = De_x[a, j]
                }
            }
        }
        (D, Dx)
    }
}
