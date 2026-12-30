// Geometrically nonlinear 2D finite-element Newton-Raphson solver.
//
// Solves the mixed equilibrium / constitutive / compatibility system in state vector
// `p = [x_f, epsilon_f, sigma_p, sigma_f]` over incremental load steps `mu in (0, 1]`.

use std.ad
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
        SolverOptions {}
    }
}

/// Compiled numerical representation of a nonlinear FEM `Model`.
pub struct Solver {
    pub nnodes: int
    pub ndof: int
    pub ne: int
    pub node_labels: Vec<Option<str>, ?>
    pub node_ids: Vec<Option<int>, ?>
    pub element_behaviors: Vec<ElementBehavior, ?>
    pub x0: Vec<float, ?>
    pub forces: Vec<float, ?>
    pub fidx: Vec<int, ?>
    pub nf: int
    pub edofs: Vec<Vec<int, ?>, ?>
    pub enodes1: Vec<int, ?>
    pub enodes2: Vec<int, ?>
    pub e_epsilon_start: Vec<int, ?>
    pub e_epsilon_len: Vec<int, ?>
    pub L0: Vec<float, ?>
    pub beta0: Vec<float, ?>
    pub n_epsilon: int
    pub epidx: Vec<int, ?>
    pub efidx: Vec<int, ?>
    pub nep: int
    pub nef: int
    pub Sff: Mat<float, ?, ?>
}

impl Solver {
    /// Converts an object-oriented `Model` (expanding `nbeams` subdivisions) into the
    /// numerical arrays and stiffness matrices used by the Newton-Raphson solver.
    pub fn new(model: Model) -> Self {
        print('Model.new()')
        assert !model.elements.is_empty(), "Model must contain at least one element."

        var new_nodes: Vec<Node, ?> = []
        var node_labels: Vec<Option<str>, ?> = []
        var node_ids: Vec<Option<int>, ?> = []
        var model_node_to_solver_node: Vec<Option<int>, ?> = [for _ in 0..model.nodes.len() { None }]
        var element_behaviors: Vec<ElementBehavior, ?> = []
        var enodes1: Vec<int, ?> = []
        var enodes2: Vec<int, ?> = []

        // Single pass: expand `nbeams` subdivisions in exact model traversal order
        for el in model.elements {
            let m1 = model.resolve_node_index(el.node1)
            let m2 = model.resolve_node_index(el.node2)
            let node1 = model.nodes[m1]
            let node2 = model.nodes[m2]

            let n1_idx = match model_node_to_solver_node[m1] {
                Some(idx) => idx
                None => {
                    let idx = new_nodes.len()
                    model_node_to_solver_node[m1] = Some(idx)
                    new_nodes.push(copy(node1))
                    node_labels.push(node1.label)
                    node_ids.push(Some(m1))
                    idx
                }
            }
            var last_idx = n1_idx

            for k in 1..el.nbeams {
                let frac = k / el.nbeams
                let mid_idx = new_nodes.len()
                new_nodes.push(Node {
                        x: node1.x + (node2.x - node1.x) * frac,
                        y: node1.y + (node2.y - node1.y) * frac,
                })
                node_labels.push(None)
                node_ids.push(None)

                enodes1.push(last_idx)
                enodes2.push(mid_idx)
                element_behaviors.push(el.properties)
                last_idx = mid_idx
            }

            let n2_idx = match model_node_to_solver_node[m2] {
                Some(idx) => idx
                None => {
                    let idx = new_nodes.len()
                    model_node_to_solver_node[m2] = Some(idx)
                    new_nodes.push(copy(node2))
                    node_labels.push(node2.label)
                    node_ids.push(Some(m2))
                    idx
                }
            }
            enodes1.push(last_idx)
            enodes2.push(n2_idx)
            element_behaviors.push(el.properties)
        }

        // Transform nodes into DOF vectors
        let nnodes = new_nodes.len()
        let ndof = nnodes * 3
        let ne = element_behaviors.len()
        var x0 = zeros(ndof)
        var forces = zeros(ndof)
        var fixed = [for _ in 0..ndof { false }]

        for (i, nd) in enumerate(new_nodes) {
            let base = 3 * i
            x0[base..(base + 2)] = [nd.x, nd.y]
            forces[base..(base + 3)] = [nd.fx, nd.fy, nd.moment]
            fixed[base..(base + 3)] = [nd.fix_x, nd.fix_y, nd.fix_rot]
        }

        let fidx = [for i in 0..ndof if !fixed[i] { i }]
        let nf = fidx.len()

        // Transform elements into DOF maps, initial geometry, and elemental stiffness blocks
        var edofs: Vec<Vec<int, ?>, ?> = []
        var e_epsilon_start: Vec<int, ?> = []
        var e_epsilon_len: Vec<int, ?> = []
        var L0: Vec<float, ?> = []
        var beta0: Vec<float, ?> = []
        var Se_list: Vec<Mat<float, ?, ?>, ?> = []
        var free_strains: Vec<bool, ?> = []

        var n_epsilon = 0
        for (i, el_behavior) in enumerate(element_behaviors) {
            let n1idx = enodes1[i]
            let n2idx = enodes2[i]
            let n1 = new_nodes[n1idx]
            let n2 = new_nodes[n2idx]

            edofs.push([
                    3 * n1idx, 3 * n1idx + 1, 3 * n1idx + 2,
                    3 * n2idx, 3 * n2idx + 1, 3 * n2idx + 2,
            ])
            let dx0 = n2.x - n1.x
            let dy0 = n2.y - n1.y
            let len0 = hypot(dx0, dy0)
            L0.push(len0)
            beta0.push(atan2(dy0, dx0))

            let elem_free = el_behavior.free_generalized_strains()
            e_epsilon_start.push(n_epsilon)
            e_epsilon_len.push(elem_free.len())
            n_epsilon += elem_free.len()
            free_strains.extend(elem_free)

            Se_list.push(el_behavior.stiffness_matrix(len0))
        }

        let S = block_diag(Se_list)
        let epidx = [for i in 0..n_epsilon if !free_strains[i] { i }]
        let efidx = [for i in 0..n_epsilon if free_strains[i] { i }]
        let nep = epidx.len()
        let nef = efidx.len()
        let Sff = S[efidx, efidx]

        Solver {
            nnodes: nnodes,
            ndof: ndof,
            ne: ne,
            node_labels: node_labels,
            node_ids: node_ids,
            element_behaviors: element_behaviors,
            x0: x0,
            forces: forces,
            fidx: fidx,
            nf: nf,
            edofs: edofs,
            enodes1: enodes1,
            enodes2: enodes2,
            e_epsilon_start: e_epsilon_start,
            e_epsilon_len: e_epsilon_len,
            L0: L0,
            beta0: beta0,
            n_epsilon: n_epsilon,
            epidx: epidx,
            efidx: efidx,
            nep: nep,
            nef: nef,
            Sff: Sff,
        }
    }

    /// Returns the unloaded initial state vector `p = [x_f, epsilon_f, sigma_p, sigma_f]`.
    pub fn initial_p(self) -> Vec<float, ?> {
        concat([self.x0[self.fidx], zeros(2 * self.nef + self.nep)])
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
        sigma[self.epidx] = sigma_p
        sigma[self.efidx] = sigma_f
        sigma
    }

    fn get_full_x(self, x_f: Vec<float, ?>) -> Vec<float, ?> {
        var x = copy(self.x0)
        x[self.fidx] = x_f
        x
    }

    fn assemble_step_output(
        self,
        p: Vec<float, ?>,
        iterations: int,
        J: Mat<float, ?, ?> = zeros(0, 0),
    ) -> StepOutput {
        let (x_f, epsilon_f, sigma_p, sigma_f) = self.unpack_p(p)
        let sigma = self.get_full_sigma(sigma_p, sigma_f)
        var epsilon = zeros(self.n_epsilon)
        epsilon[self.efidx] = epsilon_f
        let x = self.get_full_x(x_f)

        let element_outputs = [for i in 0..self.ne {
                let s0 = self.e_epsilon_start[i]
                let s1 = s0 + self.e_epsilon_len[i]
                let n1idx = self.enodes1[i]
                let n2idx = self.enodes2[i]
                ElementOutput {
                    node1: n1idx,
                    node2: n2idx,
                    dx: x[3 * n2idx] - x[3 * n1idx],
                    dy: x[3 * n2idx + 1] - x[3 * n1idx + 1],
                    phi_p: x[3 * n1idx + 2],
                    phi_q: x[3 * n2idx + 2],
                    L0: self.L0[i],
                    beta0: self.beta0[i],
                    epsilon: epsilon[s0..s1],
                    sigma: sigma[s0..s1],
                    section: self.element_behaviors[i].section(),
                }
        }]

        let node_outputs = [for i in 0..self.nnodes {
                NodeOutput {
                    x: x[3 * i],
                    y: x[3 * i + 1],
                    rotation: x[3 * i + 2],
                    label: self.node_labels[i],
                    node_id: self.node_ids[i],
                }
        }]

        StepOutput {
            nodes: node_outputs,
            elements: element_outputs,
            iterations: iterations,
            p: p,
            J: J,
        }
    }

    /// Evaluates the exact first-order implicit linearization around an already-solved
    /// equilibrium state `(p_star, J_star)` at load factor `mu` (zero Newton iterations).
    pub fn linearize_at(
        self,
        p_star: Vec<float, ?>,
        J_star: Mat<float, ?, ?>,
        mu: float = 1.0,
    ) -> StepOutput {
        let r_sens = self.compute_residual_vector(p_star, mu)
        let p_lin = p_star + J_star \ (-r_sens)
        self.assemble_step_output(p_lin, 0, J_star)
    }

    /// Runs incremental load stepping from `mu = 0` to `mu = 1` and returns every step output.
    pub fn solve(self, options: SolverOptions = SolverOptions.default()) -> SolverOutput {
        assert options.load_steps >= 1, "load_steps must be at least 1."
        var p = self.initial_p()
        var step_outputs: Vec<StepOutput, ?> = [self.assemble_step_output(p, 0)]

        for step in 1..=options.load_steps {
            print('Step: ', step)
            let mu = step / options.load_steps
            let (p_next, its, J_star) = self.solve_step(p, mu, options)
            p = copy(p_next)
            step_outputs.push(self.assemble_step_output(p, its, J_star))
            if !options.silent {
                print("Finished step ${step}")
            }
        }
        SolverOutput { steps: step_outputs }
    }

    fn solve_step(
        self,
        p_init: Vec<float, ?>,
        mu: float,
        options: SolverOptions,
    ) -> (Vec<float, ?>, int, Mat<float, ?, ?>) {
        // Run Newton-Raphson in detached primal mode (zero AD overhead during iterations),
        // then attach the exact implicit analytical tangent:
        //   dp*/dtheta = -J(p*, theta)^(-1) * (dr/dtheta)(p*, theta)
        let (p_star, its, J_star) = ad.stop_grad(self).solve_step_primal(
            ad.stop_grad(p_init),
            ad.stop_grad(mu),
            options,
        )
        let r_sens = self.compute_residual_vector(p_star, mu)
        (p_star + J_star \ (-r_sens), its, J_star)
    }

    fn solve_step_primal(
        self,
        p_init: Vec<float, ?>,
        mu: float,
        options: SolverOptions,
    ) -> (Vec<float, ?>, int, Mat<float, ?, ?>) {
        var p = copy(p_init)
        for it in 1..=options.max_iterations {
            let (r, J) = self.compute_residuals(p, mu)
            if norm(r) < options.tolerance {
                return (p, it, J)
            }
            p += J \ (-r)
        }
        panic("Max iterations exceeded in Newton loop")
    }

    /// Computes only the residual vector `r(p, mu)` (used for implicit sensitivity).
    fn compute_residual_vector(
        self,
        p: Vec<float, ?>,
        mu: float,
    ) -> Vec<float, ?> {
        let (x_f, epsilon_f, sigma_p, sigma_f) = self.unpack_p(p)
        let sigma = self.get_full_sigma(sigma_p, sigma_f)
        let x = self.get_full_x(x_f)

        let (D, Dx) = self.assemble_D_matrices(x)
        let Dxf = Dx[.., self.fidx]
        let ff = mu * self.forces[self.fidx]

        concat([
                Dxf.T * sigma - ff,
                self.Sff * epsilon_f - sigma_f,
                D[self.epidx],
                D[self.efidx] - epsilon_f,
        ])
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
        let Dxf = Dx[.., self.fidx]
        let Dxf_f = Dxf[self.efidx, ..]
        let Dxf_p = Dxf[self.epidx, ..]
        let ff = mu * self.forces[self.fidx]

        let KG = self.assemble_geometric_stiffness_matrix(x, sigma)
        let KGff = KG[self.fidx, self.fidx]

        // Equilibrium, free-strain constitutive law, and prescribed/free compatibility
        let r = concat([
                Dxf.T * sigma - ff,
                self.Sff * epsilon_f - sigma_f,
                D[self.epidx],
                D[self.efidx] - epsilon_f,
        ])

        let nf = self.nf
        let nef = self.nef
        let nep = self.nep
        let n_total = nf + 2 * nef + nep
        let epsilon_start = nf
        let sigma_p_start = epsilon_start + nef
        let sigma_f_start = sigma_p_start + nep
        let prescribed_start = nf + nef
        let free_start = prescribed_start + nep

        var J = zeros(n_total, n_total)
        J[0..nf, 0..nf] = KGff
        J[0..nf, sigma_p_start..sigma_f_start] = Dxf_p.T
        J[0..nf, sigma_f_start..] = Dxf_f.T
        J[nf..(nf + nef), epsilon_start..sigma_p_start] = self.Sff
        J[nf..(nf + nef), sigma_f_start..] = -eye(nef)
        J[prescribed_start..free_start, 0..nf] = Dxf_p
        J[free_start.., 0..nf] = Dxf_f
        J[free_start.., epsilon_start..sigma_p_start] = -eye(nef)

        (r, J)
    }

    /// Assembles the global geometric stiffness matrix `KG(x, sigma)`.
    pub fn assemble_geometric_stiffness_matrix(
        self,
        x: Vec<float, ?>,
        sigma: Vec<float, ?>,
    ) -> Mat<float, ?, ?> {
        var KG = zeros(self.ndof, self.ndof)
        for (e, dofs) in enumerate(self.edofs) {
            let hessians = self.assemble_element_hessian_matrices(e, x)
            let s0 = self.e_epsilon_start[e]
            let s1 = s0 + self.e_epsilon_len[e]
            var local_KG: Mat<float, ?, ?> = zeros(6, 6)
            for (sa, Ha) in zip(sigma[s0..s1], hessians) {
                local_KG += sa * Ha
            }
            KG[dofs, dofs] += local_KG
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
            dx, dy, phi_p, phi_q, self.L0[e], self.beta0[e],
        )
    }

    /// Assembles the global generalized strain vector `D` and strain Jacobian `Dx`.
    pub fn assemble_D_matrices(
        self,
        x: Vec<float, ?>,
    ) -> (Vec<float, ?>, Mat<float, ?, ?>) {
        var D = zeros(self.n_epsilon)
        var Dx = zeros(self.n_epsilon, self.ndof)
        for (e, dofs) in enumerate(self.edofs) {
            let dx = x[dofs[3]] - x[dofs[0]]
            let dy = x[dofs[4]] - x[dofs[1]]
            let phi_p = x[dofs[2]]
            let phi_q = x[dofs[5]]
            let (De, De_x) = self.element_behaviors[e].element_D_matrices(
                dx, dy, phi_p, phi_q, self.L0[e], self.beta0[e],
            )
            let s0 = self.e_epsilon_start[e]
            let s1 = s0 + self.e_epsilon_len[e]
            D[s0..s1] = De
            Dx[s0..s1, dofs] = De_x
        }
        (D, Dx)
    }
}
