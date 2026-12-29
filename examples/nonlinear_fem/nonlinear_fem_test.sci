// Comprehensive unit and integration tests for the SciScript nonlinear FEM solver.
//
// Run with:
//   sciscript test examples/nonlinear_fem/nonlinear_fem_test.sci

use elements.util
use elements.beam_elements
use elements.truss_elements
use elements.elements.{ElementBehavior}
use model.{Model, Node, Element}
use solver.{Solver, SolverOptions}

fn assert_close(actual: float, expected: float, tol: float, msg: str) {
    let err = abs(actual - expected)
    assert err <= tol, msg
}

fn assert_rel_close(actual: float, expected: float, rtol: float, atol: float, msg: str) {
    let err = abs(actual - expected)
    let bound = atol + rtol * abs(expected)
    assert err <= bound, msg
}

@test
fn test_util_math_helpers() {
    assert_close(util.hypot(3.0, 4.0), 5.0, 1e-12, "hypot(3,4)")
    assert_close(util.hypot(0.0, 0.0), 0.0, 1e-12, "hypot(0,0)")

    assert_close(util.atan2(0.0, 1.0), 0.0, 1e-12, "atan2(+x)")
    assert_close(util.atan2(1.0, 0.0), 0.5 * PI, 1e-12, "atan2(+y)")
    assert_close(util.atan2(-1.0, 0.0), -0.5 * PI, 1e-12, "atan2(-y)")
    assert_close(util.atan2(1.0, -1.0), 0.75 * PI, 1e-12, "atan2(Q2)")
    assert_close(util.atan2(-1.0, -1.0), -0.75 * PI, 1e-12, "atan2(Q3)")

    assert_close(util.wrap_angle(3.0 * PI / 2.0), -0.5 * PI, 1e-12, "wrap_angle > pi")
    assert_close(util.wrap_angle(-3.0 * PI / 2.0), 0.5 * PI, 1e-12, "wrap_angle < -pi")

    assert_close(util.cbrt(27.0), 3.0, 1e-12, "cbrt(27)")
    assert_close(util.cbrt(-8.0), -2.0, 1e-12, "cbrt(-8)")

    // Cubic with 3 distinct real roots: (y - 1)(y + 2)(y - 3) = y^3 - 2y^2 - 5y + 6 = 0
    let r3 = util.solve_cubic_real_roots(1.0, -2.0, -5.0, 6.0)
    assert r3.len() == 3, "expected 3 real roots"
    for i in 0..3 {
        let y = r3[i]
        let poly = ((y - 2.0) * y - 5.0) * y + 6.0
        assert abs(poly) < 1e-12, "cubic root residual too large"
    }

    // Cubic with 1 real root: y^3 + y - 2 = 0 (y = 1)
    let r1 = util.solve_cubic_real_roots(1.0, 0.0, 1.0, -2.0)
    assert r1.len() == 1, "expected 1 real root"
    assert_close(r1[0], 1.0, 1e-12, "single real cubic root")

    // Quadratic degenerate case: 2y^2 - 8 = 0
    let rq = util.solve_cubic_real_roots(0.0, 2.0, 0.0, -8.0)
    assert rq.len() == 2, "expected 2 quadratic roots"
    assert_close(rq[0], -2.0, 1e-12, "quadratic root 0")
    assert_close(rq[1], 2.0, 1e-12, "quadratic root 1")

    // Block diagonal assembly
    let b1 = [1.0, 2.0; 3.0, 4.0]
    let b2 = [5.0, 6.0; 7.0, 8.0]
    let bd = util.block_diag([b1, b2])
    let (br, bc) = bd.shape()
    assert br == 4 && bc == 4, "block_diag shape"
    assert_close(bd[0, 1], 2.0, 1e-12, "bd[0,1]")
    assert_close(bd[2, 3], 6.0, 1e-12, "bd[2,3]")
    assert_close(bd[0, 3], 0.0, 1e-12, "bd off-block zero")
}

@test
fn test_truss_element_kinematics_and_derivatives() {
    let dx = 1.15
    let dy = -0.35
    let phi_p = 0.1
    let phi_q = -0.2
    let L0 = 1.1
    let beta0 = -0.25
    let h = 1e-6

    let truss = ElementBehavior.flex_truss(E: 70.0e9, A: 1.5e-4, density: 2700.0)
    let (D0, Dx) = truss.element_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    let He = truss.element_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)

    // Verify Dx against central finite differences of D wrt [x_p, y_p, phi_p, x_q, y_q, phi_q]
    let (Dp_xp, _) = truss.element_D_matrices(dx - h, dy, phi_p, phi_q, L0, beta0)
    let (Dm_xp, _) = truss.element_D_matrices(dx + h, dy, phi_p, phi_q, L0, beta0)
    assert_rel_close(Dx[0, 0], (Dp_xp[0] - Dm_xp[0]) / (2.0 * h), 1e-7, 1e-9, "truss dD/dx_p")

    let (Dp_yp, _) = truss.element_D_matrices(dx, dy - h, phi_p, phi_q, L0, beta0)
    let (Dm_yp, _) = truss.element_D_matrices(dx, dy + h, phi_p, phi_q, L0, beta0)
    assert_rel_close(Dx[0, 1], (Dp_yp[0] - Dm_yp[0]) / (2.0 * h), 1e-7, 1e-9, "truss dD/dy_p")

    // Verify Hessian against central finite differences of Dx wrt x_q and y_q
    let (_, Dxp_xq) = truss.element_D_matrices(dx + h, dy, phi_p, phi_q, L0, beta0)
    let (_, Dxm_xq) = truss.element_D_matrices(dx - h, dy, phi_p, phi_q, L0, beta0)
    let H = He[0]
    for j in 0..6 {
        let fd = (Dxp_xq[0, j] - Dxm_xq[0, j]) / (2.0 * h)
        assert_rel_close(H[3, j], fd, 1e-6, 1e-8, "truss Hessian row 3")
    }

    // Mass & derivatives
    assert_close(truss.mass(L0), 2700.0 * 1.5e-4 * L0, 1e-12, "truss mass")
    assert_close(truss.mass_derivative(L0, "A"), 2700.0 * L0, 1e-12, "truss dm/dA")
    assert_close(truss.mass_derivative(L0, "L0"), 2700.0 * 1.5e-4, 1e-12, "truss dm/dL0")

    // Stiffness & derivatives
    let S = truss.stiffness_matrix(L0)
    assert_rel_close(S[0, 0], 70.0e9 * 1.5e-4 / L0, 1e-12, 1e-9, "truss S00")
    let (has_dL0, dS_dL0) = truss.stiffness_matrix_derivative(L0, "L0")
    assert has_dL0, "truss dS/dL0 exists"
    let S_p = truss.stiffness_matrix(L0 + h)
    let S_m = truss.stiffness_matrix(L0 - h)
    assert_rel_close(dS_dL0[0, 0], (S_p[0, 0] - S_m[0, 0]) / (2.0 * h), 1e-6, 1e-6, "truss dS/dL0 FD")
}

@test
fn test_beam_element_kinematics_hessians_and_derivatives() {
    let dx = 0.24
    let dy = -0.07
    let phi_p = -0.18
    let phi_q = -0.34
    let L0 = 0.25
    let beta0 = 0.12
    let h = 1e-6

    let E = 210.0e9
    let G = 80.76923076923077e9
    let w = 0.02
    let ht = 0.01
    let beam = ElementBehavior.rect_flex_beam(E: E, G: G, width: w, height: ht, density: 7850.0)

    let (De, Dx) = beam.element_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    let He = beam.element_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    let (dD_dL0, dD_db0, dDx_dL0, dDx_db0) = beam.element_D_geometry_derivatives(dx, dy, phi_p, phi_q, L0, beta0)

    // Verify Dx against finite differences of De wrt all 6 nodal DOFs
    for dof in 0..6 {
        let ddx = if dof == 0 { -h } else if dof == 3 { h } else { 0.0 }
        let ddy = if dof == 1 { -h } else if dof == 4 { h } else { 0.0 }
        let dpp = if dof == 2 { h } else { 0.0 }
        let dpq = if dof == 5 { h } else { 0.0 }
        let (Dp, Dxp) = beam.element_D_matrices(dx + ddx, dy + ddy, phi_p + dpp, phi_q + dpq, L0, beta0)
        let (Dm, Dxm) = beam.element_D_matrices(dx - ddx, dy - ddy, phi_p - dpp, phi_q - dpq, L0, beta0)
        for a in 0..3 {
            let fd_d = (Dp[a] - Dm[a]) / (2.0 * h)
            assert_rel_close(Dx[a, dof], fd_d, 1e-6, 1e-8, "beam Dx FD mismatch")
            let Ha = He[a]
            for j in 0..6 {
                let fd_h = (Dxp[a, j] - Dxm[a, j]) / (2.0 * h)
                assert_rel_close(Ha[dof, j], fd_h, 1e-5, 1e-7, "beam Hessian FD mismatch")
            }
        }
    }

    // Verify initial-geometry derivatives wrt L0 and beta0
    let (Dp_L, Dxp_L) = beam.element_D_matrices(dx, dy, phi_p, phi_q, L0 + h, beta0)
    let (Dm_L, Dxm_L) = beam.element_D_matrices(dx, dy, phi_p, phi_q, L0 - h, beta0)
    let (Dp_b, Dxp_b) = beam.element_D_matrices(dx, dy, phi_p, phi_q, L0, beta0 + h)
    let (Dm_b, Dxm_b) = beam.element_D_matrices(dx, dy, phi_p, phi_q, L0, beta0 - h)
    for a in 0..3 {
        assert_rel_close(dD_dL0[a], (Dp_L[a] - Dm_L[a]) / (2.0 * h), 1e-6, 1e-8, "beam dD/dL0")
        assert_rel_close(dD_db0[a], (Dp_b[a] - Dm_b[a]) / (2.0 * h), 1e-6, 1e-8, "beam dD/dbeta0")
        for j in 0..6 {
            assert_rel_close(dDx_dL0[a, j], (Dxp_L[a, j] - Dxm_L[a, j]) / (2.0 * h), 1e-5, 1e-7, "beam dDx/dL0")
            assert_rel_close(dDx_db0[a, j], (Dxp_b[a, j] - Dxm_b[a, j]) / (2.0 * h), 1e-5, 1e-7, "beam dDx/dbeta0")
        }
    }

    // Verify Timoshenko stiffness derivatives wrt width, height, E, G, L0
    let (ok_w, dS_w) = beam.stiffness_matrix_derivative(L0, "width")
    let (ok_h, dS_h) = beam.stiffness_matrix_derivative(L0, "height")
    let (ok_E, dS_E) = beam.stiffness_matrix_derivative(L0, "E")
    let (ok_G, dS_G) = beam.stiffness_matrix_derivative(L0, "G")
    let (ok_L, dS_L) = beam.stiffness_matrix_derivative(L0, "L0")
    let (ok_bad, _) = beam.stiffness_matrix_derivative(L0, "density")
    assert ok_w && ok_h && ok_E && ok_G && ok_L && !ok_bad, "stiffness derivative flags"

    let dw = 1e-7
    let Sp_w = beam_elements.rect_flex_beam_stiffness_matrix(E, G, w + dw, ht, L0)
    let Sm_w = beam_elements.rect_flex_beam_stiffness_matrix(E, G, w - dw, ht, L0)
    let Sp_h = beam_elements.rect_flex_beam_stiffness_matrix(E, G, w, ht + dw, L0)
    let Sm_h = beam_elements.rect_flex_beam_stiffness_matrix(E, G, w, ht - dw, L0)
    let dE = E * 1e-6
    let Sp_E = beam_elements.rect_flex_beam_stiffness_matrix(E + dE, G, w, ht, L0)
    let Sm_E = beam_elements.rect_flex_beam_stiffness_matrix(E - dE, G, w, ht, L0)
    let dG = G * 1e-6
    let Sp_G = beam_elements.rect_flex_beam_stiffness_matrix(E, G + dG, w, ht, L0)
    let Sm_G = beam_elements.rect_flex_beam_stiffness_matrix(E, G - dG, w, ht, L0)
    let Sp_L = beam_elements.rect_flex_beam_stiffness_matrix(E, G, w, ht, L0 + h)
    let Sm_L = beam_elements.rect_flex_beam_stiffness_matrix(E, G, w, ht, L0 - h)

    for i in 0..3 {
        for j in 0..3 {
            assert_rel_close(dS_w[i, j], (Sp_w[i, j] - Sm_w[i, j]) / (2.0 * dw), 1e-5, 1e-3, "dS/dw")
            assert_rel_close(dS_h[i, j], (Sp_h[i, j] - Sm_h[i, j]) / (2.0 * dw), 1e-5, 1e-3, "dS/dh")
            assert_rel_close(dS_E[i, j], (Sp_E[i, j] - Sm_E[i, j]) / (2.0 * dE), 1e-5, 1e-8, "dS/dE")
            assert_rel_close(dS_G[i, j], (Sp_G[i, j] - Sm_G[i, j]) / (2.0 * dG), 1e-5, 1e-8, "dS/dG")
            assert_rel_close(dS_L[i, j], (Sp_L[i, j] - Sm_L[i, j]) / (2.0 * h), 1e-5, 1e-3, "dS/dL0")
        }
    }
}

@test
fn test_cantilever_large_deflection_and_stress_gradients() {
    let beam = ElementBehavior.rect_flex_beam(
        E: 210.0e9,
        G: 80.76923076923077e9,
        width: 0.02,
        height: 0.01,
        density: 7850.0,
    )
    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "root"),
            Node.new(1.0, 0.0, fy: -500.0, label: "tip"),
        ],
        [Element.by_label("root", "tip", beam, nbeams: 4)],
    )
    let fem = Solver.new(m)
    let out = fem.solve(SolverOptions { load_steps: 10, silent: true })

    assert out.steps.len() == 11, "expected initial step + 10 load steps"
    assert out.steps[0].iterations == 0, "step 0 has 0 iterations"
    assert !out.steps[0].has_jacobian, "step 0 has no jacobian"

    let last = out.last_step()
    assert last.has_jacobian, "last step has jacobian"
    assert last.iterations == 4, "expected 4 Newton iterations on final step"

    let tip = last.get_node_by_label("tip")
    // Exact reference values from examples/nonlinear_fem_py
    assert_rel_close(tip.x, 0.8981750122528138, 1e-10, 1e-10, "cantilever tip.x")
    assert_rel_close(tip.y, -0.4001065511342203, 1e-10, 1e-10, "cantilever tip.y")
    assert_rel_close(tip.rotation, -0.6202627847192268, 1e-10, 1e-10, "cantilever tip.rotation")

    let e0 = last.elements[0]
    assert_rel_close(e0.get_stress_at(0.0), 1347262518.3889816, 1e-10, 1e-3, "stress at xi=0")
    assert_rel_close(e0.get_stress_at(0.5), 1162755125.7644098, 1e-10, 1e-3, "stress at xi=0.5")
    assert_rel_close(e0.get_stress_at(1.0), 978240893.9256861, 1e-10, 1e-3, "stress at xi=1.0")

    let (cg, sg) = e0.get_stress_state_vector_gradient_at(0.5)
    let ref_cg = [
        -22222498.636811137,
        -148897479.39381045,
        -96921979.59262967,
        22222498.636811137,
        148897479.39381045,
        59407752.98459137,
    ]
    let ref_sg = [22280.9555861522, 370882.02191611845, 371749.6348092877]
    for i in 0..6 {
        assert_rel_close(cg[i], ref_cg[i], 1e-9, 1e-3, "stress coord gradient")
    }
    for i in 0..3 {
        assert_rel_close(sg[i], ref_sg[i], 1e-9, 1e-3, "stress sigma gradient")
    }

    let (dL0, db0) = e0.get_stress_geometry_gradient_at(0.5)
    let dw = e0.get_stress_property_gradient_at(0.5, "width")
    let dh = e0.get_stress_property_gradient_at(0.5, "height")
    assert_rel_close(dL0, 4649549358.378241, 1e-9, 1e-3, "stress dL0")
    assert_rel_close(db0, -37514226.60803828, 1e-9, 1e-3, "stress dbeta0")
    assert_rel_close(dw, -58137756288.22049, 1e-9, 1e-3, "stress dwidth")
    assert_rel_close(dh, -232516117718.99542, 1e-9, 1e-3, "stress dheight")
}

@test
fn test_pure_bending_cantilever_circular_arc() {
    let E = 210.0e9
    let G = 80.76923076923077e9
    let w = 0.02
    let h = 0.01
    let M = 200.0
    let L = 1.0
    let beam = ElementBehavior.rect_flex_beam(E: E, G: G, width: w, height: h, density: 7850.0)

    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "root"),
            Node.new(L, 0.0, moment: M, label: "tip"),
        ],
        [Element.by_label("root", "tip", beam, nbeams: 8)],
    )
    let out = Solver.new(m).solve(SolverOptions { load_steps: 10, silent: true })
    let tip = out.last_step().get_node_by_label("tip")

    // Exact match against Python reference solver
    assert_rel_close(tip.x, 0.9463701374490349, 1e-10, 1e-10, "pure bending tip.x")
    assert_rel_close(tip.y, 0.2782478744628851, 1e-10, 1e-10, "pure bending tip.y")
    assert_rel_close(tip.rotation, 0.5719155990841628, 1e-10, 1e-10, "pure bending tip.rotation")

    // Analytical Euler-Bernoulli circular arc comparison (EI = E*w*h^3/12, R = EI/M, theta = L/R)
    let EI = E * w * h^3 / 12.0
    let theta_exact = M * L / EI
    let R = EI / M
    assert_rel_close(tip.rotation, theta_exact, 2e-3, 1e-4, "circular arc angle")
    assert_rel_close(tip.x, R * sin(theta_exact), 2e-3, 1e-4, "circular arc x")
    assert_rel_close(tip.y, R * (1.0 - cos(theta_exact)), 2e-3, 1e-4, "circular arc y")
}

@test
fn test_nonlinear_two_bar_truss() {
    let truss = ElementBehavior.flex_truss(E: 70.0e9, A: 1.0e-4, density: 2700.0)
    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "left"),
            Node.new(2.0, 0.0, fix_pos: true, fix_rot: true, label: "right"),
            Node.new(1.0, 0.5, fy: -50000.0, fix_rot: true, label: "apex"),
        ],
        [
            Element.by_index(0, 2, truss),
            Element.by_index(1, 2, truss),
        ],
    )
    let out = Solver.new(m).solve(SolverOptions { load_steps: 10, silent: true })
    let apex = out.last_step().get_node_by_id(2)

    assert_rel_close(apex.x, 1.0, 1e-12, 1e-12, "truss apex.x symmetry")
    assert_rel_close(apex.y, 0.47897437688403005, 1e-10, 1e-10, "truss apex.y")
    let stress0 = out.last_step().elements[0].get_stress_at(0.5)
    let stress1 = out.last_step().elements[1].get_stress_at(0.5)
    assert_rel_close(stress0, -578731655.5735703, 1e-10, 1e-3, "truss element 0 stress")
    assert_rel_close(stress0, stress1, 1e-12, 1e-6, "truss stress symmetry")
}

@test
fn test_mixed_rigid_and_flexible_mechanism() {
    let beam = ElementBehavior.rect_flex_beam(
        E: 210.0e9,
        G: 80.76923076923077e9,
        width: 0.02,
        height: 0.01,
        density: 7850.0,
    )
    let rigid_b = ElementBehavior.rect_rigid_beam(width: 0.02, height: 0.02, density: 7850.0)
    let rigid_t = ElementBehavior.physical_rigid_truss(A: 2.0e-4, density: 7850.0)

    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "base"),
            Node.new(0.5, 0.0, label: "mid"),
            Node.new(1.0, 0.0, fx: 100.0, fy: -250.0, label: "end"),
            Node.new(0.0, 0.5, fix_pos: true, fix_rot: true, label: "top_pin"),
        ],
        [
            Element.by_label("base", "mid", beam, nbeams: 2),
            Element.by_label("mid", "end", rigid_b),
            Element.by_label("top_pin", "mid", rigid_t),
        ],
    )
    let fem = Solver.new(m)
    assert fem.nef == 6, "2 flexible beams -> 6 free strains"
    assert fem.nep == 4, "1 rigid beam + 1 rigid truss -> 4 prescribed strains"

    let out = fem.solve(SolverOptions { load_steps: 10, silent: true })
    let last = out.last_step()
    let mid = last.get_node_by_label("mid")
    let end = last.get_node_by_label("end")

    assert_rel_close(mid.x, 0.49992722240597076, 1e-10, 1e-10, "mixed mid.x")
    assert_rel_close(mid.y, -7.276700241439577e-5, 1e-9, 1e-11, "mixed mid.y")
    assert_rel_close(mid.rotation, -0.044643858279187355, 1e-10, 1e-10, "mixed mid.rot")
    assert_rel_close(end.x, 0.9994290366371328, 1e-10, 1e-10, "mixed end.x")
    assert_rel_close(end.y, -0.02238728200448799, 1e-10, 1e-10, "mixed end.y")
    assert_rel_close(end.rotation, -0.044643858279187355, 1e-10, 1e-10, "mixed end.rot")

    assert_rel_close(last.elements[2].get_stress_at(0.5), 46269144.82246186, 1e-9, 1e-2, "mixed rigid beam stress")
    assert_rel_close(last.elements[3].get_stress_at(0.5), 4381351.340297969, 1e-9, 1e-2, "mixed rigid truss stress")
}

@test
fn test_global_residual_jacobian_finite_difference() {
    let beam = ElementBehavior.rect_flex_beam(
        E: 1.0e5,
        G: 4.0e4,
        width: 0.02,
        height: 0.01,
        density: 7850.0,
    )
    let rigid_t = ElementBehavior.rigid_truss()
    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "a"),
            Node.new(0.6, 0.0, fy: -300.0, label: "b"),
            Node.new(0.0, 0.6, fix_pos: true, fix_rot: true, label: "c"),
        ],
        [
            Element.by_label("a", "b", beam),
            Element.by_label("c", "b", rigid_t),
        ],
    )
    let fem = Solver.new(m)
    var p = fem.initial_p()
    // Perturb state away from unloaded configuration so nonlinear terms are active
    p[0] += 0.01
    p[1] -= 0.05
    p[2] -= 0.12
    for i in fem.nf..p.len() {
        p[i] = 1.0e-3 * ((i + 1) as float)
    }

    let (_, J) = fem.compute_residuals(p, 0.7)
    let n = p.len()
    let h = 1e-6
    for col in 0..n {
        var pp = copy(p)
        var pm = copy(p)
        pp[col] += h
        pm[col] -= h
        let (rp, _) = fem.compute_residuals(pp, 0.7)
        let (rm, _) = fem.compute_residuals(pm, 0.7)
        for row in 0..n {
            let fd = (rp[row] - rm[row]) / (2.0 * h)
            assert_rel_close(J[row, col], fd, 1e-5, 1e-5, "global Jacobian FD mismatch")
        }
    }
}
