// Comprehensive unit and integration tests for the SciScript nonlinear FEM solver.
//
// Run with:
//   sciscript test examples/nonlinear_fem/nonlinear_fem_test.sci

use std.ad
use std.optimization
use std.optimization.{Objective, Constraint, SlsqpOptions}
use elements.util
use elements.beam_elements.{BeamElementCollection}
use elements.truss_elements.{Truss}
use model.{ElementBehavior, Model, Node, Element}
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
    assert_close(hypot(3.0, 4.0), 5.0, 1e-12, "hypot(3,4)")
    assert_close(hypot(0.0, 0.0), 0.0, 1e-12, "hypot(0,0)")

    assert_close(atan2(0.0, 1.0), 0.0, 1e-12, "atan2(+x)")
    assert_close(atan2(1.0, 0.0), 0.5 * PI, 1e-12, "atan2(+y)")
    assert_close(atan2(-1.0, 0.0), -0.5 * PI, 1e-12, "atan2(-y)")
    assert_close(atan2(1.0, -1.0), 0.75 * PI, 1e-12, "atan2(Q2)")
    assert_close(atan2(-1.0, -1.0), -0.75 * PI, 1e-12, "atan2(Q3)")

    assert_close(util.wrap_angle(3.0 * PI / 2.0), -0.5 * PI, 1e-12, "wrap_angle > pi")
    assert_close(util.wrap_angle(-3.0 * PI / 2.0), 0.5 * PI, 1e-12, "wrap_angle < -pi")

    assert_close(cbrt(27.0), 3.0, 1e-12, "cbrt(27)")
    assert_close(cbrt(-8.0), -2.0, 1e-12, "cbrt(-8)")

    // Cubic with 3 distinct real roots: (y - 1)(y + 2)(y - 3) = y^3 - 2y^2 - 5y + 6 = 0
    let r3 = util.solve_cubic_real_roots(1.0, -2.0, -5.0, 6.0)
    assert r3.len() == 3, "expected 3 real roots"
    for y in r3 {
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
    let bd = block_diag([b1, b2])
    let (br, bc) = bd.shape()
    assert br == 4 && bc == 4, "block_diag shape"
    assert_close(bd[0, 1], 2.0, 1e-12, "bd[0,1]")
    assert_close(bd[2, 3], 6.0, 1e-12, "bd[2,3]")
    assert_close(bd[0, 3], 0.0, 1e-12, "bd off-block zero")
}

@test
fn test_truss_element_kinematics() {
    let dx = 1.15
    let dy = -0.35
    let phi_p = 0.1
    let phi_q = -0.2
    let L0 = 1.1
    let beta0 = -0.25
    let h = 1e-6

    let truss = Truss.Flex(E: 70.0e9, A: 1.5e-4, density: 2700.0)
    let (_, Dx) = truss.element_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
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

    assert_close(truss.mass(L0), 2700.0 * 1.5e-4 * L0, 1e-12, "truss mass")

    let S = truss.stiffness_matrix(L0)
    assert_rel_close(S[0, 0], 70.0e9 * 1.5e-4 / L0, 1e-12, 1e-9, "truss S00")
}

@test
fn test_beam_element_kinematics_and_hessians() {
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
    let beam = BeamElementCollection.RectFlex(E: E, G: G, width: w, height: ht, density: 7850.0)

    let (_, Dx) = beam.element_D_matrices(dx, dy, phi_p, phi_q, L0, beta0)
    let He = beam.element_hessian_matrices(dx, dy, phi_p, phi_q, L0, beta0)

    // Verify Dx against finite differences of De wrt all 6 nodal DOFs
    for dof in 0..6 {
        let ddx = match dof { 0 => -h, 3 => h, _ => 0.0 }
        let ddy = match dof { 1 => -h, 4 => h, _ => 0.0 }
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
}

@test
fn test_cantilever_large_deflection() {
    let beam = BeamElementCollection.RectFlex(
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
        [Element.by_labels("root", "tip", beam, nbeams: 4)],
    )
    let fem = Solver.new(m)
    let out = fem.solve(SolverOptions { load_steps: 10, silent: true })

    assert out.steps.len() == 11, "expected initial step + 10 load steps"
    assert out.steps[0].iterations == 0, "step 0 has 0 iterations"

    let last = out.last_step()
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
}

@test
fn test_pure_bending_cantilever_circular_arc() {
    let E = 210.0e9
    let G = 80.76923076923077e9
    let w = 0.02
    let h = 0.01
    let M = 200.0
    let L = 1.0
    let beam = BeamElementCollection.RectFlex(E: E, G: G, width: w, height: h, density: 7850.0)

    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "root"),
            Node.new(L, 0.0, moment: M, label: "tip"),
        ],
        [Element.by_labels("root", "tip", beam, nbeams: 8)],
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
    let truss = Truss.Flex(E: 70.0e9, A: 1.0e-4, density: 2700.0)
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
fn test_mixed_rigid_and_flexible_beams() {
    let beam = BeamElementCollection.RectFlex(
        E: 210.0e9,
        G: 80.76923076923077e9,
        width: 0.02,
        height: 0.01,
        density: 7850.0,
    )
    let rigid_b = BeamElementCollection.RectRigid(width: 0.02, height: 0.02, density: 7850.0)

    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "base"),
            Node.new(0.5, 0.0, label: "mid"),
            Node.new(1.0, 0.0, fx: 100.0, fy: -250.0, label: "end"),
        ],
        [
            Element.by_labels("base", "mid", beam, nbeams: 2),
            Element.by_labels("mid", "end", rigid_b),
        ],
    )
    let fem = Solver.new(m)
    assert fem.nef == 6, "2 flexible beams -> 6 free strains"
    assert fem.nep == 3, "1 rigid beam -> 3 prescribed strains"

    let out = fem.solve(SolverOptions { load_steps: 10, silent: true })
    let last = out.last_step()
    let mid = last.get_node_by_label("mid")
    let end = last.get_node_by_label("end")

    // Rigid beam segment preserves exact length and rotates rigidly with the mid node
    let rigid_len = hypot(end.x - mid.x, end.y - mid.y)
    assert_rel_close(rigid_len, 0.5, 1e-10, 1e-10, "rigid beam length preserved")
    assert_rel_close(end.rotation, mid.rotation, 1e-10, 1e-10, "rigid beam rotation preserved")
    assert last.elements[2].get_stress_at(0.5) > 0.0, "rigid beam stress should be positive"
}

@test
fn test_mixed_rigid_and_flexible_trusses() {
    let flex_t = Truss.Flex(E: 70.0e9, A: 1.0e-4, density: 2700.0)
    let rigid_t = Truss.PhysicalRigid(A: 2.0e-4, density: 7850.0)
    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "left"),
            Node.new(2.0, 0.0, fix_pos: true, fix_rot: true, label: "right"),
            Node.new(1.0, 0.5, fy: -5000.0, fix_rot: true, label: "apex"),
        ],
        [
            Element.by_labels("left", "apex", flex_t),
            Element.by_labels("right", "apex", rigid_t),
        ],
    )
    let fem = Solver.new(m)
    assert fem.nef == 1, "1 flexible truss -> 1 free strain"
    assert fem.nep == 1, "1 rigid truss -> 1 prescribed strain"

    let out = fem.solve(SolverOptions { load_steps: 10, silent: true })
    let last = out.last_step()
    let apex = last.get_node_by_label("apex")
    let right_len = hypot(apex.x - 2.0, apex.y - 0.0)
    assert_rel_close(right_len, hypot(1.0, 0.5), 1e-10, 1e-10, "rigid truss length preserved")
    assert last.elements[1].get_stress_at(0.5) < 0.0, "rigid truss should be in compression"
}

@test
fn test_global_residual_jacobian_finite_difference() {
    let beam = BeamElementCollection.RectFlex(
        E: 1.0e5,
        G: 4.0e4,
        width: 0.02,
        height: 0.01,
        density: 7850.0,
    )
    let rigid_b = BeamElementCollection.Rigid
    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "a"),
            Node.new(0.6, 0.0, fy: -300.0, label: "b"),
            Node.new(0.0, 0.6, fix_pos: true, fix_rot: true, label: "c"),
        ],
        [
            Element.by_labels("a", "b", beam),
            Element.by_labels("c", "b", rigid_b),
        ],
    )
    let fem = Solver.new(m)
    var p = fem.initial_p()
    // Perturb state away from unloaded configuration so nonlinear terms are active
    p[0..3] += [0.01, -0.05, -0.12]
    for i in fem.nf..p.len() {
        p[i] = 1.0e-3 * (i + 1)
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

fn ad_cantilever_model(w: float, ht: float, span: float, load_y: float) -> Model<BeamElementCollection> {
    let E = 210.0e9
    let G = E / (2.0 * (1.0 + 0.3))
    let beam = BeamElementCollection.RectFlex(
        E: E,
        G: G,
        width: w,
        height: ht,
        density: 7850.0,
    )
    Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "root"),
            Node.new(span, 0.0, fy: load_y, label: "tip"),
        ],
        [
            Element.by_labels("root", "tip", beam, nbeams: 4),
        ],
    )
}

fn ad_cantilever_tip_y(params: Vec<float, 4>) -> float {
    let m = ad_cantilever_model(params[0], params[1], params[2], params[3])
    let fem = Solver.new(m)
    let out = fem.solve(SolverOptions {
        max_iterations: 15,
        tolerance: 1.0e-10,
        load_steps: 6,
        silent: true,
    })
    out.last_step().get_node_by_label("tip").y
}

fn ad_cantilever_root_stress(params: Vec<float, 2>) -> float {
    let m = ad_cantilever_model(params[0], params[1], 1.0, -500.0)
    let fem = Solver.new(m)
    let out = fem.solve(SolverOptions {
        max_iterations: 15,
        tolerance: 1.0e-10,
        load_steps: 6,
        silent: true,
    })
    out.last_step().elements[0].get_stress_at(0.0)
}

fn ad_cantilever_mass_wrt_h(ht: float) -> float {
    ad_cantilever_model(0.02, ht, 1.0, -500.0).mass()
}

@test
fn test_ad_analytical_gradients_vs_finite_differences() {
    // 1. Model.mass derivative via ad.deriv & ad.value_and_deriv
    let (mass_val, dmass_dh) = ad.value_and_deriv(ad_cantilever_mass_wrt_h, 0.015)
    assert_close(mass_val, 7850.0 * 0.02 * 0.015 * 1.0, 1e-12, "mass primal")
    assert_close(dmass_dh, 7850.0 * 0.02 * 1.0, 1e-12, "dmass/dh exact")

    // 2. Nonlinear large-deflection cantilever tip_y gradient wrt [width, height, span, load_y]
    let p4: Vec<float, 4> = [0.02, 0.012, 1.0, -500.0]
    let (ty_val, g_ty) = ad.value_and_grad(ad_cantilever_tip_y, p4)
    assert_close(ty_val, ad_cantilever_tip_y(p4), 1e-12, "tip_y primal")

    let steps: Vec<float, 4> = [1e-6, 1e-6, 1e-5, 1e-3]
    for i in 0..4 {
        var pp = copy(p4)
        var pm = copy(p4)
        pp[i] += steps[i]
        pm[i] -= steps[i]
        let fd = (ad_cantilever_tip_y(pp) - ad_cantilever_tip_y(pm)) / (2.0 * steps[i])
        assert_rel_close(g_ty[i], fd, 1e-5, 1e-7, "tip_y grad vs FD")
    }

    // 3. Nonlinear root von Mises stress gradient wrt [width, height]
    let p2: Vec<float, 2> = [0.02, 0.015]
    let g_vm = ad.grad(ad_cantilever_root_stress, p2)
    let h = 1e-6
    for i in 0..2 {
        var pp = copy(p2)
        var pm = copy(p2)
        pp[i] += h
        pm[i] -= h
        let fd = (ad_cantilever_root_stress(pp) - ad_cantilever_root_stress(pm)) / (2.0 * h)
        assert_rel_close(g_vm[i], fd, 1e-5, 1e-2, "root von Mises stress grad vs FD")
    }
}

fn opt_beam_mass_mm(x: Vec<float, ?>) -> float {
    ad_cantilever_model(x[0] * 1.0e-3, x[1] * 1.0e-3, 1.0, -500.0).mass()
}
fn opt_beam_mass_grad_mm(x: Vec<float, ?>) -> Vec<float, ?> = ad.grad(opt_beam_mass_mm, x)

fn opt_beam_defl_con_mm(x: Vec<float, ?>) -> float {
    let m = ad_cantilever_model(x[0] * 1.0e-3, x[1] * 1.0e-3, 1.0, -500.0)
    let fem = Solver.new(m)
    let out = fem.solve(SolverOptions { max_iterations: 15, tolerance: 1.0e-9, load_steps: 5, silent: true })
    (-out.last_step().get_node_by_label("tip").y) / 0.10 - 1.0
}
fn opt_beam_defl_grad_mm(x: Vec<float, ?>) -> Vec<float, ?> = ad.grad(opt_beam_defl_con_mm, x)

fn opt_beam_stress_con_mm(x: Vec<float, ?>) -> float {
    let m = ad_cantilever_model(x[0] * 1.0e-3, x[1] * 1.0e-3, 1.0, -500.0)
    let fem = Solver.new(m)
    let out = fem.solve(SolverOptions { max_iterations: 15, tolerance: 1.0e-9, load_steps: 5, silent: true })
    out.last_step().elements[0].get_stress_at(0.0) / 250.0e6 - 1.0
}
fn opt_beam_stress_grad_mm(x: Vec<float, ?>) -> Vec<float, ?> = ad.grad(opt_beam_stress_con_mm, x)

@test
fn test_slsqp_nonlinear_fem_mass_optimization() {
    let res = optimization.slsqp(
        Objective { func: opt_beam_mass_mm, grad: Some(opt_beam_mass_grad_mm) },
        [25.0, 25.0],
        bounds: [(8.0, 100.0), (8.0, 100.0)],
        ineq: [
            Constraint { func: opt_beam_defl_con_mm, grad: Some(opt_beam_defl_grad_mm) },
            Constraint { func: opt_beam_stress_con_mm, grad: Some(opt_beam_stress_grad_mm) },
        ],
        options: SlsqpOptions { ftol: 1.0e-8, xtol: 1.0e-8, max_iter: 100 },
    )
    assert res.success, "SLSQP nonlinear FEM optimization failed"
    // Optimal width hits lower bound 8 mm; stress constraint is active at 250 MPa; deflection stays well below 100 mm
    assert_close(res.x[0], 8.0, 1e-3, "optimal width should hit lower bound 8 mm")
    assert opt_beam_defl_con_mm(res.x) <= 1e-5, "deflection constraint violated"
    assert opt_beam_stress_con_mm(res.x) <= 1e-5, "stress constraint violated"
    assert abs(opt_beam_stress_con_mm(res.x)) < 1e-4, "stress constraint should be active at optimum"
    assert res.fun < 2.5, "optimized mass should be below 2.5 kg"
}
