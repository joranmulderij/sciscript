// Nonlinear FEM Design Optimization Powered by `std.optimization` (SLSQP) + Compiler-Native AD
//
// Minimizes the mass of a geometrically nonlinear steel cantilever beam over `[width, height]`
// subject to hard nonlinear inequality constraints (`g(x) <= 0`):
//   - Tip deflection:  |tip.y| <= 100 mm
//   - Root von Mises:  sigma_vm <= 250 MPa
//   - Box bounds:      8 mm <= width <= 100 mm,  8 mm <= height <= 100 mm
//
// All objective and constraint gradients are computed analytically via `ad.grad`
// (using implicit differentiation through the nonlinear Newton-Raphson solver).
//
// Run with:
//   sciscript run examples/nonlinear_fem/opt.sci

use std.ad

use std.optimization as opt
use std.optimization.{Eval, Problem}

use elements.elements.{ElementBehavior}
use model.{Model, Node, Element}
use solver.{Solver, SolverOptions}
use output.SolverOutput

fn build_model(width: float, height: float) -> Model {
    let E = 210.0e9
    let nu = 0.3
    let G = E / (2.0 * (1.0 + nu))
    let beam = ElementBehavior.RectFlexBeam(
        E: E,
        G: G,
        width: width,
        height: height,
        density: 7850.0,
    )
    return Model {
        nodes: [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "root"),
            Node.new(1.0, 0.0, fy: -500.0, label: "tip"),
        ],
        elements: [
            Element.by_label("root", "tip", beam, nbeams: 20),
        ],
    }
}

fn solve(m: Model) -> SolverOutput {
    let fem = Solver.new(m)
    let options = SolverOptions {
        max_iterations: 15,
        tolerance: 1.0e-9,
        load_steps: 5,
        silent: true,
    }
    let result = fem.solve(options)
    return result
}

fn mass_at(x: Vec<float, ?>) -> float {
    build_model(x[0] * 1.0e-3, x[1] * 1.0e-3).mass()
}

fn tip_con_at(x: Vec<float, ?>, p_star: Vec<float, ?>, J_star: Mat<float, ?, ?>) -> float {
    let model = build_model(x[0] * 1.0e-3, x[1] * 1.0e-3)
    let step = Solver.new(model).linearize_at(p_star, J_star)
    let tip_y = step.get_node_by_label("tip").y
    (-tip_y) / 0.1 - 1.0
}

fn stress_con_at(x: Vec<float, ?>, p_star: Vec<float, ?>, J_star: Mat<float, ?, ?>) -> float {
    let model = build_model(x[0] * 1.0e-3, x[1] * 1.0e-3)
    let step = Solver.new(model).linearize_at(p_star, J_star)
    let root_stress = step.elements[0].get_stress_at(0.0)
    root_stress / 250.0e6 - 1.0
}

// Design variables `x = [width_mm, height_mm]` (in mm for clean O(1) scaling).
// Runs the nonlinear FEM solver ONCE per `x`, then computes exact analytical gradients
// via implicit linearization at the converged `(p, J)` and returns them in `Eval`.
fn evaluate(x: Vec<float, ?>) -> Eval {
    print(x)
    let model = build_model(x[0] * 1.0e-3, x[1] * 1.0e-3)
    let mass = model.mass()
    let output = solve(model)
    let final_step = output.last_step()
    let tip_y = final_step.get_node_by_label("tip").y
    let root_stress = final_step.elements[0].get_stress_at(0.0)

    let mass_grad = ad.grad(mass_at, x)
    let tip_grad = ad.grad(tip_con_at, x, final_step.p, final_step.J)
    let stress_grad = ad.grad(stress_con_at, x, final_step.p, final_step.J)

    Eval {
        fun: mass,
        grad: Some(mass_grad),
        ineq: [
            (-tip_y) / 0.1 - 1.0,
            root_stress / 250.0e6 - 1.0,
        ],
        ineq_jac: Some([tip_grad, stress_grad]),
    }
}

fn main() {
    let x0 = [25.0, 25.0]
    let init_mass = build_model(x0[0] * 1.0e-3, x0[1] * 1.0e-3).mass()

    let res = opt.slsqp_problem(
        Problem.new(evaluate),
        x0,
        bounds: [(12.0, 100.0), (12.0, 100.0)],
        options: opt.SlsqpOptions {
            ftol: 1.0e-8,
            xtol: 1.0e-8,
            max_iter: 100,
        },
    )

    let m_opt = build_model(res.x[0] * 1.0e-3, res.x[1] * 1.0e-3)
    let output = solve(m_opt)
    let final_step = output.last_step()
    let tip_y_opt = final_step.get_node_by_label("tip").y
    let root_stress_opt = final_step.elements[0].get_stress_at(0.0)

    print("=== Constrained Nonlinear FEM Optimization (SLSQP + AD) ===")
    print("Status:         ${res.message} (success=${res.success})")
    print("Iterations:     ${res.iterations} (objective evals: ${res.nfev})")
    print("Initial beam:   w = ${x0[0]:.4f} mm, h = ${x0[1]:.4f} mm")
    print("Optimal beam:   w = ${res.x[0]:.4f} mm, h = ${res.x[1]:.4f} mm")
    print("Mass:           ${res.fun:.4f} kg (initial: ${init_mass:.4f} kg)")
    print("Tip deflection: ${tip_y_opt * 1000.0:.2f} mm (limit: -100.00 mm)")
    print("Root von Mises: ${root_stress_opt / 1.0e6:.2f} MPa (limit: 250.00 MPa)")
}
