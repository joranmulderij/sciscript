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

use std.time

use std.optimization as opt
use std.optimization.{Eval, Problem}

use elements.beam_elements.{BeamElementCollection}
use model.{Model, Node, Element}
use solver.{Solver, SolverOptions}
use output.SolverOutput

fn build_model(x: Vec<float, ?>) -> Model<BeamElementCollection> {
    let width = x[0] * 1.0e-3
    let height = x[1] * 1.0e-3
    let E = 210.0e9
    let nu = 0.3
    let G = E / (2.0 * (1.0 + nu))
    let beam = BeamElementCollection.RectFlex(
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
            Element.by_labels("root", "tip", beam, nbeams: 100),
        ],
    }
}

fn solve(m: Model<BeamElementCollection>) -> SolverOutput<BeamElementCollection> {
    let fem = Solver.new(m)
    let options = SolverOptions {
        max_iterations: 15,
        // tolerance: 1.0e-9,
        load_steps: 1,
        silent: true,
    }
    let result = fem.solve(options)
    return result
}

// Design variables `x_norm = x / x0` (automatically normalized so `x0_norm = [1, 1]` and `f(x0_norm) = 1`).
// Vectorized forward-mode AD executes `evaluate` ONCE per `x` (1 `build_model`, 1 `Solver.new`,
// 1 nonlinear `solve`), propagating all design-variable tangents simultaneously.
fn evaluate(x_norm: Vec<float, ?>, ctx: (Vec<float, ?>, float)) -> Eval {
    let (x0, m0) = ctx
    let x = [for i in 0..x_norm.len() { x_norm[i] * x0[i] }]
    print(x)
    let model = build_model(x)
    let mass = model.mass()

    let start = time.Instant.now()
    let output = solve(model)
    print('Model solve took ', start.elapsed().ms(), ' ms')

    let final_step = output.last_step()
    let tip_y = final_step.get_node_by_label("tip").y
    let root_stress = final_step.elements[0].get_stress_at(0.0)
    Eval {
        fun: mass / m0,
        ineq: [
            (-tip_y) / 0.1 - 1.0,
            root_stress / 250.0e6 - 1.0,
        ],
    }

}

fn main() {
    let x0 = [25.0, 25.0]
    let bounds = [(12.0, 100.0), (12.0, 100.0)]
    let init_mass = build_model(x0).mass()

    // Automatically normalize initial guess and bounds by `x0`
    let x0_norm = [for _ in 0..x0.len() { 1.0 }]
    let bounds_norm = [for i in 0..x0.len() {
            let (lo, hi) = bounds[i]
            (lo / x0[i], hi / x0[i])
    }]
    let problem = Problem.new(ad.value_and_grad(evaluate), ctx: (x0, init_mass)) // With analytical gradients
    // let problem = Problem.new(evaluate, ctx: (x0, init_mass)) // No analytical gradients

    let grad_check = opt.check_gradients(problem, x0_norm, bounds: bounds_norm)
    print("=== Gradient Check (AD vs Finite Difference) ===")
    print("${grad_check.message}")
    assert grad_check.passed, "Gradient check failed: ${grad_check.message}"

    let start = time.Instant.now()
    let res = opt.slsqp_problem(
        problem,
        x0_norm,
        bounds: bounds_norm,
        options: opt.SlsqpOptions {
            ftol: 1.0e-6,
            xtol: 1.0e-6,
            max_iter: 100,
        },
    )
    print('Optimization took ', start.elapsed().ms(), ' ms')

    let x_opt = [for i in 0..x0.len() { res.x[i] * x0[i] }]
    let model_opt = build_model(x_opt)
    let output = solve(model_opt)
    let final_step = output.last_step()
    let tip_y_opt = final_step.get_node_by_label("tip").y
    let root_stress_opt = final_step.elements[0].get_stress_at(0.0)

    print("=== Constrained Nonlinear FEM Optimization (SLSQP + AD) ===")
    print("Status:         ${res.message} (success=${res.success})")
    print("Iterations:     ${res.iterations} (objective evals: ${res.nfev})")
    print("Initial beam:   w = ${x0[0]:.4f} mm, h = ${x0[1]:.4f} mm")
    print("Optimal beam:   w = ${x_opt[0]:.4f} mm, h = ${x_opt[1]:.4f} mm")
    print("Mass:           ${res.fun * init_mass:.4f} kg (initial: ${init_mass:.4f} kg)")
    print("Tip deflection: ${tip_y_opt * 1000.0:.2f} mm (limit: -100.00 mm)")
    print("Root von Mises: ${root_stress_opt / 1.0e6:.2f} MPa (limit: 250.00 MPa)")
}
