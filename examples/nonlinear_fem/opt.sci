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

use std.optimization as opt
use std.optimization.{Constraint, Objective}

use elements.elements.{ElementBehavior}
use model.{Model, Node, Element}
use solver.{Solver, SolverOptions}

fn build_cantilever(width: float, height: float) -> Model {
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
    Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "root"),
            Node.new(1.0, 0.0, fy: -500.0, label: "tip"),
        ],
        [
            Element.by_label("root", "tip", beam, nbeams: 4),
        ],
    )
}

fn solve_cantilever(m: Model) -> (float, float) {
    let fem = Solver.new(m)
    let options = SolverOptions {
        max_iterations: 15,
        tolerance: 1.0e-9,
        load_steps: 5,
        silent: true,
    }
    let result = fem.solve(options)
    let final_step = result.last_step()
    let tip = final_step.get_node_by_label("tip")
    let root_stress = final_step.elements[0].get_stress_at(0.0)
    (tip.y, root_stress)
}

// Design variables `x = [width_mm, height_mm]` (in mm for clean O(1) scaling).
fn mass_obj(x: Vec<float, ?>) -> float {
    build_cantilever(x[0] * 1.0e-3, x[1] * 1.0e-3).mass()
}

/// Inequality constraint: `|tip.y| / 0.10 - 1.0 <= 0`  <=>  `|tip.y| <= 100 mm`.
fn deflection_con(x: Vec<float, ?>) -> float {
    let m = build_cantilever(x[0] * 1.0e-3, x[1] * 1.0e-3)
    let (tip_y, _) = solve_cantilever(m)
    (-tip_y) / 0.01 - 1.0
}

/// Inequality constraint: `sigma_vm / 250 MPa - 1.0 <= 0`  <=>  `sigma_vm <= 250 MPa`.
fn stress_con(x: Vec<float, ?>) -> float {
    let m = build_cantilever(x[0] * 1.0e-3, x[1] * 1.0e-3)
    let (_, root_stress) = solve_cantilever(m)
    root_stress / 250.0e6 - 1.0
}

fn main() {
    let x0 = [25.0, 25.0]
    let init_mass = mass_obj(x0)

    let res = opt.slsqp(
        Objective.with_ad(mass_obj),
        x0,
        bounds: [(8.0, 100.0), (8.0, 100.0)],
        ineq: [
            Constraint.with_ad(deflection_con),
            Constraint.with_ad(stress_con),
        ],
        options: opt.SlsqpOptions {
            ftol: 1.0e-8,
            xtol: 1.0e-8,
            max_iter: 100,
        },
    )

    let m_opt = build_cantilever(res.x[0] * 1.0e-3, res.x[1] * 1.0e-3)
    let (ty_opt, vm_opt) = solve_cantilever(m_opt)

    print("=== Constrained Nonlinear FEM Optimization (SLSQP + AD) ===")
    print("Status:         ${res.message} (success=${res.success})")
    print("Iterations:     ${res.iterations} (objective evals: ${res.nfev})")
    print("Initial beam:   w = ${x0[0]:.4f} mm, h = ${x0[1]:.4f} mm")
    print("Optimal beam:   w = ${res.x[0]:.4f} mm, h = ${res.x[1]:.4f} mm")
    print("Mass:           ${res.fun:.4f} kg (initial: ${init_mass:.4f} kg)")
    print("Tip deflection: ${ty_opt * 1000.0:.2f} mm (limit: -100.00 mm)")
    print("Root von Mises: ${vm_opt / 1.0e6:.2f} MPa (limit: 250.00 MPa)")
}
