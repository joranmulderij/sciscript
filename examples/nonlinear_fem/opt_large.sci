// Large-Scale Nonlinear FEM Design Optimization Powered by `std.optimization` (SLSQP) + Compiler-Native AD
//
// Copy of `opt.sci` extended to a 10-segment tapered geometrically nonlinear steel cantilever beam:
//   - 20 design variables: `[w_0, h_0, w_1, h_1, ..., w_9, h_9]` (width & height of each segment in mm)
//   - 40 nonlinear/linear inequality constraints (`g(x) <= 0`):
//       - 1  tip deflection limit:          |tip.y| <= 100 mm
//       - 20 per-segment von Mises stress:  sigma_vm[i] <= 250 MPa   (at xi = 0.0 and xi = 1.0 of each segment)
//       - 10 aspect ratio (buckling) limit: h_i / w_i <= 4.0
//       - 9  monotone height taper:         h_{i+1} - h_i <= 0
//   - Box bounds: 8 mm <= w_i <= 100 mm,  8 mm <= h_i <= 100 mm
//
// All objective and constraint gradients are computed analytically via `ad.value_and_grad`
// (vectorized forward-mode AD + implicit differentiation through the nonlinear Newton-Raphson solver).
//
// Run with:
//   sciscript run examples/nonlinear_fem/opt_large.sci

use std.ad
use std.time
use std.optimization as opt
use std.optimization.{Eval, Problem}

use elements.beam_elements.{BeamElementCollection}
use model.{Model, Node, Element}
use solver.{Solver, SolverOptions}
use output.SolverOutput

const N_SEG: int = 10
const NBEAMS_PER_SEG: int = 5
const BEAM_LENGTH: float = 1.0
const TIP_FORCE_Y: float = -500.0
const MAX_TIP_DEFLECTION: float = 0.1
const MAX_STRESS: float = 250.0e6
const MAX_ASPECT_RATIO: float = 4.0

fn build_model(x: Vec<float, ?>) -> Model<BeamElementCollection> {
    let E = 210.0e9
    let nu = 0.3
    let G = E / (2.0 * (1.0 + nu))
    let density = 7850.0
    let seg_len = BEAM_LENGTH / N_SEG

    var nodes: Vec<Node, ?> = []
    for i in 0..(N_SEG + 1) {
        let px = i * seg_len
        if i == 0 {
            nodes.push(Node.new(px, 0.0, fix_pos: true, fix_rot: true, label: "root"))
        } else if i == N_SEG {
            nodes.push(Node.new(px, 0.0, fy: TIP_FORCE_Y, label: "tip"))
        } else {
            nodes.push(Node.new(px, 0.0))
        }
    }

    var elements: Vec<Element<BeamElementCollection>, ?> = []
    for i in 0..N_SEG {
        let width = x[2 * i] * 1.0e-3
        let height = x[2 * i + 1] * 1.0e-3
        let beam = BeamElementCollection.RectFlex(
            E: E,
            G: G,
            width: width,
            height: height,
            density: density,
        )
        elements.push(Element.by_index(i, i + 1, beam, nbeams: NBEAMS_PER_SEG))
    }

    return Model {
        nodes: nodes,
        elements: elements,
    }
}

fn solve(m: Model<BeamElementCollection>) -> SolverOutput<BeamElementCollection> {
    let fem = Solver.new(m)
    let options = SolverOptions {
        max_iterations: 15,
        tolerance: 1.0e-9,
        load_steps: 1,
        silent: true,
    }
    return fem.solve(options)
}

// Design variables `x = [w_0, h_0, ..., w_9, h_9]` (in mm for clean O(1) scaling).
// Vectorized forward-mode AD executes `evaluate` ONCE per `x` (1 `build_model`, 1 `Solver.new`,
// 1 nonlinear `solve`), propagating all 20 design-variable tangents simultaneously.
fn evaluate(x: Vec<float, ?>) -> Eval {
    let model = build_model(x)
    let mass = model.mass()
    let output = solve(model)
    let final_step = output.last_step()

    var ineq: Vec<float, ?> = []

    // 1. Tip deflection constraint: |tip.y| <= 100 mm
    let tip_y = final_step.get_node_by_label("tip").y
    ineq.push((-tip_y) / MAX_TIP_DEFLECTION - 1.0)

    // 2. Per-segment von Mises stress constraints (at start xi=0.0 and end xi=1.0 of each segment): sigma_vm <= 250 MPa
    for i in 0..N_SEG {
        let seg_start_stress = final_step.elements[i * NBEAMS_PER_SEG].get_stress_at(0.0)
        let seg_end_stress = final_step.elements[(i + 1) * NBEAMS_PER_SEG - 1].get_stress_at(1.0)
        ineq.push(seg_start_stress / MAX_STRESS - 1.0)
        ineq.push(seg_end_stress / MAX_STRESS - 1.0)
    }

    // 3. Per-segment aspect ratio constraints: h_i / w_i <= 4.0
    for i in 0..N_SEG {
        let w = x[2 * i]
        let h = x[2 * i + 1]
        ineq.push((h / w) / MAX_ASPECT_RATIO - 1.0)
    }

    // 4. Monotone height taper constraints: h_{i+1} <= h_i
    for i in 0..(N_SEG - 1) {
        let h_curr = x[2 * i + 1]
        let h_next = x[2 * (i + 1) + 1]
        ineq.push((h_next - h_curr) / 10.0)
    }

    Eval {
        fun: mass,
        ineq: ineq,
    }
}

fn main() {
    var x0: Vec<float, ?> = []
    var bounds: Vec<(float, float), ?> = []
    for i in 0..N_SEG {
        // Strictly feasible initial guess with a gentle taper so constraints start inactive
        x0.push(20.0)
        x0.push(30.0 - i * 1.0)
        bounds.push((8.0, 100.0))
        bounds.push((8.0, 100.0))
    }

    let problem = Problem.new(ad.value_and_grad(evaluate))
    // let problem = Problem.new(evaluate)
    let init_mass = build_model(x0).mass()

    let grad_check = opt.check_gradients(problem, x0, bounds: bounds)
    print("=== Gradient Check (AD vs Finite Difference) ===")
    print("${grad_check.message}")
    // assert grad_check.passed, "Gradient check failed: ${grad_check.message}"

    let start = time.Instant.now()
    let res = opt.slsqp_problem(
        problem,
        x0,
        bounds: bounds,
        options: opt.SlsqpOptions {
            ftol: 1.0e-6,
            xtol: 1.0e-6,
            max_iter: 1000,
        },
    )
    print("Optimization took ${start.elapsed().ms()} ms")

    let model_opt = build_model(res.x)
    let output = solve(model_opt)
    let final_step = output.last_step()
    let tip_y_opt = final_step.get_node_by_label("tip").y

    print("=== Tapered Nonlinear FEM Optimization (SLSQP + AD) ===")
    print("Problem size:   ${x0.len()} design variables, ${1 + 2 * N_SEG + N_SEG + (N_SEG - 1)} inequality constraints")
    print("Status:         ${res.message} (success=${res.success})")
    print("Iterations:     ${res.iterations} (objective evals: ${res.nfev})")
    print("Mass:           ${res.fun:.4f} kg (initial: ${init_mass:.4f} kg)")
    print("Tip deflection: ${tip_y_opt * 1000.0:.2f} mm (limit: -${MAX_TIP_DEFLECTION * 1000.0:.2f} mm)")
    print("")
    print("Seg |   w (mm) |   h (mm) |  h/w  | stress@0 (MPa) | stress@1 (MPa)")
    print("----+----------+----------+-------+----------------+---------------")
    for i in 0..N_SEG {
        let w = res.x[2 * i]
        let h = res.x[2 * i + 1]
        let sigma0 = final_step.elements[i * NBEAMS_PER_SEG].get_stress_at(0.0)
        let sigma1 = final_step.elements[(i + 1) * NBEAMS_PER_SEG - 1].get_stress_at(1.0)
        print(" ${i}  | ${w:8.3f} | ${h:8.3f} | ${h / w:5.2f} | ${sigma0 / 1.0e6:14.2f} | ${sigma1 / 1.0e6:13.2f}")
    }
}
