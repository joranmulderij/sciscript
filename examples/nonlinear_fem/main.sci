// Simple Nonlinear FEM Example: Large-Deflection Cantilever Beam
//
// Run with:
//   sciscript run examples/nonlinear_fem/main.sci

use elements.beam_elements.{BeamElementCollection}
use model.{ElementBehavior, Model, Node, Element}
use solver.{Solver, SolverOptions}

fn main() {
    // Steel rectangular beam: L = 1.0 m, width = 20 mm, height = 10 mm
    let E = 210.0e9
    let nu = 0.3
    let G = E / (2.0 * (1.0 + nu))
    let beam = BeamElementCollection.RectFlex(
        E: E,
        G: G,
        width: 0.02,
        height: 0.01,
        density: 7850.0,
    )

    // Clamped root at (0, 0) and downward tip force Fy = -500 N at (1, 0)
    let m = Model.new(
        [
            Node.new(0.0, 0.0, fix_pos: true, fix_rot: true, label: "root"),
            Node.new(1.0, 0.0, fy: -500.0, label: "tip"),
        ],
        [
            Element.by_labels("root", "tip", beam, nbeams: 4),
        ],
    )

    let fem = Solver.new(m)
    let options = SolverOptions {
        max_iterations: 15,
        tolerance: 5.0e-7,
        load_steps: 10,
        silent: false,
    }
    let result = fem.solve(options)
    let final_step = result.last_step()
    let tip = final_step.get_node_by_label("tip")
    let root_stress = final_step.elements[0].get_stress_at(0.0)

    print("")
    print("=== Cantilever Beam Large-Deflection Solution ===")
    print("Tip position:       (${tip.x:.6f}, ${tip.y:.6f}) m")
    print("Tip deflection dy:  ${tip.y * 1000.0:.2f} mm")
    print("Tip foreshortening: ${(1.0 - tip.x) * 1000.0:.2f} mm")
    print("Tip rotation:       ${tip.rotation:.6f} rad (${tip.rotation * 180.0 / PI:.2f} deg)")
    print("Root von Mises:     ${root_stress / 1.0e6:.2f} MPa")
    print("Beam mass:          ${beam.mass(1.0):.3f} kg")
    print("Final step iters:   ${final_step.iterations}")
}
