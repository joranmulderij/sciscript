//! Rigorous end-to-end LSP test suite covering:
//! - Same-file and cross-file Go-to-Definition (structs, struct literals, struct fields,
//!   enums, enum variants, match patterns, static & instance `impl` methods, `Self`,
//!   `use` paths & braced/single/aliased imports, functions, `extern type`/`extern fn`,
//!   constants, type aliases, transitive imports, string interpolations, closures, loops,
//!   set-builders, pipe operator, broadcast calls, `ad.deriv`, const-generic dims)
//! - Real multi-file projects (`examples/nonlinear_fem/`, `examples/packages/thermo/`,
//!   `examples/packages/kalman/`, `examples/packages/counter/`, and all standalone examples)
//! - Cross-file Find All References & strict isolation (zero false-positive leaks)
//! - Cross-file Rename & `prepareRename` safety (`Self`, aliases, modules, stdlib rejection)
//! - Hover on every symbol kind (including methods, variants, struct literals, `use` items)
//! - Signature Help (static methods, instance methods, enum variants, imported fns, named args)
//! - Completions (`self.` inside `impl` methods, `Enum.`, `Struct { ... }`, `mod.`, chained calls/indices)
//! - Document Symbols, Workspace Symbols, Semantic Tokens, Document Highlights, Call Hierarchy,
//!   CodeLens, Inlay Hints, Code Actions
//! - Live unsaved edits shifting line numbers across files + `didClose` disk revert
//! - `workspaceFolders` initialization, percent-encoded URI paths, and error-resilient navigation

use sciscript_lsp::{path_to_uri, LspServer};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Find 0-based `(line, col)` of the `occ`-th occurrence (0-indexed) of `needle` inside `line_needle`
/// (or across the whole file when `line_needle` is `None`).
fn find_pos(src: &str, line_needle: &str, token: &str) -> (usize, usize) {
    for (line_idx, line) in src.lines().enumerate() {
        if line.contains(line_needle) {
            let sub_start = line.find(line_needle).unwrap();
            let tok_rel = line[sub_start..]
                .find(token)
                .unwrap_or_else(|| panic!("token `{token}` not found in `{line_needle}` on line {line_idx}: `{line}`"));
            let byte_col = sub_start + tok_rel;
            let utf16_col = line[..byte_col].encode_utf16().count();
            return (line_idx, utf16_col);
        }
    }
    panic!("line containing `{line_needle}` not found in source");
}

/// Assert Go-to-Definition at `(line_needle, token)` in `src_uri` resolves to `expected_file_suffix`
/// on a line containing `expected_def_line_needle` with exact identifier `expected_ident`.
fn assert_def(
    srv: &LspServer,
    src_uri: &str,
    src: &str,
    line_needle: &str,
    token: &str,
    expected_uri_suffix: &str,
    expected_target_src: &str,
    expected_def_line_needle: &str,
    expected_ident: &str,
) {
    let (line, col) = find_pos(src, line_needle, token);
    let def = srv.definition(src_uri, line, col);
    assert!(
        !def.is_null(),
        "definition returned null for `{token}` in `{line_needle}` (line {line}, col {col})"
    );
    let got_uri = def["uri"]
        .as_str()
        .unwrap_or_else(|| panic!("missing uri in definition response: {def}"));
    assert!(
        got_uri.ends_with(expected_uri_suffix),
        "for `{token}` in `{line_needle}`: expected uri ending with `{expected_uri_suffix}`, got `{got_uri}`"
    );
    let (exp_line, exp_col) = find_pos(expected_target_src, expected_def_line_needle, expected_ident);
    let got_line = def["range"]["start"]["line"].as_u64().unwrap() as usize;
    let got_col = def["range"]["start"]["character"].as_u64().unwrap() as usize;
    assert_eq!(
        (got_line, got_col),
        (exp_line, exp_col),
        "for `{token}` in `{line_needle}`: expected def at {expected_uri_suffix}:{exp_line}:{exp_col} (`{expected_ident}`), got {got_uri}:{got_line}:{got_col} (full: {def})"
    );
}

fn assert_def_module(
    srv: &LspServer,
    src_uri: &str,
    src: &str,
    line_needle: &str,
    token: &str,
    expected_uri_suffix: &str,
) {
    let (line, col) = find_pos(src, line_needle, token);
    let def = srv.definition(src_uri, line, col);
    assert!(
        !def.is_null(),
        "module definition returned null for `{token}` in `{line_needle}`"
    );
    let got_uri = def["uri"].as_str().unwrap();
    assert!(
        got_uri.ends_with(expected_uri_suffix),
        "for module `{token}` in `{line_needle}`: expected uri ending with `{expected_uri_suffix}`, got `{got_uri}`"
    );
    assert_eq!(def["range"]["start"]["line"], 0);
    assert_eq!(def["range"]["start"]["character"], 0);
}

fn check_semantic_tokens_valid(tokens: &Value, label: &str) {
    let data = tokens["data"].as_array().expect("semanticTokens.data must be array");
    assert_eq!(data.len() % 5, 0, "{label}: semantic token data length not multiple of 5");
    let mut prev_line: u64 = 0;
    let mut prev_start: u64 = 0;
    let mut prev_end: u64 = 0;
    for (idx, chunk) in data.chunks_exact(5).enumerate() {
        let dl = chunk[0].as_u64().unwrap();
        let ds = chunk[1].as_u64().unwrap();
        let len = chunk[2].as_u64().unwrap();
        let ty = chunk[3].as_u64().unwrap();
        assert!(len > 0, "{label}: token #{idx} has zero length");
        assert!(ty < 9, "{label}: token #{idx} has invalid type {ty}");
        let line = prev_line + dl;
        let start = if dl == 0 { prev_start + ds } else { ds };
        if idx > 0 && line == prev_line {
            assert!(
                start >= prev_end,
                "{label}: overlapping semantic tokens on line {line}: prev_end={prev_end}, start={start}"
            );
        }
        prev_line = line;
        prev_start = start;
        prev_end = start + len;
    }
}

fn check_doc_symbols_valid(syms: &Value, label: &str) {
    let arr = syms.as_array().expect("documentSymbol must be array");
    for s in arr {
        let name = s["name"].as_str().unwrap();
        assert!(!name.is_empty(), "{label}: empty document symbol name");
        let r = &s["range"];
        let sel = &s["selectionRange"];
        let rl = (r["start"]["line"].as_u64().unwrap(), r["start"]["character"].as_u64().unwrap());
        let re = (r["end"]["line"].as_u64().unwrap(), r["end"]["character"].as_u64().unwrap());
        let sl = (sel["start"]["line"].as_u64().unwrap(), sel["start"]["character"].as_u64().unwrap());
        let se = (sel["end"]["line"].as_u64().unwrap(), sel["end"]["character"].as_u64().unwrap());
        assert!(rl <= sl && se <= re, "{label}: `{name}` selectionRange {sel} not in range {r}");
        if let Some(children) = s.get("children") {
            check_doc_symbols_valid(children, label);
        }
    }
}

// ============================================================================
// 1. REAL PROJECT TORTURE TEST: `examples/nonlinear_fem/`
// ============================================================================

#[test]
fn nonlinear_fem_main_go_to_definition_every_cross_file_symbol() {
    let fem_dir = repo_root().join("examples/nonlinear_fem");
    let main_path = fem_dir.join("main.sci");
    let model_path = fem_dir.join("model.sci");
    let solver_path = fem_dir.join("solver.sci");
    let output_path = fem_dir.join("output.sci");
    let elements_path = fem_dir.join("elements/elements.sci");

    let main_src = std::fs::read_to_string(&main_path).unwrap();
    let model_src = std::fs::read_to_string(&model_path).unwrap();
    let solver_src = std::fs::read_to_string(&solver_path).unwrap();
    let output_src = std::fs::read_to_string(&output_path).unwrap();
    let elements_src = std::fs::read_to_string(&elements_path).unwrap();

    let mut srv = LspServer::default();
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "rootUri": path_to_uri(&fem_dir) }
    }));

    let main_uri = path_to_uri(&main_path);
    let notif = srv.update_doc(main_uri.clone(), main_src.clone());
    assert!(
        notif["params"]["diagnostics"].as_array().unwrap().is_empty(),
        "main.sci should have zero diagnostics, got: {notif}"
    );

    // 1. `use` statements: module path AND imported type names
    assert_def_module(&srv, &main_uri, &main_src, "elements.{ElementBehavior}", "elements", "elements/elements.sci");
    assert_def(&srv, &main_uri, &main_src, "use elements.elements.{ElementBehavior}", "ElementBehavior", "elements/elements.sci", &elements_src, "pub enum ElementBehavior", "ElementBehavior");
    assert_def_module(&srv, &main_uri, &main_src, "use model.{Model, Node, Element}", "model", "model.sci");
    assert_def(&srv, &main_uri, &main_src, "use model.{Model, Node, Element}", "Model", "model.sci", &model_src, "pub struct Model", "Model");
    assert_def(&srv, &main_uri, &main_src, "use model.{Model, Node, Element}", "Node", "model.sci", &model_src, "pub struct Node", "Node");
    assert_def(&srv, &main_uri, &main_src, "use model.{Model, Node, Element}", "Element", "model.sci", &model_src, "pub struct Element", "Element");
    assert_def_module(&srv, &main_uri, &main_src, "use solver.{Solver, SolverOptions}", "solver", "solver.sci");
    assert_def(&srv, &main_uri, &main_src, "use solver.{Solver, SolverOptions}", "Solver", "solver.sci", &solver_src, "pub struct Solver {", "Solver");
    assert_def(&srv, &main_uri, &main_src, "use solver.{Solver, SolverOptions}", "SolverOptions", "solver.sci", &solver_src, "pub struct SolverOptions", "SolverOptions");

    // 2. Enum + Enum Variant constructor across files
    assert_def(&srv, &main_uri, &main_src, "ElementBehavior.RectFlexBeam(", "ElementBehavior", "elements/elements.sci", &elements_src, "pub enum ElementBehavior", "ElementBehavior");
    assert_def(&srv, &main_uri, &main_src, "ElementBehavior.RectFlexBeam(", "RectFlexBeam", "elements/elements.sci", &elements_src, "RectFlexBeam(E: float", "RectFlexBeam");

    // 3. Static `impl` methods on imported structs (`Model.new`, `Node.new`, `Element.by_label`, `Solver.new`)
    assert_def(&srv, &main_uri, &main_src, "Model.new(", "Model", "model.sci", &model_src, "pub struct Model", "Model");
    assert_def(&srv, &main_uri, &main_src, "Model.new(", "new", "model.sci", &model_src, "pub fn new(nodes:", "new");
    assert_def(&srv, &main_uri, &main_src, "Node.new(0.0, 0.0", "Node", "model.sci", &model_src, "pub struct Node", "Node");
    assert_def(&srv, &main_uri, &main_src, "Node.new(0.0, 0.0", "new", "model.sci", &model_src, "    pub fn new(", "new");
    assert_def(&srv, &main_uri, &main_src, "Element.by_label(", "Element", "model.sci", &model_src, "pub struct Element", "Element");
    assert_def(&srv, &main_uri, &main_src, "Element.by_label(", "by_label", "model.sci", &model_src, "pub fn by_label(", "by_label");
    assert_def(&srv, &main_uri, &main_src, "Solver.new(m)", "Solver", "solver.sci", &solver_src, "pub struct Solver {", "Solver");
    assert_def(&srv, &main_uri, &main_src, "Solver.new(m)", "new", "solver.sci", &solver_src, "pub fn new(model: Model)", "new");

    // 4. Struct literal name AND every field name in `SolverOptions { ... }`
    assert_def(&srv, &main_uri, &main_src, "SolverOptions {", "SolverOptions", "solver.sci", &solver_src, "pub struct SolverOptions", "SolverOptions");
    assert_def(&srv, &main_uri, &main_src, "max_iterations: 15", "max_iterations", "solver.sci", &solver_src, "pub max_iterations: int", "max_iterations");
    assert_def(&srv, &main_uri, &main_src, "tolerance: 5.0e-7", "tolerance", "solver.sci", &solver_src, "pub tolerance: float", "tolerance");
    assert_def(&srv, &main_uri, &main_src, "load_steps: 10", "load_steps", "solver.sci", &solver_src, "pub load_steps: int", "load_steps");
    assert_def(&srv, &main_uri, &main_src, "silent: false", "silent", "solver.sci", &solver_src, "pub silent: bool", "silent");

    // 5. Instance `impl` methods on direct AND transitively imported structs & enums
    assert_def(&srv, &main_uri, &main_src, "fem.solve(options)", "solve", "solver.sci", &solver_src, "pub fn solve(self", "solve");
    assert_def(&srv, &main_uri, &main_src, "result.last_step()", "last_step", "output.sci", &output_src, "pub fn last_step(self)", "last_step");
    assert_def(&srv, &main_uri, &main_src, "final_step.get_node_by_label", "get_node_by_label", "output.sci", &output_src, "pub fn get_node_by_label(self", "get_node_by_label");
    assert_def(&srv, &main_uri, &main_src, "final_step.elements[0].get_stress_at", "elements", "output.sci", &output_src, "pub elements: Vec<ElementOutput", "elements");
    assert_def(&srv, &main_uri, &main_src, "final_step.elements[0].get_stress_at", "get_stress_at", "output.sci", &output_src, "pub fn get_stress_at(self", "get_stress_at");

    // 6. Fields & methods inside string interpolations `${...}`
    assert_def(&srv, &main_uri, &main_src, "${tip.x:.6f}", "x", "output.sci", &output_src, "pub x: float", "x");
    assert_def(&srv, &main_uri, &main_src, "${tip.y:.6f}", "y", "output.sci", &output_src, "pub y: float", "y");
    assert_def(&srv, &main_uri, &main_src, "${tip.rotation:.6f}", "rotation", "output.sci", &output_src, "pub rotation: float", "rotation");
    assert_def(&srv, &main_uri, &main_src, "${beam.mass(1.0):.3f}", "mass", "elements/elements.sci", &elements_src, "pub fn mass(self", "mass");
    assert_def(&srv, &main_uri, &main_src, "${final_step.iterations}", "iterations", "output.sci", &output_src, "pub iterations: int", "iterations");

    // 7. Document symbols in main.sci must ONLY contain `main`, NOT imported structs/enums!
    let dsyms = srv.document_symbols(&main_uri);
    check_doc_symbols_valid(&dsyms, "nonlinear_fem/main.sci");
    let top_names: Vec<&str> = dsyms
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert_eq!(top_names, vec!["main"], "main.sci outline leaked imported symbols: {top_names:?}");
}

#[test]
fn nonlinear_fem_internal_files_same_file_and_cross_file_navigation() {
    let fem_dir = repo_root().join("examples/nonlinear_fem");
    let model_path = fem_dir.join("model.sci");
    let solver_path = fem_dir.join("solver.sci");
    let output_path = fem_dir.join("output.sci");
    let elements_path = fem_dir.join("elements/elements.sci");
    let beam_path = fem_dir.join("elements/beam_elements.sci");
    let truss_path = fem_dir.join("elements/truss_elements.sci");
    let util_path = fem_dir.join("elements/util.sci");

    let model_src = std::fs::read_to_string(&model_path).unwrap();
    let solver_src = std::fs::read_to_string(&solver_path).unwrap();
    let output_src = std::fs::read_to_string(&output_path).unwrap();
    let elements_src = std::fs::read_to_string(&elements_path).unwrap();
    let beam_src = std::fs::read_to_string(&beam_path).unwrap();
    let truss_src = std::fs::read_to_string(&truss_path).unwrap();
    let util_src = std::fs::read_to_string(&util_path).unwrap();

    let mut srv = LspServer::default();
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "rootUri": path_to_uri(&fem_dir) }
    }));

    // --- model.sci ---
    let model_uri = path_to_uri(&model_path);
    srv.update_doc(model_uri.clone(), model_src.clone());
    // `-> Self` in impl Node, impl Element, impl Model
    assert_def(&srv, &model_uri, &model_src, "    ) -> Self {", "Self", "model.sci", &model_src, "pub struct Node", "Node");
    assert_def(&srv, &model_uri, &model_src, "pub fn new(nodes: Vec<Node, ?>, elements: Vec<Element, ?>) -> Self", "Self", "model.sci", &model_src, "pub struct Model", "Model");
    // Same-file struct literal + field name
    assert_def(&srv, &model_uri, &model_src, "Node {", "Node", "model.sci", &model_src, "pub struct Node", "Node");
    assert_def(&srv, &model_uri, &model_src, "fix_x: fix_pos || fix_x", "fix_x", "model.sci", &model_src, "pub fix_x: bool", "fix_x");
    // Same-file method call `self.resolve_node_index(...)`
    assert_def(&srv, &model_uri, &model_src, "self.resolve_node_index(NodeRef.Label(label))", "resolve_node_index", "model.sci", &model_src, "pub fn resolve_node_index(self", "resolve_node_index");
    // Document symbols of model.sci include structs AND their fields + impl methods as children!
    let m_syms = srv.document_symbols(&model_uri);
    check_doc_symbols_valid(&m_syms, "model.sci");
    let model_sym = m_syms.as_array().unwrap().iter().find(|s| s["name"] == "Model").unwrap();
    let model_children: Vec<&str> = model_sym["children"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    for expected in ["nodes", "elements", "new", "resolve_node_index", "get_node_by_index", "get_node_by_label"] {
        assert!(model_children.contains(&expected), "Model outline missing `{expected}`: {model_children:?}");
    }

    // --- solver.sci ---
    let solver_uri = path_to_uri(&solver_path);
    srv.update_doc(solver_uri.clone(), solver_src.clone());
    // Private same-file methods (`get_full_sigma`, `get_full_x`, `assemble_step_output`, `solve_step`)
    assert_def(&srv, &solver_uri, &solver_src, "self.get_full_sigma(sigma_p, sigma_f)", "get_full_sigma", "solver.sci", &solver_src, "fn get_full_sigma(self", "get_full_sigma");
    assert_def(&srv, &solver_uri, &solver_src, "self.get_full_x(x_f)", "get_full_x", "solver.sci", &solver_src, "fn get_full_x(self", "get_full_x");
    assert_def(&srv, &solver_uri, &solver_src, "self.solve_step(p, mu, options)", "solve_step", "solver.sci", &solver_src, "fn solve_step(", "solve_step");
    // Static method inside default parameter value!
    assert_def(&srv, &solver_uri, &solver_src, "options: SolverOptions = SolverOptions.default()", "default", "solver.sci", &solver_src, "pub fn default() -> Self", "default");
    // Enum method call on indexed Vec element `self.element_behaviors[e].element_D_matrices`
    assert_def(&srv, &solver_uri, &solver_src, "self.element_behaviors[e].element_D_matrices(", "element_D_matrices", "elements/elements.sci", &elements_src, "pub fn element_D_matrices(", "element_D_matrices");

    // --- elements/beam_elements.sci -> elements/util.sci ---
    let beam_uri = path_to_uri(&beam_path);
    srv.update_doc(beam_uri.clone(), beam_src.clone());
    assert_def(&srv, &beam_uri, &beam_src, "util.wrap_angle(phi_q - phi_p)", "wrap_angle", "elements/util.sci", &util_src, "pub fn wrap_angle(", "wrap_angle");
    assert_def(&srv, &beam_uri, &beam_src, "util.solve_cubic_real_roots(c3, 0.0, c1, c0)", "solve_cubic_real_roots", "elements/util.sci", &util_src, "pub fn solve_cubic_real_roots(", "solve_cubic_real_roots");

    // --- elements/elements.sci ---
    let elements_uri = path_to_uri(&elements_path);
    srv.update_doc(elements_uri.clone(), elements_src.clone());
    // Unqualified match arm or-patterns -> enum variants
    assert_def(&srv, &elements_uri, &elements_src, "RigidBeam | RectRigidBeam(..) | RectFlexBeam(..) => true", "RigidBeam", "elements/elements.sci", &elements_src, "    RigidBeam", "RigidBeam");
    assert_def(&srv, &elements_uri, &elements_src, "RigidBeam | RectRigidBeam(..) | RectFlexBeam(..) => true", "RectFlexBeam", "elements/elements.sci", &elements_src, "RectFlexBeam(E: float", "RectFlexBeam");
    // Same-file enum method `self.is_beam()`
    assert_def(&srv, &elements_uri, &elements_src, "!self.is_beam()", "is_beam", "elements/elements.sci", &elements_src, "pub fn is_beam(self)", "is_beam");
    // Sibling module calls (`beam_elements`, `truss_elements`)
    assert_def_module(&srv, &elements_uri, &elements_src, "use beam_elements", "beam_elements", "elements/beam_elements.sci");
    assert_def(&srv, &elements_uri, &elements_src, "beam_elements.rect_flex_beam_stiffness_matrix(", "rect_flex_beam_stiffness_matrix", "elements/beam_elements.sci", &beam_src, "pub fn rect_flex_beam_stiffness_matrix(", "rect_flex_beam_stiffness_matrix");
    assert_def(&srv, &elements_uri, &elements_src, "truss_elements.flex_truss_stiffness_matrix(", "flex_truss_stiffness_matrix", "elements/truss_elements.sci", &truss_src, "pub fn flex_truss_stiffness_matrix(", "flex_truss_stiffness_matrix");
    // Enum outline has BOTH variants AND methods!
    let e_syms = srv.document_symbols(&elements_uri);
    check_doc_symbols_valid(&e_syms, "elements.sci");
    let beh_sym = e_syms.as_array().unwrap().iter().find(|s| s["name"] == "ElementBehavior").unwrap();
    let beh_children: Vec<&str> = beh_sym["children"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert!(beh_children.contains(&"RectFlexBeam") && beh_children.contains(&"mass"), "got {beh_children:?}");

    // --- output.sci ---
    let output_uri = path_to_uri(&output_path);
    srv.update_doc(output_uri.clone(), output_src.clone());
    // Qualified match arm patterns `ElementSection.RectBeam(width, height)` & `ElementSection.NoSection`
    assert_def(&srv, &output_uri, &output_src, "ElementSection.RectBeam(width, height) => beam_elements.rect_beam_stress_at", "ElementSection", "elements/elements.sci", &elements_src, "pub enum ElementSection", "ElementSection");
    assert_def(&srv, &output_uri, &output_src, "ElementSection.RectBeam(width, height) => beam_elements.rect_beam_stress_at", "RectBeam", "elements/elements.sci", &elements_src, "RectBeam(width: float", "RectBeam");
    assert_def(&srv, &output_uri, &output_src, "ElementSection.NoSection => panic(", "NoSection", "elements/elements.sci", &elements_src, "    NoSection", "NoSection");
    assert_def(&srv, &output_uri, &output_src, "beam_elements.rect_beam_stress_at(", "rect_beam_stress_at", "elements/beam_elements.sci", &beam_src, "pub fn rect_beam_stress_at(", "rect_beam_stress_at");
}

// ============================================================================
// 2. REAL PACKAGES (`counter`, `kalman`, `thermo`): `extern type`, `extern fn`, `pub const`
// ============================================================================

#[test]
fn real_packages_counter_kalman_thermo_cross_file_definition_and_hover() {
    let root = repo_root();
    let mut srv = LspServer::default();
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "rootUri": path_to_uri(&root.join("examples/packages")) }
    }));

    // 1. counter/demo.sci -> counter/counter.sci
    let c_demo_p = root.join("examples/packages/counter/demo.sci");
    let c_pkg_p = root.join("examples/packages/counter/counter.sci");
    let c_demo = std::fs::read_to_string(&c_demo_p).unwrap();
    let c_pkg = std::fs::read_to_string(&c_pkg_p).unwrap();
    let c_demo_uri = path_to_uri(&c_demo_p);
    let c_pkg_uri = path_to_uri(&c_pkg_p);
    srv.update_doc(c_demo_uri.clone(), c_demo.clone());
    srv.update_doc(c_pkg_uri.clone(), c_pkg.clone());

    assert_def_module(&srv, &c_demo_uri, &c_demo, "use counter", "counter", "counter.sci");
    assert_def(&srv, &c_demo_uri, &c_demo, "let c: counter.Counter", "Counter", "counter.sci", &c_pkg, "pub extern type Counter", "Counter");
    assert_def(&srv, &c_demo_uri, &c_demo, "counter.Counter.new(", "Counter", "counter.sci", &c_pkg, "pub extern type Counter", "Counter");
    assert_def(&srv, &c_demo_uri, &c_demo, "counter.Counter.new(", "new", "counter.sci", &c_pkg, "pub fn new(start: int = 0)", "new");
    assert_def(&srv, &c_demo_uri, &c_demo, "${c.value}", "value", "counter.sci", &c_pkg, "pub value: int", "value");
    assert_def(&srv, &c_demo_uri, &c_demo, "c.increment()", "increment", "counter.sci", &c_pkg, "pub fn increment(self", "increment");
    assert_def(&srv, &c_demo_uri, &c_demo, "c.reset()", "reset", "counter.sci", &c_pkg, "pub fn reset(self)", "reset");
    // Same-file `extern "C" fn` and `Self` inside counter.sci
    assert_def(&srv, &c_pkg_uri, &c_pkg, "counter_new(start)", "counter_new", "counter.sci", &c_pkg, "extern \"C\" fn counter_new(", "counter_new");
    assert_def(&srv, &c_pkg_uri, &c_pkg, "pub fn new(start: int = 0) -> Self", "Self", "counter.sci", &c_pkg, "pub extern type Counter", "Counter");

    // 2. kalman/demo.sci -> kalman/kalman.sci
    let k_demo_p = root.join("examples/packages/kalman/demo.sci");
    let k_pkg_p = root.join("examples/packages/kalman/kalman.sci");
    let k_demo = std::fs::read_to_string(&k_demo_p).unwrap();
    let k_pkg = std::fs::read_to_string(&k_pkg_p).unwrap();
    let k_demo_uri = path_to_uri(&k_demo_p);
    srv.update_doc(k_demo_uri.clone(), k_demo.clone());

    assert_def_module(&srv, &k_demo_uri, &k_demo, "use kalman", "kalman", "kalman.sci");
    assert_def(&srv, &k_demo_uri, &k_demo, "kalman.KalmanFilter =", "KalmanFilter", "kalman.sci", &k_pkg, "pub extern type KalmanFilter", "KalmanFilter");
    assert_def(&srv, &k_demo_uri, &k_demo, "= kalman.new(", "new", "kalman.sci", &k_pkg, "pub fn new(", "new");
    assert_def(&srv, &k_demo_uri, &k_demo, "kalman.DEFAULT_PROCESS_NOISE", "DEFAULT_PROCESS_NOISE", "kalman.sci", &k_pkg, "pub const DEFAULT_PROCESS_NOISE", "DEFAULT_PROCESS_NOISE");
    assert_def(&srv, &k_demo_uri, &k_demo, "kf.step(dt, z)", "step", "kalman.sci", &k_pkg, "pub fn step(", "step");
    assert_def(&srv, &k_demo_uri, &k_demo, "kf.position -", "position", "kalman.sci", &k_pkg, "pub position:", "position");
    assert_def(&srv, &k_demo_uri, &k_demo, "kf.std_dev()", "std_dev", "kalman.sci", &k_pkg, "pub fn std_dev(", "std_dev");
    assert_def(&srv, &k_demo_uri, &k_demo, "kalman.normalized_innovation_sq(", "normalized_innovation_sq", "kalman.sci", &k_pkg, "pub fn normalized_innovation_sq(", "normalized_innovation_sq");

    // 3. Embedded stdlib (`use std.rng`): definition must return Null, NEVER current file 0:0!
    let (rng_line, rng_col) = find_pos(&k_demo, "rng.new(seed: 42)", "new");
    assert_eq!(
        srv.definition(&k_demo_uri, rng_line, rng_col),
        Value::Null,
        "embedded stdlib symbol must return Null for definition, not bogus local 0:0"
    );

    // 4. thermo/thermo_test.sci -> thermo/thermo.sci
    let t_test_p = root.join("examples/packages/thermo/thermo_test.sci");
    let t_pkg_p = root.join("examples/packages/thermo/thermo.sci");
    let t_test = std::fs::read_to_string(&t_test_p).unwrap();
    let t_pkg = std::fs::read_to_string(&t_pkg_p).unwrap();
    let t_test_uri = path_to_uri(&t_test_p);
    srv.update_doc(t_test_uri.clone(), t_test.clone());
    assert_def(&srv, &t_test_uri, &t_test, "thermo.ideal_gas_density(", "ideal_gas_density", "thermo.sci", &t_pkg, "pub fn ideal_gas_density(", "ideal_gas_density");
}

// ============================================================================
// 3. EVERY IMPORT FORM, ALIASES, TYPE ALIASES, METHODS, STRUCTS, ENUMS, CLOSURES,
//    PIPES, BROADCAST, AD, CONST-GENERIC DIMS, SET-BUILDERS, TUPLES
// ============================================================================

#[test]
fn exhaustive_language_constructs_go_to_definition_and_hover() {
    let mut srv = LspServer::default();
    let lib_uri = "file:///virtual_proj/mylib.sci";
    let app_uri = "file:///virtual_proj/app.sci";

    let lib_src = concat!(
        "// Math and geometry library.\n",
        "/// Default scale factor.\n",
        "pub const SCALE: float = 2.0\n",
        "/// 2D point alias.\n",
        "pub type Scalar = float\n",
        "/// A 2D vector struct.\n",
        "pub struct Vec2 {\n",
        "    /// Horizontal coordinate.\n",
        "    pub x: Scalar\n",
        "    pub y: Scalar\n",
        "}\n",
        "impl Vec2 {\n",
        "    /// Construct a Vec2.\n",
        "    pub fn new(x: Scalar, y: Scalar) -> Self {\n",
        "        Vec2 { x: x, y: y }\n",
        "    }\n",
        "    /// Squared length.\n",
        "    pub fn norm_sq(self) -> Scalar {\n",
        "        self.x * self.x + self.y * self.y\n",
        "    }\n",
        "}\n",
        "/// Shape enum.\n",
        "pub enum Shape {\n",
        "    /// Degenerate point.\n",
        "    Point\n",
        "    /// Circle with radius.\n",
        "    Circle(r: Scalar)\n",
        "}\n",
        "impl Shape {\n",
        "    /// Approximate area.\n",
        "    pub fn area(self) -> Scalar {\n",
        "        match self {\n",
        "            Point => 0.0\n",
        "            Circle(r) => PI * r * r\n",
        "        }\n",
        "    }\n",
        "}\n",
        "/// Doubles a float.\n",
        "pub fn double_it(v: Scalar) -> Scalar = v * SCALE\n",
    );

    let app_src = concat!(
        "use std.ad\n",
        "use mylib as ml\n",
        "use mylib.{Vec2, Shape, SCALE, Scalar, double_it}\n",
        "use mylib.double_it as dbl\n",
        "use mylib.Vec2 as Pt\n",
        "const N: int = 3\n",
        "struct Other { x: float }\n",
        "impl Other {\n",
        "    fn new(v: float) -> Self { Other { x: v } }\n",
        "}\n",
        "fn sq(x: float) -> float = x * x\n",
        "fn pair() -> (float, float) = (1.0, 2.0)\n",
        "fn main() {\n",
        "    let a: Scalar = SCALE\n",
        "    let b = double_it(a)\n",
        "    let c = dbl(b)\n",
        "    let v1: Pt = Pt.new(1.0, 2.0)\n",
        "    let v2 = ml.Vec2.new(3.0, 4.0)\n",
        "    let v3 = ml.Vec2 { x: 5.0, y: 6.0 }\n",
        "    let o = Other.new(7.0)\n",
        "    let n1 = v1.norm_sq()\n",
        "    let s1 = Shape.Point\n",
        "    let s2 = ml.Shape.Circle(r: 2.0)\n",
        "    let ar = s2.area()\n",
        "    let (p1, p2) = pair()\n",
        "    let piped = p1 |> sq |> double_it\n",
        "    let vec_n: Vec<float, N> = [1.0, 2.0, 3.0]\n",
        "    let sqs = sq.(vec_n)\n",
        "    let d = ad.deriv(sq, 3.0)\n",
        "    let f = |t: float| t + p2\n",
        "    let fc = f(1.0)\n",
        "    let sb = [for k in 0..N if k > 0 { sq(k as float) }]\n",
        "    for idx in 0..N {\n",
        "        let _ = sqs[idx]\n",
        "    }\n",
        "    print(\"${c} ${v2.x} ${v3.y} ${o.x} ${n1} ${s1.area()} ${ar} ${piped} ${d} ${fc} ${sb.len()}\")\n",
        "}\n",
    );

    srv.update_doc(lib_uri.into(), lib_src.into());
    let notif = srv.update_doc(app_uri.into(), app_src.into());
    assert!(
        notif["params"]["diagnostics"].as_array().unwrap().is_empty(),
        "app.sci should have zero diagnostics, got: {notif}"
    );

    // Aliased module import `use mylib as ml`
    assert_def_module(&srv, app_uri, app_src, "use mylib as ml", "mylib", "mylib.sci");
    assert_def_module(&srv, app_uri, app_src, "use mylib as ml", "ml", "mylib.sci");
    // Braced imports including type alias, const, fn, struct, enum
    assert_def(&srv, app_uri, app_src, "use mylib.{Vec2", "Vec2", "mylib.sci", lib_src, "pub struct Vec2", "Vec2");
    assert_def(&srv, app_uri, app_src, "use mylib.{Vec2, Shape", "Shape", "mylib.sci", lib_src, "pub enum Shape", "Shape");
    assert_def(&srv, app_uri, app_src, "SCALE, Scalar", "SCALE", "mylib.sci", lib_src, "pub const SCALE", "SCALE");
    assert_def(&srv, app_uri, app_src, "SCALE, Scalar", "Scalar", "mylib.sci", lib_src, "pub type Scalar", "Scalar");
    assert_def(&srv, app_uri, app_src, "Scalar, double_it}", "double_it", "mylib.sci", lib_src, "pub fn double_it(", "double_it");
    // Single-item aliased imports
    assert_def(&srv, app_uri, app_src, "use mylib.double_it as dbl", "double_it", "mylib.sci", lib_src, "pub fn double_it(", "double_it");
    assert_def(&srv, app_uri, app_src, "use mylib.double_it as dbl", "dbl", "mylib.sci", lib_src, "pub fn double_it(", "double_it");
    assert_def(&srv, app_uri, app_src, "let c = dbl(b)", "dbl", "mylib.sci", lib_src, "pub fn double_it(", "double_it");
    assert_def(&srv, app_uri, app_src, "let v1: Pt = Pt.new", "Pt", "mylib.sci", lib_src, "pub struct Vec2", "Vec2");
    assert_def(&srv, app_uri, app_src, "Pt.new(1.0, 2.0)", "new", "mylib.sci", lib_src, "pub fn new(x: Scalar", "new");
    // Module-qualified static method, struct literal, enum variant
    assert_def_module(&srv, app_uri, app_src, "ml.Vec2.new(3.0", "ml", "mylib.sci");
    assert_def(&srv, app_uri, app_src, "ml.Vec2.new(3.0", "Vec2", "mylib.sci", lib_src, "pub struct Vec2", "Vec2");
    assert_def(&srv, app_uri, app_src, "ml.Vec2.new(3.0", "new", "mylib.sci", lib_src, "pub fn new(x: Scalar", "new");
    assert_def(&srv, app_uri, app_src, "ml.Vec2 { x: 5.0", "Vec2", "mylib.sci", lib_src, "pub struct Vec2", "Vec2");
    assert_def(&srv, app_uri, app_src, "ml.Vec2 { x: 5.0", "x", "mylib.sci", lib_src, "pub x: Scalar", "x");
    assert_def(&srv, app_uri, app_src, "ml.Shape.Circle(r: 2.0)", "Shape", "mylib.sci", lib_src, "pub enum Shape", "Shape");
    assert_def(&srv, app_uri, app_src, "ml.Shape.Circle(r: 2.0)", "Circle", "mylib.sci", lib_src, "Circle(r: Scalar)", "Circle");
    // Same-name method disambiguation: `Other.new` MUST jump to `Other.new`, NOT `Vec2.new`!
    assert_def(&srv, app_uri, app_src, "Other.new(7.0)", "new", "app.sci", app_src, "fn new(v: float)", "new");
    // Imported bare const, type alias, bare fn
    assert_def(&srv, app_uri, app_src, "let a: Scalar = SCALE", "Scalar", "mylib.sci", lib_src, "pub type Scalar", "Scalar");
    assert_def(&srv, app_uri, app_src, "let a: Scalar = SCALE", "SCALE", "mylib.sci", lib_src, "pub const SCALE", "SCALE");
    assert_def(&srv, app_uri, app_src, "let b = double_it(a)", "double_it", "mylib.sci", lib_src, "pub fn double_it(", "double_it");
    // Tuple destructuring, pipe operator, const generic dim `N`, broadcast `sq.(vec_n)`, `ad.deriv(sq, 3.0)`
    assert_def(&srv, app_uri, app_src, "let piped = p1 |> sq |> double_it", "p1", "app.sci", app_src, "let (p1, p2) = pair()", "p1");
    assert_def(&srv, app_uri, app_src, "let piped = p1 |> sq |> double_it", "sq", "app.sci", app_src, "fn sq(x: float)", "sq");
    assert_def(&srv, app_uri, app_src, "let piped = p1 |> sq |> double_it", "double_it", "mylib.sci", lib_src, "pub fn double_it(", "double_it");
    assert_def(&srv, app_uri, app_src, "Vec<float, N>", "N", "app.sci", app_src, "const N: int = 3", "N");
    assert_def(&srv, app_uri, app_src, "= sq.(vec_n)", "sq", "app.sci", app_src, "fn sq(x: float)", "sq");
    assert_def(&srv, app_uri, app_src, "ad.deriv(sq, 3.0)", "sq", "app.sci", app_src, "fn sq(x: float)", "sq");
    // Closure parameter, captured variable, closure call
    assert_def(&srv, app_uri, app_src, "|t: float| t + p2", "p2", "app.sci", app_src, "let (p1, p2) = pair()", "p2");
    assert_def(&srv, app_uri, app_src, "= f(1.0)", "f", "app.sci", app_src, "let f = |t: float|", "f");
    // Brace comprehension & for-loop variable
    assert_def(&srv, app_uri, app_src, "[for k in 0..N if k > 0 { sq(k as float) }]", "sq", "app.sci", app_src, "fn sq(x: float)", "sq");
    assert_def(&srv, app_uri, app_src, "[for k in 0..N if k > 0 { sq(k as float) }]", "N", "app.sci", app_src, "const N: int = 3", "N");
    assert_def(&srv, app_uri, app_src, "sq(k as float)", "k", "app.sci", app_src, "for k in 0..N", "k");
    assert_def(&srv, app_uri, app_src, "sqs[idx]", "idx", "app.sci", app_src, "for idx in 0..N", "idx");

    // Hover checks on imported bare fn, imported const, method, enum variant, struct literal, `use` item
    let (hl, hc) = find_pos(app_src, "let b = double_it(a)", "double_it");
    let h_dbl = srv.hover(app_uri, hl, hc);
    let md_dbl = h_dbl["contents"]["value"].as_str().unwrap();
    assert!(md_dbl.contains("fn mylib.double_it") && md_dbl.contains("Doubles a float."), "got {md_dbl}");

    let (hl, hc) = find_pos(app_src, "let a: Scalar = SCALE", "SCALE");
    let h_sc = srv.hover(app_uri, hl, hc);
    let md_sc = h_sc["contents"]["value"].as_str().unwrap();
    assert!(md_sc.contains("const mylib.SCALE") && md_sc.contains("Default scale factor."), "got {md_sc}");

    let (hl, hc) = find_pos(app_src, "ml.Shape.Circle(r: 2.0)", "Circle");
    let h_cir = srv.hover(app_uri, hl, hc);
    let md_cir = h_cir["contents"]["value"].as_str().unwrap();
    assert!(md_cir.contains("Shape.Circle(r: float)") && md_cir.contains("Circle with radius."), "got {md_cir}");

    let (hl, hc) = find_pos(app_src, "use mylib.{Vec2, Shape", "Vec2");
    let h_use_vec = srv.hover(app_uri, hl, hc);
    let md_uv = h_use_vec["contents"]["value"].as_str().unwrap();
    assert!(md_uv.contains("struct Vec2") && md_uv.contains("2D vector struct"), "got {md_uv}");

    // Hover on method definition itself in mylib.sci!
    let (hl, hc) = find_pos(lib_src, "pub fn norm_sq(self)", "norm_sq");
    let h_mdef = srv.hover(lib_uri, hl, hc);
    let md_mdef = h_mdef["contents"]["value"].as_str().unwrap();
    assert!(md_mdef.contains("fn Vec2.norm_sq()") && md_mdef.contains("Squared length."), "got {md_mdef}");
}

// ============================================================================
// 4. CROSS-FILE REFERENCES, RENAME, & PREPARE-RENAME SAFETY
// ============================================================================

#[test]
fn cross_file_references_and_rename_with_strict_isolation_and_self_safety() {
    let mut srv = LspServer::default();
    let geom_uri = "file:///ws_ref/geom.sci";
    let user_uri = "file:///ws_ref/user.sci";
    let other_uri = "file:///ws_ref/other.sci";

    let geom_src = concat!(
        "pub struct Point {\n",
        "    pub x: float\n",
        "    pub y: float\n",
        "}\n",
        "impl Point {\n",
        "    pub fn origin() -> Self {\n",
        "        Point { x: 0.0, y: 0.0 }\n",
        "    }\n",
        "    pub fn sum(self) -> float {\n",
        "        self.x + self.y\n",
        "    }\n",
        "}\n",
    );
    let user_src = concat!(
        "use geom.{Point}\n",
        "use geom.Point as P\n",
        "fn main() {\n",
        "    let a = Point.origin()\n",
        "    let b = Point { x: 1.0, y: 2.0 }\n",
        "    let c: P = P.origin()\n",
        "    let s = a.sum() + b.x + c.x\n",
        "}\n",
    );
    // Completely unrelated file with its own `struct Point { x: int }` and `fn sum()`
    let other_src = concat!(
        "struct Point { x: int }\n",
        "impl Point {\n",
        "    fn sum(self) -> int { self.x }\n",
        "}\n",
        "fn main() {\n",
        "    let p = Point { x: 1 }\n",
        "    let _ = p.sum()\n",
        "}\n",
    );

    srv.update_doc(geom_uri.into(), geom_src.into());
    srv.update_doc(user_uri.into(), user_src.into());
    srv.update_doc(other_uri.into(), other_src.into());

    // 1. Cross-file Find References on `Point.x` from `user.sci` (`b.x`)
    let (l, c) = find_pos(user_src, "a.sum() + b.x", "x");
    let x_refs = srv.references(user_uri, l, c, true);
    let x_arr = x_refs.as_array().unwrap();
    // geom.sci: decl `pub x`, literal `x: 0.0`, read `self.x` (3)
    // user.sci: literal `x: 1.0`, read `b.x`, read `c.x` (3)
    // other.sci: ZERO!
    assert!(x_arr.iter().all(|r| r["uri"] != other_uri), "leaked into unrelated file: {x_refs}");
    let geom_x_count = x_arr.iter().filter(|r| r["uri"] == geom_uri).count();
    let user_x_count = x_arr.iter().filter(|r| r["uri"] == user_uri).count();
    assert_eq!(geom_x_count, 3, "expected 3 refs to Point.x in geom.sci, got {x_refs}");
    assert_eq!(user_x_count, 3, "expected 3 refs to Point.x in user.sci, got {x_refs}");

    // 2. Cross-file Find References on method `Point.sum`
    let (l, c) = find_pos(geom_src, "pub fn sum(self)", "sum");
    let sum_refs = srv.references(geom_uri, l, c, true);
    let sum_arr = sum_refs.as_array().unwrap();
    assert_eq!(sum_arr.len(), 2, "expected decl in geom.sci + call in user.sci, got {sum_refs}");
    assert!(sum_arr.iter().all(|r| r["uri"] != other_uri), "method refs leaked to other.sci!");

    // 3. Cross-file Rename on `Point` -> `Vertex`:
    //    MUST update geom.sci + user.sci, MUST NOT overwrite `Self` or alias `P`, MUST NOT touch other.sci!
    let (l, c) = find_pos(geom_src, "pub struct Point", "Point");
    let ren = srv.rename(geom_uri, l, c, "Vertex").expect("rename Point should succeed");
    let changes = ren["changes"].as_object().unwrap();
    assert!(changes.contains_key(geom_uri), "missing geom.sci edits");
    assert!(changes.contains_key(user_uri), "missing user.sci edits");
    assert!(!changes.contains_key(other_uri), "MUST NOT touch other.sci!");

    // Verify `Self` in geom.sci (`pub fn origin() -> Self`) was NOT touched
    let geom_edits = changes[geom_uri].as_array().unwrap();
    assert!(
        geom_edits.iter().all(|e| e["range"]["start"]["line"] != 5),
        "rename corrupted `Self` on line 5! edits={geom_edits:?}"
    );
    // Verify alias `P` on line 5 of user.sci (`let c: P = P.origin()`) was NOT touched
    let user_edits = changes[user_uri].as_array().unwrap();
    assert!(
        user_edits.iter().all(|e| e["range"]["start"]["line"] != 5),
        "rename corrupted local alias `P` on line 5! edits={user_edits:?}"
    );
    // `Point` in `use geom.{Point}`, `use geom.Point as P`, `Point.origin()`, `Point { ... }` (4 edits in user.sci)
    assert_eq!(user_edits.len(), 4, "expected 4 `Point` edits in user.sci, got {user_edits:?}");

    // 4. `prepareRename` safety checks
    // Cannot rename `Self`
    let (sl, sc) = find_pos(geom_src, "pub fn origin() -> Self", "Self");
    assert_eq!(srv.prepare_rename(geom_uri, sl, sc), Value::Null);
    assert!(srv.rename(geom_uri, sl, sc, "Foo").is_err());
    // Cannot rename module `geom`
    let (ml, mc) = find_pos(user_src, "use geom.{Point}", "geom");
    assert_eq!(srv.prepare_rename(user_uri, ml, mc), Value::Null);
    assert!(srv.rename(user_uri, ml, mc, "foo").is_err());
    // Cannot rename local alias `P` directly via Point symbol
    let (pl, pc) = find_pos(user_src, "let c: P = P.origin()", "P");
    assert_eq!(srv.prepare_rename(user_uri, pl, pc), Value::Null);
    // CAN rename `Point.x` from struct literal field `x: 1.0`!
    let (fl, fc) = find_pos(user_src, "Point { x: 1.0", "x");
    let prep_x = srv.prepare_rename(user_uri, fl, fc);
    assert_eq!(prep_x["placeholder"], "x");
    let ren_x = srv.rename(user_uri, fl, fc, "px").unwrap();
    assert_eq!(ren_x["changes"][geom_uri].as_array().unwrap().len(), 3);
    assert_eq!(ren_x["changes"][user_uri].as_array().unwrap().len(), 3);
}

// ============================================================================
// 5. SIGNATURE HELP, COMPLETIONS (`self.`, `Enum.`, `Struct {`, STATIC METHODS),
//    CROSS-FILE CALL HIERARCHY, & DOCUMENT HIGHLIGHTS
// ============================================================================

#[test]
fn signature_help_static_methods_enum_variants_imported_fns_and_named_args() {
    let mut srv = LspServer::default();
    let lib_uri = "file:///sig_proj/lib.sci";
    let app_uri = "file:///sig_proj/app.sci";

    let lib_src = concat!(
        "pub struct Config {\n",
        "    pub a: int\n",
        "    pub b: float\n",
        "    pub name: str\n",
        "}\n",
        "impl Config {\n",
        "    /// Builds a config.\n",
        "    pub fn build(a: int, b: float = 1.0, name: str = \"x\") -> Self {\n",
        "        Config { a: a, b: b, name: name }\n",
        "    }\n",
        "}\n",
        "pub enum Beam {\n",
        "    /// Rectangular beam.\n",
        "    Rect(E: float, width: float, height: float)\n",
        "}\n",
        "/// Standalone helper.\n",
        "pub fn compute(alpha: float, beta: float) -> float = alpha + beta\n",
    );
    let app_src = concat!(
        "use lib.{Config, Beam, compute}\n",
        "fn main() {\n",
        "    let c = Config.build(1, name: \"hi\")\n",
        "    let b = Beam.Rect(210.0, 0.02, 0.01)\n",
        "    let r = compute(1.0, 2.0)\n",
        "}\n",
    );
    srv.update_doc(lib_uri.into(), lib_src.into());
    srv.update_doc(app_uri.into(), app_src.into());

    // 1. Static method `Config.build(` with named argument `name: "hi"` -> activeParameter MUST be 2 (not 1!)
    let (l, c) = find_pos(app_src, "name: \"hi\"", "\"hi\"");
    let sig_static = srv.signature_help(app_uri, l, c);
    assert!(
        sig_static["signatures"][0]["label"].as_str().unwrap().contains("Config.build("),
        "static method sig help failed: {sig_static}"
    );
    assert_eq!(
        sig_static["activeParameter"], 2,
        "named arg `name:` should highlight param index 2, got: {sig_static}"
    );

    // 2. Enum variant constructor `Beam.Rect(210.0, 0.02, 0.01)` at `0.02` -> activeParameter == 1
    let (l, c) = find_pos(app_src, "Beam.Rect(210.0, 0.02", "0.02");
    let sig_var = srv.signature_help(app_uri, l, c);
    assert!(
        sig_var["signatures"][0]["label"].as_str().unwrap().contains("Beam.Rect(E: float, width: float, height: float)"),
        "enum variant sig help failed: {sig_var}"
    );
    assert_eq!(sig_var["activeParameter"], 1);

    // 3. Imported bare function `compute(1.0, 2.0)` at `2.0` -> activeParameter == 1
    let (l, c) = find_pos(app_src, "compute(1.0, 2.0)", "2.0");
    let sig_fn = srv.signature_help(app_uri, l, c);
    assert!(
        sig_fn["signatures"][0]["label"].as_str().unwrap().contains("fn compute(alpha: float, beta: float) -> float"),
        "imported bare fn sig help failed: {sig_fn}"
    );
    assert_eq!(sig_fn["activeParameter"], 1);
}

#[test]
fn completions_self_in_impl_enum_variants_struct_literals_and_method_scope_isolation() {
    let mut srv = LspServer::default();
    let uri = "file:///comp_rich.sci";
    let src = concat!(
        "struct A {\n",
        "    alpha: float\n",
        "    beta: int\n",
        "}\n",
        "impl A {\n",
        "    fn new(a_param: float) -> Self {\n",
        "        let a_local = a_param\n",
        "        A { alpha: a_local, beta: 1 }\n",
        "    }\n",
        "    fn compute(self) -> float {\n",
        "        self.\n",
        "    }\n",
        "}\n",
        "struct B {\n",
        "    gamma: str\n",
        "}\n",
        "impl B {\n",
        "    fn new(b_param: str) -> Self {\n",
        "        let _ = \n",
        "        B { gamma: b_param }\n",
        "    }\n",
        "}\n",
        "enum Mode {\n",
        "    Fast\n",
        "    Accurate(tol: float)\n",
        "}\n",
        "impl Mode {\n",
        "    fn is_fast(self) -> bool { true }\n",
        "}\n",
        "fn main() {\n",
        "    let _ = Mode.\n",
        "    let m = Mode.Fast\n",
        "    let _ = m.\n",
        "    let _ = A {\n",
        "        \n",
        "    }\n",
        "}\n",
    );
    srv.update_doc(uri.into(), src.into());

    let labels = |line: usize, col: usize| -> Vec<String> {
        srv.completions(uri, line, col)
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["label"].as_str().unwrap().to_string())
            .collect()
    };

    // 1. `self.` inside `impl A { fn compute(self) }` suggests `alpha`, `beta`, `compute` (and NOT `new` static method!)
    let self_lbls = labels(10, 13);
    assert!(
        self_lbls.contains(&"alpha".into())
            && self_lbls.contains(&"beta".into())
            && self_lbls.contains(&"compute".into()),
        "`self.` inside impl A failed: {self_lbls:?}"
    );
    assert!(!self_lbls.contains(&"new".into()), "static method should not appear on `self.`");

    // 2. Inside `impl B { fn new(b_param: str) }`: sees `b_param`, MUST NOT leak `a_param` or `a_local` from `A.new`!
    let b_new_lbls = labels(18, 16);
    assert!(b_new_lbls.contains(&"b_param".into()), "missing b_param: {b_new_lbls:?}");
    assert!(
        !b_new_lbls.contains(&"a_param".into()) && !b_new_lbls.contains(&"a_local".into()),
        "A.new locals leaked into B.new! {b_new_lbls:?}"
    );

    // 3. `Mode.` suggests enum variants `Fast` and `Accurate`!
    let mode_static = labels(30, 17);
    assert!(
        mode_static.contains(&"Fast".into()) && mode_static.contains(&"Accurate".into()),
        "`Mode.` missing enum variants: {mode_static:?}"
    );

    // 4. `m.` on enum instance suggests instance method `is_fast`!
    let mode_inst = labels(32, 14);
    assert!(mode_inst.contains(&"is_fast".into()), "`m.` missing enum method: {mode_inst:?}");

    // 5. Inside struct literal `A { ... }` suggests fields `alpha` and `beta`!
    let slit_lbls = labels(34, 8);
    assert!(
        slit_lbls.contains(&"alpha".into()) && slit_lbls.contains(&"beta".into()),
        "Struct literal `A {{` missing fields: {slit_lbls:?}"
    );
}

#[test]
fn cross_file_call_hierarchy_for_functions_and_impl_methods() {
    let mut srv = LspServer::default();
    let lib_uri = "file:///ch_ws/mathlib.sci";
    let app_uri = "file:///ch_ws/main.sci";

    let lib_src = concat!(
        "pub struct Calc { k: float }\n",
        "impl Calc {\n",
        "    pub fn new(k: float) -> Self { Calc { k: k } }\n",
        "    pub fn apply(self, x: float) -> float { helper(x * self.k) }\n",
        "}\n",
        "pub fn helper(v: float) -> float = v + 1.0\n",
    );
    let app_src = concat!(
        "use mathlib.{Calc, helper}\n",
        "fn main() {\n",
        "    let c = Calc.new(2.0)\n",
        "    let y = c.apply(3.0) + helper(1.0)\n",
        "}\n",
    );
    srv.update_doc(lib_uri.into(), lib_src.into());
    srv.update_doc(app_uri.into(), app_src.into());

    // Outgoing calls from `main` in main.sci include `Calc.new`, `Calc.apply`, `helper` pointing to mathlib.sci!
    let (l, c) = find_pos(app_src, "fn main()", "main");
    let main_item = &srv.prepare_call_hierarchy(app_uri, l, c)[0];
    let outgoing = srv.outgoing_calls(main_item);
    let out_arr = outgoing.as_array().unwrap();
    let out_names: Vec<&str> = out_arr.iter().map(|e| e["to"]["name"].as_str().unwrap()).collect();
    assert!(
        out_names.contains(&"new") && out_names.contains(&"apply") && out_names.contains(&"helper"),
        "expected outgoing calls to new/apply/helper, got {outgoing}"
    );
    assert!(out_arr.iter().all(|e| e["to"]["uri"] == lib_uri));

    // Incoming calls to `helper` in mathlib.sci include BOTH `Calc.apply` (same file) AND `main` (cross-file)!
    let (l, c) = find_pos(lib_src, "pub fn helper(", "helper");
    let helper_item = &srv.prepare_call_hierarchy(lib_uri, l, c)[0];
    let incoming = srv.incoming_calls(helper_item);
    let inc_names: Vec<&str> = incoming
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["from"]["name"].as_str().unwrap())
        .collect();
    assert!(
        inc_names.contains(&"apply") && inc_names.contains(&"main"),
        "expected incoming calls from `apply` and `main`, got {incoming}"
    );
}

// ============================================================================
// 6. LIVE UNSAVED EDITS, `didClose` DISK REVERT, `workspaceFolders`, & PARTIAL ERRORS
// ============================================================================

#[test]
fn live_unsaved_edits_shift_cross_file_definition_and_did_close_reverts_to_disk() {
    let tmp = std::env::temp_dir().join(format!("sciscript_lsp_live_def_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let pkg_path = tmp.join("shapes.sci");
    let app_path = tmp.join("app.sci");
    let pkg_disk = "pub struct Box { pub w: float }\nimpl Box {\n    pub fn area(self) -> float = self.w * self.w\n}\n";
    let app_disk = "use shapes.{Box}\nfn main() {\n    let b = Box { w: 2.0 }\n    let a = b.area()\n}\n";
    std::fs::write(&pkg_path, pkg_disk).unwrap();
    std::fs::write(&app_path, app_disk).unwrap();

    let pkg_uri = path_to_uri(&pkg_path);
    let app_uri = path_to_uri(&app_path);

    let mut srv = LspServer::default();
    // Test `workspaceFolders` initialization (modern LSP 3.17 clients)
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "workspaceFolders": [{ "uri": path_to_uri(&tmp), "name": "tmp" }]
        }
    }));

    // Open both files
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": { "textDocument": { "uri": pkg_uri, "text": pkg_disk } }
    }));
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": { "textDocument": { "uri": app_uri, "text": app_disk } }
    }));

    // Initially `Box.area` is on line 2
    let (al, ac) = find_pos(app_disk, "b.area()", "area");
    let def0 = srv.definition(&app_uri, al, ac);
    assert_eq!(def0["range"]["start"]["line"], 2);

    // Edit `shapes.sci` IN MEMORY ONLY (prepend 4 blank lines so `area` moves to line 6!)
    let pkg_edited = format!("\n\n\n\n{pkg_disk}");
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": pkg_uri },
            "contentChanges": [{ "text": pkg_edited }]
        }
    }));
    let def1 = srv.definition(&app_uri, al, ac);
    assert_eq!(
        def1["range"]["start"]["line"], 6,
        "Go-to-Definition should track live unsaved line shift! got: {def1}"
    );

    // Now close `shapes.sci` WITHOUT saving -> server must reload on-disk version and revert line back to 2!
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didClose",
        "params": { "textDocument": { "uri": pkg_uri } }
    }));
    let def2 = srv.definition(&app_uri, al, ac);
    assert_eq!(
        def2["range"]["start"]["line"], 2,
        "didClose should revert unsaved edits back to disk! got: {def2}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn go_to_definition_survives_errors_elsewhere_in_file_and_special_uri_paths() {
    let tmp = std::env::temp_dir().join(format!("sciscript lsp #test {}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let pkg_path = tmp.join("helper.sci");
    let app_path = tmp.join("main.sci");
    let pkg_src = "pub struct Item { pub v: int }\nimpl Item { pub fn get(self) -> int = self.v }\n";
    // Line 4 has a type error (`1.0 [m] + 2.0 [s]`), but lines 2-3 are valid!
    let app_src = concat!(
        "use helper.{Item}\n",
        "fn main() {\n",
        "    let it = Item { v: 42 }\n",
        "    let x = it.get()\n",
        "    let broken = 1.0 [m] + 2.0 [s]\n",
        "}\n",
    );
    std::fs::write(&pkg_path, pkg_src).unwrap();
    std::fs::write(&app_path, app_src).unwrap();

    let app_uri = path_to_uri(&app_path);
    assert!(app_uri.contains("%20") && app_uri.contains("%23"), "uri={app_uri}");

    let mut srv = LspServer::default();
    let notif = srv.update_doc(app_uri.clone(), app_src.into());
    // File has a diagnostic on line 4
    assert!(!notif["params"]["diagnostics"].as_array().unwrap().is_empty());

    // Go-to-def on `Item`, `v`, and `get` MUST STILL WORK despite the error on line 4 and spaces/`#` in path!
    assert_def(&srv, &app_uri, app_src, "Item { v: 42 }", "Item", "helper.sci", pkg_src, "pub struct Item", "Item");
    assert_def(&srv, &app_uri, app_src, "Item { v: 42 }", "v", "helper.sci", pkg_src, "pub v: int", "v");
    assert_def(&srv, &app_uri, app_src, "it.get()", "get", "helper.sci", pkg_src, "pub fn get(", "get");

    let _ = std::fs::remove_dir_all(&tmp);
}

// ============================================================================
// 7. ALL EXAMPLES IN REPOSITORY PASS LSP INVARIANTS (ZERO CRASHES / VALID TOKENS & OUTLINE)
// ============================================================================

#[test]
fn all_repository_examples_satisfy_lsp_invariants() {
    let examples_dir = repo_root().join("examples");
    let mut files = Vec::new();
    let mut stack = vec![examples_dir.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let p = entry.path();
            if p.is_dir() {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !matches!(name, "target" | "__pycache__") {
                    stack.push(p);
                }
            } else if p.extension().and_then(|e| e.to_str()) == Some("sci") {
                files.push(p);
            }
        }
    }
    assert!(files.len() >= 10, "expected >= 10 example .sci files, found {}", files.len());

    let mut srv = LspServer::default();
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "rootUri": path_to_uri(&examples_dir) }
    }));

    for path in &files {
        let label = path.strip_prefix(repo_root()).unwrap().display().to_string();
        let src = std::fs::read_to_string(path).unwrap();
        let uri = path_to_uri(path);
        let _diags = srv.update_doc(uri.clone(), src.clone());

        check_semantic_tokens_valid(&srv.semantic_tokens(&uri), &label);
        check_doc_symbols_valid(&srv.document_symbols(&uri), &label);
        let _ = srv.inlay_hints(&uri);
        let _ = srv.code_lenses(&uri);
        let _ = srv.folding_ranges(&uri);
        let _ = srv.formatting(&uri, 4);
    }

    // Workspace symbols across all examples should contain structs, enums, functions, AND methods without duplicates
    let ws = srv.workspace_symbols("solve");
    let ws_arr = ws.as_array().unwrap();
    assert!(
        ws_arr.iter().any(|s| s["name"] == "solve" && s["kind"] == 6 && s["containerName"] == "Solver"),
        "workspace_symbols missing `Solver.solve` method: {ws}"
    );
}

// ============================================================================
// 8. ROUND-2 ADVERSARIAL & EDGE-CASE TESTS
// ============================================================================

#[test]
fn multiple_impl_blocks_forward_refs_struct_defaults_callable_fields_and_chained_calls() {
    let mut srv = LspServer::default();
    let uri = "file:///adv_impl.sci";
    let src = concat!(
        "const BASE: int = 10\n",
        "const TWICE: int = BASE * 2\n",
        "fn main() {\n",
        "    var w = Widget.make(3.0)\n",
        "    w.x = 5.0\n",
        "    let v1 = w.bar()\n",
        "    let v2 = Widget.make(2.0).clone_it().bar()\n",
        "    let v3 = copy(w).x\n",
        "    let v4 = (if true { w } else { Widget.make(1.0) }).foo()\n",
        "    let h = Holder { cb: double_val }\n",
        "    let v5 = h.cb(4.0)\n",
        "    let d = WithDefault { id: TWICE }\n",
        "    let _ = d.tag\n",
        "    print(\"${v1} ${v2} ${v3} ${v4} ${v5}\")\n",
        "}\n",
        "impl Widget {\n",
        "    fn make(x: float) -> Self { Widget { x: x } }\n",
        "    fn foo(self) -> float = self.x\n",
        "}\n",
        "impl Widget {\n",
        "    fn clone_it(self) -> Self { copy(self) }\n",
        "    fn bar(self) -> float = self.foo() * 2.0\n",
        "}\n",
        "struct Widget {\n",
        "    x: float\n",
        "}\n",
        "fn double_val(v: float) -> float = v * 2.0\n",
        "struct Holder {\n",
        "    cb: fn(float) -> float\n",
        "}\n",
        "enum Tag { Alpha, Beta }\n",
        "struct WithDefault {\n",
        "    id: int\n",
        "    tag: Tag = Tag.Beta\n",
        "}\n",
    );
    let notif = srv.update_doc(uri.into(), src.into());
    assert!(
        notif["params"]["diagnostics"].as_array().unwrap().is_empty(),
        "unexpected diagnostics: {notif}"
    );

    // Const referencing earlier const
    assert_def(&srv, uri, src, "const TWICE: int = BASE * 2", "BASE", "adv_impl.sci", src, "const BASE: int", "BASE");
    assert_def(&srv, uri, src, "WithDefault { id: TWICE }", "TWICE", "adv_impl.sci", src, "const TWICE: int", "TWICE");

    // Forward references to struct + multiple impl blocks
    assert_def(&srv, uri, src, "Widget.make(3.0)", "Widget", "adv_impl.sci", src, "struct Widget", "Widget");
    assert_def(&srv, uri, src, "Widget.make(3.0)", "make", "adv_impl.sci", src, "fn make(x: float)", "make");
    assert_def(&srv, uri, src, "let v1 = w.bar()", "bar", "adv_impl.sci", src, "fn bar(self)", "bar");
    // Chained static -> instance -> instance across two separate `impl` blocks!
    assert_def(&srv, uri, src, "Widget.make(2.0).clone_it().bar()", "clone_it", "adv_impl.sci", src, "fn clone_it(self)", "clone_it");
    assert_def(&srv, uri, src, "Widget.make(2.0).clone_it().bar()", "bar", "adv_impl.sci", src, "fn bar(self)", "bar");
    // Cross-impl-block self method call
    assert_def(&srv, uri, src, "self.foo() * 2.0", "foo", "adv_impl.sci", src, "fn foo(self)", "foo");
    // Field access on `copy(w).x` and method call on `(if ...).foo()`
    assert_def(&srv, uri, src, "copy(w).x", "x", "adv_impl.sci", src, "    x: float", "x");
    assert_def(&srv, uri, src, "}).foo()", "foo", "adv_impl.sci", src, "fn foo(self)", "foo");
    // Callable struct field `h.cb(4.0)` and fn value `double_val`
    assert_def(&srv, uri, src, "let v5 = h.cb(4.0)", "cb", "adv_impl.sci", src, "cb: fn(float)", "cb");
    assert_def(&srv, uri, src, "Holder { cb: double_val }", "double_val", "adv_impl.sci", src, "fn double_val(", "double_val");
    // Struct default value referencing enum + variant (`tag: Tag = Tag.Beta`)
    assert_def(&srv, uri, src, "tag: Tag = Tag.Beta", "Beta", "adv_impl.sci", src, "enum Tag { Alpha, Beta }", "Beta");
    // Field assignment `w.x = 5.0` -> document highlight marks `x` as Write (kind 3)!
    let (wl, wc) = find_pos(src, "w.x = 5.0", "x");
    let hl = srv.document_highlights(uri, wl, wc);
    let harr = hl.as_array().unwrap();
    assert!(
        harr.iter().any(|h| h["range"]["start"]["line"] == wl as u64 && h["kind"] == 3),
        "field assignment `w.x = 5.0` should highlight `x` as Write (kind=3), got: {hl}"
    );

    // Document symbols for `Widget` include field `x` AND methods from BOTH `impl` blocks!
    let dsyms = srv.document_symbols(uri);
    check_doc_symbols_valid(&dsyms, "adv_impl.sci");
    let wsym = dsyms.as_array().unwrap().iter().find(|s| s["name"] == "Widget").unwrap();
    let wkids: Vec<&str> = wsym["children"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
    for expected in ["x", "make", "foo", "clone_it", "bar"] {
        assert!(wkids.contains(&expected), "Widget outline missing `{expected}`: {wkids:?}");
    }
}

#[test]
fn mod_sci_and_package_dir_layouts_cross_file_navigation_and_live_refresh() {
    let tmp = std::env::temp_dir().join(format!("sciscript_lsp_mod_layout_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("geo")).unwrap();
    std::fs::create_dir_all(tmp.join("phys")).unwrap();

    let geo_mod = tmp.join("geo/mod.sci");
    let phys_named = tmp.join("phys/phys.sci");
    let main_file = tmp.join("app.sci");

    let geo_src = "pub struct Ray { pub len: float }\nimpl Ray { pub fn scale(self, k: float) -> float = self.len * k }\n";
    let phys_src = "pub const G0: float = 9.81\npub fn weight(m: float) -> float = m * G0\n";
    let main_src = concat!(
        "use geo.{Ray}\n",
        "use phys\n",
        "fn main() {\n",
        "    let r = Ray { len: 2.0 }\n",
        "    let s = r.scale(3.0)\n",
        "    let w = phys.weight(s) + phys.G0\n",
        "}\n",
    );
    std::fs::write(&geo_mod, geo_src).unwrap();
    std::fs::write(&phys_named, phys_src).unwrap();
    std::fs::write(&main_file, main_src).unwrap();

    let main_uri = path_to_uri(&main_file);
    let mut srv = LspServer::default();
    let notif = srv.update_doc(main_uri.clone(), main_src.into());
    assert!(notif["params"]["diagnostics"].as_array().unwrap().is_empty(), "{notif}");

    assert_def_module(&srv, &main_uri, main_src, "use geo.{Ray}", "geo", "geo/mod.sci");
    assert_def(&srv, &main_uri, main_src, "Ray { len: 2.0 }", "Ray", "geo/mod.sci", geo_src, "pub struct Ray", "Ray");
    assert_def(&srv, &main_uri, main_src, "r.scale(3.0)", "scale", "geo/mod.sci", geo_src, "pub fn scale(", "scale");
    assert_def_module(&srv, &main_uri, main_src, "use phys", "phys", "phys/phys.sci");
    assert_def(&srv, &main_uri, main_src, "phys.weight(s)", "weight", "phys/phys.sci", phys_src, "pub fn weight(", "weight");
    assert_def(&srv, &main_uri, main_src, "phys.G0", "G0", "phys/phys.sci", phys_src, "pub const G0", "G0");

    // Edit `geo/mod.sci` in memory -> open `app.sci` must refresh via parent_name/package_files dependency tracking!
    let geo_uri = path_to_uri(&geo_mod);
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": { "textDocument": { "uri": main_uri, "text": main_src } }
    }));
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": { "textDocument": { "uri": geo_uri, "text": geo_src } }
    }));
    let notifs = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": geo_uri },
                "contentChanges": [{ "text": format!("\n\n\n{geo_src}") }]
            }
        }))
        .unwrap();
    assert!(
        notifs.iter().any(|n| n["params"]["uri"] == main_uri),
        "editing geo/mod.sci should refresh open dependent app.sci"
    );
    let (sl, sc) = find_pos(main_src, "r.scale(3.0)", "scale");
    assert_eq!(srv.definition(&main_uri, sl, sc)["range"]["start"]["line"], 4);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cursor_boundary_positions_indexed_completions_and_inlay_hints_inside_impl() {
    let mut srv = LspServer::default();
    let uri = "file:///bounds.sci";
    let src = concat!(
        "struct Item { val: float }\n",
        "impl Item {\n",
        "    fn compute(self, items: Vec<Item, ?>) -> float {\n",
        "        let first = items[0]\n",
        "        let _ = items[0].\n",
        "        first.val + self.val\n",
        "    }\n",
        "}\n",
        "fn main() {\n",
        "    let x = 1.0\n",
        "    let y = x+x\n",
        "}\n",
    );
    srv.update_doc(uri.into(), src.into());

    // Start, middle, and exact end boundary of `first` in `first.val`
    let (fl, fc) = find_pos(src, "first.val + self.val", "first");
    for col in [fc, fc + 2, fc + 5] {
        let def = srv.definition(uri, fl, col);
        assert_eq!(def["range"]["start"]["line"], 3, "boundary col {col} failed: {def}");
    }
    // Start and exact end boundary of `val` in `first.val`
    let (vl, vc) = find_pos(src, "first.val + self.val", "val");
    for col in [vc, vc + 1, vc + 3] {
        let def = srv.definition(uri, vl, col);
        assert_eq!(def["range"]["start"]["line"], 0, "boundary col {col} failed: {def}");
    }
    // Adjacent `x+x` without spaces
    let (xl, xc) = find_pos(src, "let y = x+x", "x+x");
    assert_eq!(srv.definition(uri, xl, xc)["range"]["start"]["line"], 9);
    assert_eq!(srv.definition(uri, xl, xc + 2)["range"]["start"]["line"], 9);

    // Completions on `items[0].` inside an `impl` method!
    let comp = srv.completions(uri, 4, 25);
    let clabels: Vec<&str> = comp.as_array().unwrap().iter().map(|c| c["label"].as_str().unwrap()).collect();
    assert!(
        clabels.contains(&"val") && clabels.contains(&"compute"),
        "expected `val` and `compute` on `items[0].`, got {clabels:?}"
    );

    // Inlay hint for `let first = items[0]` inside `impl Item` shows `: Item`
    let hints = srv.inlay_hints(uri);
    assert!(
        hints.as_array().unwrap().iter().any(|h| h["label"] == ": Item"),
        "expected `: Item` inlay hint inside impl method, got {hints}"
    );
}

#[test]
fn end_to_end_stdio_json_rpc_cross_file_definition_references_and_rename() {
    use sciscript_lsp::{read_rpc_message, run_server_io};
    use std::io::BufReader;

    let frame = |v: Value| -> Vec<u8> {
        let body = serde_json::to_vec(&v).unwrap();
        let mut out = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        out.extend_from_slice(&body);
        out
    };

    let lib_uri = "file:///rpc_ws/vec.sci";
    let app_uri = "file:///rpc_ws/main.sci";
    let lib_src = "pub struct Vec2 { pub x: float }\nimpl Vec2 { pub fn mag(self) -> float = self.x }\n";
    let app_src = "use vec.{Vec2}\nfn main() {\n    let v = Vec2 { x: 3.0 }\n    let m = v.mag()\n}\n";

    let mut input = Vec::new();
    input.extend(frame(json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
    input.extend(frame(json!({ "jsonrpc": "2.0", "method": "initialized", "params": {} })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": { "textDocument": { "uri": lib_uri, "text": lib_src } }
    })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": { "textDocument": { "uri": app_uri, "text": app_src } }
    })));
    // Definition on `v.mag()` (line 3, col 15) -> must jump to `vec.sci` line 1!
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "textDocument/definition",
        "params": { "textDocument": { "uri": app_uri }, "position": { "line": 3, "character": 15 } }
    })));
    // References on `Vec2.mag` -> must find BOTH `vec.sci` and `main.sci`!
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "textDocument/references",
        "params": {
            "textDocument": { "uri": app_uri },
            "position": { "line": 3, "character": 15 },
            "context": { "includeDeclaration": true }
        }
    })));
    // Cross-file Rename on `Vec2.mag` -> `length`
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "textDocument/rename",
        "params": {
            "textDocument": { "uri": app_uri },
            "position": { "line": 3, "character": 15 },
            "newName": "length"
        }
    })));
    input.extend(frame(json!({ "jsonrpc": "2.0", "id": 5, "method": "shutdown" })));
    input.extend(frame(json!({ "jsonrpc": "2.0", "method": "exit" })));

    let mut reader = BufReader::new(&input[..]);
    let mut output = Vec::new();
    run_server_io(&mut reader, &mut output).unwrap();

    let mut resp_reader = BufReader::new(&output[..]);
    let mut msgs = Vec::new();
    while let Some(m) = read_rpc_message(&mut resp_reader).unwrap() {
        msgs.push(m);
    }

    let def = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
    assert_eq!(def["result"]["uri"], lib_uri);
    assert_eq!(def["result"]["range"]["start"]["line"], 1);

    let refs = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap();
    let r_arr = refs["result"].as_array().unwrap();
    assert_eq!(r_arr.len(), 2, "expected 2 cross-file refs, got {refs}");
    assert!(r_arr.iter().any(|r| r["uri"] == lib_uri));
    assert!(r_arr.iter().any(|r| r["uri"] == app_uri));

    let ren = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap();
    assert_eq!(ren["result"]["changes"][lib_uri][0]["newText"], "length");
    assert_eq!(ren["result"]["changes"][app_uri][0]["newText"], "length");
}

#[test]
fn shadowing_block_scoping_three_file_chain_external_impl_and_unopened_file_rename() {
    // 1. Lexical shadowing + closed inner block completions
    let mut srv = LspServer::default();
    let uri = "file:///shadow.sci";
    let src = concat!(
        "struct A { a_field: int }\n",
        "struct B { b_field: float }\n",
        "fn main() {\n",
        "    let x = 1\n",
        "    let y = x\n",
        "    let x = 2.5\n",
        "    let z = x\n",
        "    let s = A { a_field: 1 }\n",
        "    if true {\n",
        "        let s = B { b_field: 2.0 }\n",
        "        let _ = s.b_field\n",
        "    }\n",
        "    let _ = s.\n",
        "    print(\"${y} ${z}\")\n",
        "}\n",
    );
    srv.update_doc(uri.into(), src.into());

    // First `x` (int) vs second `x` (float)
    assert_def(&srv, uri, src, "let y = x", "x", "shadow.sci", src, "let x = 1", "x");
    assert_def(&srv, uri, src, "let z = x", "x", "shadow.sci", src, "let x = 2.5", "x");
    let (l1, c1) = find_pos(src, "let y = x", "x");
    let (l2, c2) = find_pos(src, "let z = x", "x");
    assert!(srv.hover(uri, l1, c1)["contents"]["value"].as_str().unwrap().contains("let x: int"));
    assert!(srv.hover(uri, l2, c2)["contents"]["value"].as_str().unwrap().contains("let x: float"));

    // Renaming first `x` must ONLY touch lines 3 & 4, never lines 5 & 6!
    let r1 = srv.rename(uri, l1, c1, "x_int").unwrap();
    let r1_lines: Vec<u64> = r1["changes"][uri]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["range"]["start"]["line"].as_u64().unwrap())
        .collect();
    assert_eq!(r1_lines, vec![3, 4], "shadowed rename leaked: {r1}");

    // `s.` after inner `if` block closed MUST see `A.a_field`, NOT dead inner `B.b_field`!
    let comp = srv.completions(uri, 12, 14);
    let clabels: Vec<&str> = comp.as_array().unwrap().iter().map(|c| c["label"].as_str().unwrap()).collect();
    assert!(clabels.contains(&"a_field"), "expected outer A.a_field after block closed, got {clabels:?}");
    assert!(!clabels.contains(&"b_field"), "leaked dead inner block B.b_field! got {clabels:?}");

    // 2. Three-file transitive chain + external `impl` block + rename when defining file is NOT opened
    let tmp = std::env::temp_dir().join(format!("sciscript_lsp_3chain_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let c_path = tmp.join("leaf.sci");
    let b_path = tmp.join("mid.sci");
    let a_path = tmp.join("top.sci");
    let c_src = "pub struct Leaf { pub weight: float }\nimpl Leaf { pub fn doubled(self) -> float = self.weight * 2.0 }\n";
    let b_src = "use leaf.{Leaf}\npub struct Mid { pub inner: Leaf }\nimpl Mid { pub fn get_leaf(self) -> Leaf = self.inner }\n";
    let a_src = concat!(
        "use mid.{Mid}\n",
        "impl Mid {\n",
        "    fn ext_weight(self) -> float = self.get_leaf().doubled()\n",
        "}\n",
        "fn main() {\n",
        "    let m = Mid { inner: Leaf { weight: 3.0 } }\n",
        "    let _ = m.ext_weight()\n",
        "}\n",
    );
    // Note: `top.sci` does not import `Leaf` directly, so let's import `Leaf` for literal construction
    // while keeping `doubled` and `weight` resolved transitively through `Mid.get_leaf()`!
    let a_src_valid = concat!(
        "use mid.{Mid}\n",
        "use leaf.{Leaf}\n",
        "impl Mid {\n",
        "    fn ext_weight(self) -> float = self.get_leaf().doubled()\n",
        "}\n",
        "fn main() {\n",
        "    let m = Mid { inner: Leaf { weight: 3.0 } }\n",
        "    let w1 = m.ext_weight()\n",
        "    let w2 = m.inner.weight\n",
        "    print(\"${w1} ${w2}\")\n",
        "}\n",
    );
    let _ = a_src;
    std::fs::write(&c_path, c_src).unwrap();
    std::fs::write(&b_path, b_src).unwrap();
    std::fs::write(&a_path, a_src_valid).unwrap();

    // Open ONLY `top.sci` (do NOT open `mid.sci` or `leaf.sci`!)
    let mut srv2 = LspServer::default();
    let a_uri = path_to_uri(&a_path);
    let notif = srv2.update_doc(a_uri.clone(), a_src_valid.into());
    assert!(notif["params"]["diagnostics"].as_array().unwrap().is_empty(), "{notif}");

    // Go-to-def across 3 files: top -> mid -> leaf
    assert_def(&srv2, &a_uri, a_src_valid, "self.get_leaf().doubled()", "get_leaf", "mid.sci", b_src, "pub fn get_leaf(", "get_leaf");
    assert_def(&srv2, &a_uri, a_src_valid, "self.get_leaf().doubled()", "doubled", "leaf.sci", c_src, "pub fn doubled(", "doubled");
    assert_def(&srv2, &a_uri, a_src_valid, "m.ext_weight()", "ext_weight", "top.sci", a_src_valid, "fn ext_weight(", "ext_weight");
    assert_def(&srv2, &a_uri, a_src_valid, "m.inner.weight", "inner", "mid.sci", b_src, "pub inner: Leaf", "inner");
    assert_def(&srv2, &a_uri, a_src_valid, "m.inner.weight", "weight", "leaf.sci", c_src, "pub weight: float", "weight");

    // Document symbols of `top.sci` must surface external `impl Mid { fn ext_weight }` as `Mid.ext_weight`!
    let dsyms = srv2.document_symbols(&a_uri);
    check_doc_symbols_valid(&dsyms, "top.sci");
    assert!(
        dsyms.as_array().unwrap().iter().any(|s| s["name"] == "Mid.ext_weight" && s["kind"] == 6),
        "external impl method missing from outline: {dsyms}"
    );

    // Rename `Leaf.weight` when `leaf.sci` is NOT opened -> MUST still produce edit in `leaf.sci` AND `top.sci`!
    let (wl, wc) = find_pos(a_src_valid, "m.inner.weight", "weight");
    let ren = srv2.rename(&a_uri, wl, wc, "mass").expect("cross-file rename with unopened def file should succeed");
    let changes = ren["changes"].as_object().unwrap();
    assert!(changes.contains_key(&a_uri), "missing top.sci edit: {ren}");
    assert!(
        changes.keys().any(|k| k.ends_with("leaf.sci")),
        "missing unopened leaf.sci declaration edit: {ren}"
    );

    // 3. Signature help with colon inside positional string arg (`calc("time: 12:00", 1.0)`)
    let sig_uri = "file:///sig_colon.sci";
    let sig_src = "fn calc(label: str, time: float) -> float = time\nfn main() { let _ = calc(\"time: 12:00\", 1.0) }\n";
    srv2.update_doc(sig_uri.into(), sig_src.into());
    let (sl, sc) = find_pos(sig_src, "\"time: 12:00\"", "12:00");
    let sig = srv2.signature_help(sig_uri, sl, sc);
    assert_eq!(sig["activeParameter"], 0, "colon inside string must NOT match param `time`: {sig}");

    let _ = std::fs::remove_dir_all(&tmp);
}

// ============================================================================
// 9. STATIC IMPORT CHECKING & IMPORT STATEMENT AUTOCOMPLETE
// ============================================================================

#[test]
fn static_checking_rejects_every_nonexistent_or_invalid_import() {
    let examples_dir = repo_root().join("examples");
    let test_file = examples_dir.join("import_check_virtual.sci");
    let test_uri = path_to_uri(&test_file);

    let mut srv = LspServer::default();
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "rootUri": path_to_uri(&examples_dir) }
    }));

    let error_cases: &[(&str, &str, &str)] = &[
        ("use nonexistent_module\nfn main() {}\n", "E0215", "unknown module `nonexistent_module`"),
        ("use nonexistent.{Foo}\nfn main() {}\n", "E0215", "unknown module `nonexistent`"),
        ("use packages.does_not_exist\nfn main() {}\n", "E0215", "unknown module `packages.does_not_exist`"),
        ("use std\nfn main() {}\n", "E0215", "bare namespace `std`"),
        ("use std.nonexistent\nfn main() {}\n", "E0215", "unknown standard-library module `std.nonexistent`"),
        ("use std.ad.nonexistent\nfn main() {}\n", "E0202", "has no exported item `nonexistent`"),
        ("use std.ad.{nonexistent}\nfn main() {}\n", "E0202", "has no exported item `nonexistent`"),
        ("use std.plot.bogus.{figure}\nfn main() {}\n", "E0215", "unknown standard-library module"),
        ("use std.plot.Figure.extra\nfn main() {}\n", "E0215", "unknown standard-library module"),
        ("use packages.counter.{DoesNotExist}\nfn main() {}\n", "E0202", "has no exported item `DoesNotExist`"),
        // Private (non-pub) function `counter_new` in counter.sci must NOT be importable!
        ("use packages.counter.counter_new\nfn main() {}\n", "E0202", "has no exported item `counter_new`"),
    ];

    for (src, expected_code, expected_msg) in error_cases {
        let notif = srv.update_doc(test_uri.clone(), (*src).into());
        let diags = notif["params"]["diagnostics"].as_array().unwrap();
        assert!(
            !diags.is_empty(),
            "expected static error for `{}` but got zero diagnostics!",
            src.trim()
        );
        assert!(
            diags.iter().any(|d| d["code"] == *expected_code
                && d["message"].as_str().unwrap_or("").contains(expected_msg)),
            "for `{}`: expected code `{expected_code}` containing `{expected_msg}`, got: {diags:?}",
            src.trim()
        );
        // Ensure diagnostic range highlights line 0 (the `use` line)
        assert_eq!(diags[0]["range"]["start"]["line"], 0);
    }

    // Valid imports MUST produce zero diagnostics
    let valid_cases = [
        "use std.ad\nfn main() {}\n",
        "use std.ad as diff\nfn main() {}\n",
        "use std.ad.{self, deriv, grad}\nfn main() {}\n",
        "use std.ad.deriv\nfn main() {}\n",
        "use packages.counter\nfn main() {}\n",
        "use packages.counter.{self, Counter}\nfn main() {}\n",
        "use nonlinear_fem.model.{Model, Node}\nfn main() {}\n",
    ];
    for src in valid_cases {
        let notif = srv.update_doc(test_uri.clone(), src.into());
        let diags = notif["params"]["diagnostics"].as_array().unwrap();
        assert!(
            diags.is_empty(),
            "valid import `{}` produced unexpected diagnostics: {diags:?}",
            src.trim()
        );
    }
}

#[test]
fn import_statement_autocomplete_covers_std_local_dirs_packages_braces_and_live_edits() {
    let examples_dir = repo_root().join("examples");
    let test_sci = examples_dir.join("test.sci");
    let fem_main = examples_dir.join("nonlinear_fem/main.sci");

    let mut srv = LspServer::default();
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "rootUri": path_to_uri(&examples_dir) }
    }));

    let labels = |srv: &LspServer, uri: &str, line: usize, col: usize| -> Vec<String> {
        srv.completions(uri, line, col)
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["label"].as_str().unwrap().to_string())
            .collect()
    };

    let test_uri = path_to_uri(&test_sci);

    // 1. `use ` in examples/test.sci -> `std`, `packages`, `nonlinear_fem`, `util`, and NOT `test` (self)!
    srv.update_doc(test_uri.clone(), "use \nfn main() {}\n".into());
    let top_lbls = labels(&srv, &test_uri, 0, 4);
    for expected in ["std", "packages", "nonlinear_fem", "util"] {
        assert!(top_lbls.contains(&expected.into()), "`use ` missing `{expected}`: {top_lbls:?}");
    }
    assert!(!top_lbls.contains(&"test".into()), "`use ` must not suggest the current file itself: {top_lbls:?}");

    // 2. `use std.` -> all stdlib modules including `ad`, `ode`, `plot`, `linalg`, `consts`
    srv.update_doc(test_uri.clone(), "use std.\nfn main() {}\n".into());
    let std_lbls = labels(&srv, &test_uri, 0, 8);
    for expected in ["ad", "ode", "optimization", "plot", "linalg", "signal", "stats", "rng", "consts", "parallel"] {
        assert!(std_lbls.contains(&expected.into()), "`use std.` missing `{expected}`: {std_lbls:?}");
    }

    // 3. `use std.plot.` and `use std.plot.{` and `use std.ad.{`
    srv.update_doc(test_uri.clone(), "use std.plot.\nfn main() {}\n".into());
    let plot_dot = labels(&srv, &test_uri, 0, 13);
    assert!(plot_dot.contains(&"figure".into()) && plot_dot.contains(&"Figure".into()), "{plot_dot:?}");

    srv.update_doc(test_uri.clone(), "use std.plot.{\nfn main() {}\n".into());
    let plot_brace = labels(&srv, &test_uri, 0, 14);
    assert!(
        plot_brace.contains(&"self".into())
            && plot_brace.contains(&"figure".into())
            && plot_brace.contains(&"Axes".into()),
        "{plot_brace:?}"
    );

    srv.update_doc(test_uri.clone(), "use std.ad.{\nfn main() {}\n".into());
    let ad_brace = labels(&srv, &test_uri, 0, 12);
    assert!(
        ad_brace.contains(&"self".into())
            && ad_brace.contains(&"deriv".into())
            && ad_brace.contains(&"grad".into()),
        "{ad_brace:?}"
    );

    // 4. `use packages.` -> `counter`, `kalman`, `thermo`
    srv.update_doc(test_uri.clone(), "use packages.\nfn main() {}\n".into());
    let pkg_lbls = labels(&srv, &test_uri, 0, 13);
    for expected in ["counter", "kalman", "thermo"] {
        assert!(pkg_lbls.contains(&expected.into()), "`use packages.` missing `{expected}`: {pkg_lbls:?}");
    }

    // 5. `use packages.counter.{` (unclosed brace, brand-new import!) -> `self`, `Counter`, NOT private `counter_new` or `@test`!
    srv.update_doc(test_uri.clone(), "use packages.counter.{\nfn main() {}\n".into());
    let ctr_lbls = labels(&srv, &test_uri, 0, 22);
    assert!(ctr_lbls.contains(&"self".into()) && ctr_lbls.contains(&"Counter".into()), "{ctr_lbls:?}");
    assert!(!ctr_lbls.contains(&"counter_new".into()), "private fn leaked into import completions: {ctr_lbls:?}");
    assert!(!ctr_lbls.contains(&"test_counter_ops".into()), "@test fn leaked into import completions: {ctr_lbls:?}");

    // 6. `use elements.` in nonlinear_fem/main.sci -> suggests BOTH submodules (`util`, `beam_elements`, `elements`) AND exports (`ElementBehavior`)!
    let fem_uri = path_to_uri(&fem_main);
    srv.update_doc(fem_uri.clone(), "use elements.\nfn main() {}\n".into());
    let elem_lbls = labels(&srv, &fem_uri, 0, 13);
    for expected in ["elements", "beam_elements", "truss_elements", "util", "ElementBehavior", "ElementSection"] {
        assert!(elem_lbls.contains(&expected.into()), "`use elements.` missing `{expected}`: {elem_lbls:?}");
    }

    // 7. Braced import deduplication & multi-line braced import: `use model.{Model, ` excludes `Model`, keeps `Node`, `Element`, `self`
    srv.update_doc(fem_uri.clone(), "use model.{Model, \nfn main() {}\n".into());
    let model_dedup = labels(&srv, &fem_uri, 0, 18);
    assert!(!model_dedup.contains(&"Model".into()), "already-imported `Model` should be filtered out: {model_dedup:?}");
    assert!(model_dedup.contains(&"Node".into()) && model_dedup.contains(&"Element".into()), "{model_dedup:?}");

    srv.update_doc(fem_uri.clone(), "use model.{\n    Model,\n    \n}\nfn main() {}\n".into());
    let model_ml = labels(&srv, &fem_uri, 2, 4);
    assert!(!model_ml.contains(&"Model".into()), "multiline braced import should exclude `Model`: {model_ml:?}");
    assert!(model_ml.contains(&"Node".into()) && model_ml.contains(&"Element".into()), "{model_ml:?}");

    // 8. `use model ` -> suggests `as`; `use model as ` -> empty; comments/strings don't trigger import completions
    srv.update_doc(fem_uri.clone(), "use model \nfn main() {}\n".into());
    assert_eq!(labels(&srv, &fem_uri, 0, 10), vec!["as"]);

    srv.update_doc(fem_uri.clone(), "use model as \nfn main() {}\n".into());
    assert!(labels(&srv, &fem_uri, 0, 13).is_empty());

    srv.update_doc(fem_uri.clone(), "// use std.\nfn main() {}\n".into());
    assert!(
        !labels(&srv, &fem_uri, 0, 11).contains(&"ode".into()),
        "commented `// use std.` should not trigger import completions"
    );

    // 9. Virtual in-memory workspace + live unsaved edit adding a new `pub fn` immediately shows in `use mylib.{`!
    let mut vsrv = LspServer::default();
    let vlib_uri = "file:///vimp/mylib.sci";
    let vapp_uri = "file:///vimp/app.sci";
    vsrv.update_doc(vlib_uri.into(), "pub fn old_fn() -> int = 1\nfn secret() -> int = 2\n".into());
    vsrv.update_doc(vapp_uri.into(), "use \nfn main() {}\n".into());
    let v_top = labels(&vsrv, vapp_uri, 0, 4);
    assert!(v_top.contains(&"mylib".into()) && v_top.contains(&"std".into()), "virtual `use ` failed: {v_top:?}");

    // Edit mylib.sci in memory to add `pub fn brand_new()`
    vsrv.update_doc(vlib_uri.into(), "pub fn old_fn() -> int = 1\npub fn brand_new() -> int = 3\n".into());
    vsrv.update_doc(vapp_uri.into(), "use mylib.{\nfn main() {}\n".into());
    let v_exports = labels(&vsrv, vapp_uri, 0, 11);
    assert!(
        v_exports.contains(&"old_fn".into()) && v_exports.contains(&"brand_new".into()),
        "live in-memory export missing: {v_exports:?}"
    );
    assert!(!v_exports.contains(&"secret".into()));
}



