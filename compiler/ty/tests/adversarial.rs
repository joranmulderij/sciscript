//! Adversarial test suite designed to stress-test and break `sciscript-ty`.

use sciscript_ast::PackageSource;
use sciscript_parser::parse;
use sciscript_span::{FileId, SourceMap};
use sciscript_ty::{check_with_packages, CheckedProgram, SymbolKind, Ty};

fn test_stdlib_packages() -> Vec<PackageSource> {
    let defs: &[(&[&str], &str)] = &[
        (&["std", "ode"], include_str!("../../../stdlib/ode/ode.sci")),
        (&["std", "plot"], include_str!("../../../stdlib/plot/plot.sci")),
        (&["std", "signal"], include_str!("../../../stdlib/signal/signal.sci")),
        (&["std", "stats"], include_str!("../../../stdlib/signal/stats.sci")),
        (&["std", "consts"], include_str!("../../../stdlib/consts/consts.sci")),
    ];
    defs.iter()
        .enumerate()
        .map(|(idx, (path, src))| {
            let (program, diags) = parse(FileId(100 + idx as u32), src);
            assert!(!diags.has_errors(), "failed to parse {:?}: {:?}", path, diags);
            PackageSource {
                path: path.iter().map(|s| (*s).to_string()).collect(),
                name: path.last().unwrap().to_string(),
                doc: None,
                program,
            }
        })
        .collect()
}

fn run_check(src: &str) -> (CheckedProgram, Vec<String>, bool) {
    let mut sm = SourceMap::new();
    let fid = sm.add_file("test.sci", src);
    let (prog, mut diags) = parse(fid, src);
    let pkgs = test_stdlib_packages();
    let (checked, ty_diags) = check_with_packages(&prog, &pkgs);
    diags.extend(ty_diags);
    let has_errors = diags.has_errors();
    let msgs: Vec<String> = diags
        .items()
        .iter()
        .map(|d| format!("{}: {}", d.code.unwrap_or("????"), d.message))
        .collect();
    (checked, msgs, has_errors)
}

fn assert_errors(src: &str, expected_substr: &str) {
    let (_, msgs, has_err) = run_check(src);
    assert!(
        has_err,
        "Expected type error containing `{expected_substr}`, but program passed cleanly!\nSource:\n{src}"
    );
    assert!(
        msgs.iter().any(|m| m.to_lowercase().contains(&expected_substr.to_lowercase())),
        "Expected error containing `{expected_substr}`, got: {msgs:#?}\nSource:\n{src}"
    );
}

fn assert_ok(src: &str) -> CheckedProgram {
    let (checked, msgs, has_err) = run_check(src);
    assert!(
        !has_err,
        "Expected clean type check, but got errors: {msgs:#?}\nSource:\n{src}"
    );
    checked
}

// ============================================================================
// 1. Control Flow & Return Completeness
// ============================================================================

#[test]
fn break_and_continue_outside_loop_rejected() {
    assert_errors("fn main() { break }", "loop");
    assert_errors("fn main() { continue }", "loop");
    assert_errors("fn main() { if true { break } }", "loop");
}

#[test]
fn break_and_continue_inside_loops_allowed() {
    assert_ok(
        r#"
fn main() {
    var i = 0
    while i < 10 {
        i += 1
        if i == 3 { continue }
        if i == 7 { break }
    }
    for k in 0..5 {
        if k == 2 { break }
    }
}
"#,
    );
}

#[test]
fn partial_return_in_if_without_else_rejected() {
    assert_errors(
        r#"
fn f(x: float) -> float {
    if x > 0.0 {
        return 1.0
    }
}
"#,
        "return",
    );
}

#[test]
fn return_in_both_if_else_branches_allowed() {
    assert_ok(
        r#"
fn f(x: float) -> float {
    if x > 0.0 {
        return 1.0
    } else {
        return -1.0
    }
}
"#,
    );
}

#[test]
fn return_type_mismatch_and_void_return_value() {
    assert_errors(r#"fn f() -> int { return 1.5 }"#, "type mismatch");
    assert_errors(r#"fn f() -> float[m] { return 1.0 [s] }"#, "physical units");
    assert_errors(r#"fn f() { return 42 }"#, "type mismatch");
    assert_errors(r#"fn f() -> int { return }"#, "type mismatch");
}

#[test]
fn if_else_branch_mismatches_rejected() {
    assert_errors(
        r#"fn main() { let x = if true { 1 } else { 2.0 } }"#,
        "type mismatch",
    );
    assert_errors(
        r#"fn main() { let x = if true { 1.0 [m] } else { 2.0 [s] } }"#,
        "physical units",
    );
    assert_errors(
        r#"fn main() { if 123 { print("bad") } }"#,
        "bool",
    );
    assert_errors(
        r#"fn main() { while "yes" { break } }"#,
        "bool",
    );
    assert_errors(
        r#"fn main() { assert 1 }"#,
        "bool",
    );
    assert_errors(
        r#"fn main() { assert true, 42 }"#,
        "str",
    );
}

// ============================================================================
// 2. Mutability, Lvalues, Constants, and Destructuring
// ============================================================================

#[test]
fn assign_to_const_rejected() {
    assert_errors(
        r#"
const G: float = 9.81
fn main() {
    G = 10.0
}
"#,
        "const",
    );
}

#[test]
fn assign_to_immutable_param_and_let_rejected() {
    assert_errors(
        r#"
fn f(x: float) {
    x = 2.0
}
"#,
        "immutable",
    );
    assert_errors(
        r#"
fn main() {
    let x = 1.0
    x += 2.0
}
"#,
        "immutable",
    );
}

#[test]
fn assign_to_mutable_param_allowed() {
    assert_ok(
        r#"
fn f(mut x: float) -> float {
    x += 1.0
    x
}
"#,
    );
}

#[test]
fn assign_to_non_lvalue_rejected() {
    assert_errors(r#"fn main() { 1 = 2 }"#, "assign");
    assert_errors(r#"fn main() { let a = 1; let b = 2; (a + b) = 3 }"#, "assign");
}

#[test]
fn assign_to_field_of_immutable_struct_rejected() {
    assert_errors(
        r#"
struct Point { x: float, y: float }
fn main() {
    let p = Point { x: 1.0, y: 2.0 }
    p.x = 3.0
}
"#,
        "immutable",
    );
}

#[test]
fn assign_to_field_of_mutable_struct_allowed() {
    assert_ok(
        r#"
struct Point { x: float, y: float }
fn main() {
    var p = Point { x: 1.0, y: 2.0 }
    p.x = 3.0
}
"#,
    );
}

#[test]
fn tuple_destructuring_mismatches_rejected() {
    assert_errors(r#"fn main() { let (a, b) = 42 }"#, "tuple");
    assert_errors(r#"fn main() { let (a, b, c) = (1, 2) }"#, "tuple");
    assert_errors(r#"fn main() { let (a, b) = (1, 2, 3) }"#, "tuple");
}

#[test]
fn compound_broadcast_assignment_works_and_checks_units() {
    assert_ok(
        r#"
fn main() {
    var v = [1.0, 2.0, 3.0] [m]
    v .+= 2.0 [m]
    v .*= 3.0
}
"#,
    );
    assert_errors(
        r#"
fn main() {
    var v = [1.0, 2.0] [m]
    v .+= 2.0 [s]
}
"#,
        "dimensions",
    );
}

// ============================================================================
// 3. Structs, Fields, Methods, and Calling Non-Callables
// ============================================================================

#[test]
fn unknown_struct_literal_rejected() {
    assert_errors(
        r#"
fn main() {
    let x = NoSuchStruct { a: 1.0 }
}
"#,
        "unknown struct",
    );
}

#[test]
fn duplicate_and_missing_and_unknown_struct_fields_rejected() {
    assert_errors(
        r#"
struct Pt { x: float, y: float }
fn main() {
    let p = Pt { x: 1.0, x: 2.0, y: 3.0 }
}
"#,
        "duplicate",
    );
    assert_errors(
        r#"
struct Pt { x: float, y: float }
fn main() {
    let p = Pt { x: 1.0 }
}
"#,
        "missing",
    );
    assert_errors(
        r#"
struct Pt { x: float, y: float }
fn main() {
    let p = Pt { x: 1.0, y: 2.0, z: 3.0 }
}
"#,
        "no field",
    );
    assert_errors(
        r#"
struct Pt { x: float[m], y: float[m] }
fn main() {
    let p = Pt { x: 1.0 [s], y: 2.0 [m] }
}
"#,
        "physical units",
    );
}

#[test]
fn method_return_types_and_unknown_methods_properly_checked() {
    // Regression: `v.len()` MUST have type `int` (not `Ty::Handle("method:len")`)!
    let checked = assert_ok(
        r#"
fn main() {
    let v = [1.0, 2.0, 3.0]
    let n: int = v.len()
    let m: int = n + 1
    let mat = [1.0, 2.0; 3.0, 4.0]
    let (r, c) = mat.shape()
    let total: int = r + c + m
    print("${total}")
}
"#,
    );
    let n_sym = checked.symbols.iter().find(|s| s.name == "n").unwrap();
    assert_eq!(n_sym.ty, Ty::Int);

    // Unknown method on int/vec/struct MUST error!
    assert_errors(r#"fn main() { let x = 42; x.nonexistent() }"#, "no method");
    assert_errors(r#"fn main() { let v = [1.0, 2.0]; v.bogus() }"#, "no method");
    assert_errors(r#"fn main() { let v = [1.0, 2.0]; v.len(123) }"#, "argument");
    assert_errors(r#"fn main() { let x = 42; let y = x.bogus_field }"#, "no field");
}

#[test]
fn calling_non_callable_and_unknown_module_fn_rejected() {
    assert_errors(r#"fn main() { let x = 5; x() }"#, "cannot call");
    assert_errors(r#"fn main() { let s = "hi"; s(1) }"#, "cannot call");
    assert_errors(r#"fn main() { unknown_fn(1, 2) }"#, "undefined");
    assert_errors(
        r#"
use std.ode
fn main() { ode.does_not_exist(1) }
"#,
        "unknown",
    );
}

// ============================================================================
// 4. Match Expressions & Closures
// ============================================================================

#[test]
fn match_binds_pattern_to_scrutinee_type_not_float() {
    // Regression: `match "hi" { x => x + 1.0 }` previously bound `x` to `float`!
    assert_errors(
        r#"
fn main() {
    let s = "hello"
    let bad = match s {
        x => x + 1.0
    }
}
"#,
        "cannot apply",
    );
    assert_ok(
        r#"
fn main() {
    let s = "hello"
    let out: str = match s {
        x => x + " world"
    }
    print(out)
}
"#,
    );
}

#[test]
fn match_arm_type_mismatch_and_non_bool_guard_rejected() {
    assert_errors(
        r#"
fn main() {
    let n = 2
    let r = match n {
        1 => 10,
        _ => "ten"
    }
}
"#,
        "type mismatch",
    );
    assert_errors(
        r#"
fn main() {
    let n = 2
    let r = match n {
        x if 42 => x,
        _ => 0
    }
}
"#,
        "bool",
    );
}

#[test]
fn closure_return_type_checked_and_params_have_symbols() {
    // Declared return type mismatch MUST fail
    assert_errors(
        r#"
fn main() {
    let f = |x: float| -> int { "not an int" }
}
"#,
        "type mismatch",
    );
    // Calling closure with wrong arg type or arity MUST fail
    assert_errors(
        r#"
fn main() {
    let f = |x: float| -> float { x * 2.0 }
    let y = f("bad")
}
"#,
        "type mismatch",
    );
    assert_errors(
        r#"
fn main() {
    let f = |x: float| -> float { x * 2.0 }
    let y = f(1.0, 2.0)
}
"#,
        "expects 1 argument",
    );

    // Closure parameter MUST allocate a SymbolDef so LSP hover/references work on it!
    let checked = assert_ok(
        r#"
fn main() {
    let f = |alpha: float| -> float { alpha * 2.0 }
    let y: float = f(3.0)
    print("${y}")
}
"#,
    );
    let alpha = checked
        .symbols
        .iter()
        .find(|s| s.name == "alpha" && s.kind == SymbolKind::Parameter);
    assert!(alpha.is_some(), "closure parameter `alpha` must have a SymbolDef");
    let refs = checked.references_of(alpha.unwrap().id);
    assert_eq!(refs.len(), 1, "expected 1 ref to closure param `alpha`");
}

// ============================================================================
// 5. Broadcasted Comparisons, Units, and Shapes Torture Tests
// ============================================================================

#[test]
fn broadcast_comparisons_check_rhs_type_units_and_shapes() {
    // Regression: `.==`, `.<`, etc. previously ignored RHS completely!
    assert_errors(
        r#"fn main() { let m = [1.0, 2.0] .< "hello" }"#,
        "cannot",
    );
    assert_errors(
        r#"fn main() { let m = [1.0, 2.0] [m] .< 3.0 [s] }"#,
        "dimensions",
    );
    assert_errors(
        r#"fn main() { let m = [1.0, 2.0] .== [1.0, 2.0, 3.0] }"#,
        "shape",
    );
    assert_ok(
        r#"
fn main() {
    let a = [1.0, 2.0, 3.0] [m]
    let b = [2.0, 2.0, 1.0] [m]
    let mask1 = a .< b
    let mask2 = a .>= 1.5 [m]
    print("${mask1.len()} ${mask2.len()}")
}
"#,
    );
}

#[test]
fn physical_units_torture_tests() {
    // Incompatible `in [unit]` conversion
    assert_errors(r#"fn main() { let x = 5.0 [m] in [s] }"#, "convert");
    // Transcendentals reject dimensional inputs
    assert_errors(r#"fn main() { let y = sin(1.0 [m]) }"#, "physical units");
    assert_errors(r#"fn main() { let y = exp(2.0 [s]) }"#, "physical units");
    assert_errors(r#"fn main() { let y = ln(3.0 [kg]) }"#, "physical units");
    // Dimensional exponent rejected
    assert_errors(r#"fn main() { let y = 2.0 ^ (1.0 [m]) }"#, "dimensionless");
    // Non-constant exponent on dimensional base rejected
    assert_errors(
        r#"fn main() { let n = 2.0; let y = (3.0 [m]) ^ n }"#,
        "non-constant exponent",
    );
    // Unit comparisons with different dimensions rejected
    assert_errors(r#"fn main() { let b = 1.0 [m] < 2.0 [s] }"#, "dimensions");
    assert_errors(r#"fn main() { let b = 1.0 [m] == 2.0 [s] }"#, "dimensions");
    // Complex unit mismatches rejected
    assert_errors(r#"fn main() { let z = (1.0 + 2.0i) [V] + (3.0 + 4.0i) [A] }"#, "dimensions");
    // Valid derived unit identities (N == kg*m/s^2, J == N*m == W*s, Pa == N/m^2)
    assert_ok(
        r#"
fn main() {
    let f: float[N] = 2.0 [kg] * 9.81 [m/s^2]
    let work: float[J] = f * 3.0 [m]
    let power: float[W] = work / 2.0 [s]
    let p: float[Pa] = f / (0.5 [m] * 0.5 [m])
    let v: float[m/s] = sqrt(2.0 * 9.81 [m/s^2] * 10.0 [m])
    let t_k: float[K] = 25.0 [degC]
    print("${power} ${p} ${v} ${t_k}")
}
"#,
    );
}

#[test]
fn shape_and_matrix_torture_tests() {
    // Jagged matrix literal
    assert_errors(r#"fn main() { let M = [1.0, 2.0; 3.0] }"#, "jagged");
    // Heterogeneous array literal
    assert_errors(r#"fn main() { let v = [1.0, "two"] }"#, "type mismatch");
    // Mat * Vec inner dim mismatch
    assert_errors(
        r#"fn main() { let A = [1.0, 2.0; 3.0, 4.0]; let x = [1.0, 2.0, 3.0]; let y = A * x }"#,
        "matrix-vector",
    );
    // Mat * Mat inner dim mismatch
    assert_errors(
        r#"fn main() { let A = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]; let B = [1.0, 2.0; 3.0, 4.0]; let C = A * B }"#,
        "matrix multiplication",
    );
    // Linear solve row mismatch & non-matrix LHS
    assert_errors(
        r#"fn main() { let A = [1.0, 2.0; 3.0, 4.0]; let b = [1.0, 2.0, 3.0]; let x = A \ b }"#,
        "linear solve",
    );
    assert_errors(r#"fn main() { let x = 2.0 \ 4.0 }"#, "linear solve");
    // Dot & cross product shape mismatches
    assert_errors(
        r#"fn main() { let d = dot([1.0, 2.0], [1.0, 2.0, 3.0]) }"#,
        "shape",
    );
    assert_errors(
        r#"fn main() { let c = cross([1.0, 2.0], [3.0, 4.0]) }"#,
        "3-element",
    );
    // Indexing with wrong index type or indexing scalar
    assert_errors(r#"fn main() { let v = [1.0, 2.0]; let x = v["a"] }"#, "index");
    assert_errors(r#"fn main() { let x = 42[0] }"#, "cannot index");
    // Matrix transpose swaps dimensions `(2, 3).T * (2) -> (3)`
    assert_ok(
        r#"
fn main() {
    let A = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]
    let x = [1.0, 2.0]
    let y: Vec<float, 3> = A.T * x
    print("${y}")
}
"#,
    );
}

#[test]
fn int_and_float_vector_mixed_scalar_ops_rejected() {
    assert_errors(r#"fn main() { let v = [1, 2] * 2.5 }"#, "cannot");
    assert_errors(r#"fn main() { let v = [1.0, 2.0] * 2 }"#, "cannot");
    assert_errors(r#"fn main() { let v = [1, 2] .* [1.0, 2.0] }"#, "cannot");
    assert_errors(r#"fn main() { let v = [1.0, 2.0] / 2 }"#, "cannot");
    // Same-type scalar-vector ops work cleanly
    let checked = assert_ok(
        r#"
fn main() {
    let vi: Vec<int, 2> = 2 * [1, 2]
    let vf: Vec<float[m], 2> = 2.0 * [1.0, 2.0] [m]
    print("${vi} ${vf}")
}
"#,
    );
    assert_eq!(
        checked.symbols.iter().find(|s| s.name == "vi").unwrap().ty,
        Ty::Vec(Box::new(Ty::Int), sciscript_ty::ShapeDim::Const(2))
    );
}

// ============================================================================
// 6. Scoping, Shadowing, Duplicate Declarations, Cyclic Types & Fuzz Recovery
// ============================================================================

#[test]
fn scoping_shadowing_and_loop_isolation() {
    // Loop variable MUST NOT leak out of `for` loop
    assert_errors(
        r#"
fn main() {
    for i in 0..5 {
        print("${i}")
    }
    let leaked = i
}
"#,
        "undefined",
    );
    // Set-builder variable MUST NOT leak out of comprehension
    assert_errors(
        r#"
fn main() {
    let sq = [k * k | k in 0..5]
    let leaked = k
}
"#,
        "undefined",
    );
    // Inner block variable MUST NOT leak
    assert_errors(
        r#"
fn main() {
    {
        let inner = 10
    }
    let leaked = inner
}
"#,
        "undefined",
    );
    // Shadowing changes type cleanly without polluting outer scope
    assert_ok(
        r#"
fn main() {
    let x: int = 1
    {
        let x: str = "shadowed"
        let s: str = x + "!"
        print(s)
    }
    let n: int = x + 2
    print("${n}")
}
"#,
    );
}

#[test]
fn local_closure_shadows_top_level_function() {
    let checked = assert_ok(
        r#"
fn f(x: float) -> float { x + 1.0 }
fn main() {
    let f = |n: int| -> int { n * 2 }
    let r: int = f(21)
    print("${r}")
}
"#,
    );
    let top_f = checked
        .symbols
        .iter()
        .find(|s| s.name == "f" && s.kind == SymbolKind::Function)
        .unwrap();
    let local_f = checked
        .symbols
        .iter()
        .find(|s| s.name == "f" && s.kind == SymbolKind::Variable)
        .unwrap();
    assert_eq!(checked.references_of(top_f.id).len(), 0);
    assert_eq!(checked.references_of(local_f.id).len(), 1);
}

#[test]
fn cyclic_type_alias_and_malformed_inputs_never_panic() {
    let nasty_inputs = [
        "",
        "   \n\t\r\n  ",
        "type A = B\ntype B = A\nfn main() { let x: A = 1 }",
        "struct SelfRef { next: SelfRef }\nfn main() {}",
        "fn f(x: float) -> float { f(f(f(x))) }",
        "fn main() { (((((((((((((((((((1))))))))))))))))))) }",
        "fn main() { let x = \"unterminated ${1 + ",
        "fn main() { [1, 2; 3, ",
        "struct { x: }",
        "fn () -> {}",
        "let x = 1",
        "/// dangling doc comment with no item",
        "fn main() { 1 / 0; 1.0 / 0.0; 1 % 0 }",
        "fn main() { @@@ $$$ ### ~~~ }",
        "unit bad = 1 / 0\ndim D\nfn main() {}",
        "fn a(x: int) -> int { b(x) }\nfn b(x: int) -> int { a(x) }",
    ];
    for src in nasty_inputs {
        let _ = run_check(src);
    }
}

// ============================================================================
// 7. ODE Solver Type Checking & Removal of @derive(OdeState)
// ============================================================================

#[test]
fn ode_state_deriv_magic_type_is_removed() {
    assert_errors(
        r#"
struct State { x: float[m], v: float[m/s] }
fn rhs(t: float[s], s: State) -> State.deriv {
    State.deriv { x: s.v, v: 0.0 [m/s^2] }
}
"#,
        "unknown",
    );
}

#[test]
fn ode_solve_validates_rhs_y0_and_t_span() {
    // Valid Vec-based ODE returns `OdeSolution`
    let checked = assert_ok(
        r#"
use std.ode
fn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> { [y[1], -y[0]] }
fn main() {
    let sol = ode.solve(rhs, y0: [1.0, 0.0], t_span: (0.0 [s], 5.0 [s]))?
    let ts: Vec<float[s], ?> = sol.t
    let xs: Vec<float, ?> = sol.y[0]
    print("${ts.len()} ${xs[-1]}")
}
"#,
    );
    let sol = checked.symbols.iter().find(|s| s.name == "sol").unwrap();
    assert_eq!(sol.ty.to_string(), "OdeSolution");

    // Wrong arity
    assert_errors(
        r#"
use std.ode
fn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> { y }
fn main() { let sol = ode.solve(rhs, [1.0, 0.0]) }
"#,
        "expects 3 argument",
    );
    // Mismatched y0 length vs rhs Vec<float, 2>
    assert_errors(
        r#"
use std.ode
fn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> { y }
fn main() { let sol = ode.solve(rhs, y0: [1.0, 2.0, 3.0], t_span: (0.0 [s], 5.0 [s])) }
"#,
        "shape",
    );
    // Non-time t_span
    assert_errors(
        r#"
use std.ode
fn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> { y }
fn main() { let sol = ode.solve(rhs, y0: [1.0, 0.0], t_span: (0.0 [m], 5.0 [m])) }
"#,
        "(float[s], float[s])",
    );
    // Non-Vec y0 (generic const `N` inferred as `2` from `rhs`)
    assert_errors(
        r#"
use std.ode
fn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> { y }
fn main() { let sol = ode.solve(rhs, y0: 42.0, t_span: (0.0 [s], 5.0 [s])) }
"#,
        "Vec<float, 2>",
    );
}

#[test]
fn pipe_operator_checks_types_units_and_arity() {
    assert_ok(
        r#"
fn scale_len(d: float[m], k: float) -> float[m] = d * k
fn main() {
    let x: float[m] = 3.0 [m] |> scale_len(2.0)
    let y: float = 1.0 |> sin
}
"#,
    );
    assert_errors(
        r#"
fn add_two(a: float, b: float) -> float = a + b
fn main() {
    let bad = 1.0 |> add_two(2.0, 3.0)
}
"#,
        "argument",
    );
    assert_errors(
        r#"
fn need_meters(d: float[m]) -> float[m] = d
fn main() {
    let bad = 1.0 [s] |> need_meters
}
"#,
        "mismatch",
    );
}

#[test]
fn use_aliases_selective_imports_and_custom_units() {
    assert_ok(
        r#"
use std.consts as pc
use std.signal.{fft_mag}

unit knot = 1852.0 [m] / 3600.0 [s]
dim Speed = m/s

fn main() {
    let g: float[m/s^2] = pc.G_0
    let v: float[Speed] = 10.0 [knot]
    let s = fft_mag([1.0, 2.0, 3.0, 4.0])
}
"#,
    );
}
