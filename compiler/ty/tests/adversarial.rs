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
                source_path: None,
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
    // Mixed int/float branches widen cleanly to dimensionless float
    let checked = assert_ok(r#"fn main() { let x = if true { 1 } else { 2.0 } }"#);
    assert_eq!(
        checked.symbols.iter().find(|s| s.name == "x").unwrap().ty,
        Ty::float_dimless()
    );
    assert_errors(
        r#"fn main() { let x = if true { 1 } else { "two" } }"#,
        "type mismatch",
    );
    assert_errors(
        r#"fn main() { let x = if true { 1 } else { 2.0 [m] } }"#,
        "physical units",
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
fn int_and_float_interop_and_container_boundaries() {
    // Mixed scalar/vector ops, mixed literals, int/int -> float, and bidirectional container literals
    let checked = assert_ok(
        r#"
use std.stats

struct Pt { x: float, y: float }

fn take_f(x: float) -> float = x * 2
fn take_vf(v: Vec<float, 3>) -> float = sum(v)
fn take_mf(m: Mat<float, 2, 2>) -> float = sum(m)
fn ret_int_as_float(n: int) -> float { n }

fn main() {
    let n = 5
    let a: float = n
    let b: float = 5 / 2
    let c: float = 5 * 1.2
    let d: float[m/s^2] = 2 * 9.81 [m/s^2]
    let e: float[m] = 10.0 [m] / 2
    let inv: float[s^-1] = 1 / 2.0 [s]
    let unit_int: float[m] = 5 [m]
    let cmp1: bool = 1 == 1.0 && 2 < 2.5 && 3.0 >= 3
    let v1: Vec<float, 2> = [1, 2] * 2.5
    let v2: Vec<float, 2> = [1.0, 2.0] * 2
    let v3: Vec<float, 2> = [1, 2] .* [1.0, 2.0]
    let v4: Vec<float, 2> = [1.0, 2.0] / 2
    let v5: Vec<float, 2> = [1, 2] / 2
    let v6: Vec<float, 3> = [1, 2.5, 3]
    let v7: Vec<float, ?> = [1, 2, 3]
    let vi: Vec<int, 2> = 2 * [1, 2]
    let vf: Vec<float[m], 2> = 2 * [1.0, 2.0] [m]
    let M1: Mat<float, 2, 2> = [1, 2; 3.5, 4]
    let M2: Mat<float, 2, 2> = [1, 2; 3, 4]
    let p = Pt { x: 1, y: n }
    let tup: (float, float) = (1, n)
    let r1 = take_f(n)
    let r2 = take_vf([1, 2, 3])
    let r3 = take_mf([1, 2; 3, 4])
    let r4 = stats.mean([1, 2, 3])
    let r5 = sin(0) + cos(n) + sqrt(4)
    let r6 = linspace(0, 10.5, 5)
    let r7 = ret_int_as_float(n)
    let _ = (a, b, c, d, e, inv, unit_int, cmp1, v1, v2, v3, v4, v5, v6, v7, vi, vf, M1, M2, p, tup, r1, r2, r3, r4, r5, r6, r7)
}
"#,
    );
    assert_eq!(
        checked.symbols.iter().find(|s| s.name == "vi").unwrap().ty,
        Ty::Vec(Box::new(Ty::Int), sciscript_ty::ShapeDim::Const(2))
    );
    assert_eq!(
        checked.symbols.iter().find(|s| s.name == "b").unwrap().ty,
        Ty::float_dimless()
    );

    // Existing Vec<int> / Mat<int> variables MUST NOT implicitly coerce to Vec<float> / Mat<float>
    assert_errors(
        r#"
fn take_vf(v: Vec<float, 2>) {}
fn main() {
    let vi = [1, 2]
    take_vf(vi)
}
"#,
        "type mismatch",
    );
    assert_errors(
        r#"
fn main() {
    let vi = [1, 2]
    let vf: Vec<float, 2> = vi
}
"#,
        "type mismatch",
    );
    assert_errors(
        r#"
fn take_mf(m: Mat<float, 2, 2>) {}
fn main() {
    let mi = [1, 2; 3, 4]
    take_mf(mi)
}
"#,
        "type mismatch",
    );
    assert_errors(
        r#"
use std.stats
fn main() {
    let vi = [1, 2, 3]
    let _ = stats.mean(vi)
}
"#,
        "type mismatch",
    );

    // Narrowing float -> int and dimensional mismatches with int remain rejected
    assert_errors("fn main() { let n: int = 5 / 2 }", "type mismatch");
    assert_errors("fn main() { var n = 10\n n /= 2 }", "type mismatch");
    assert_errors("fn main() { var n = 1\n n += 0.5 }", "type mismatch");
    assert_errors("fn main() { let x: float[m] = 5 }", "physical units");
    assert_errors("fn main() { let x = 5 + 1.0 [m] }", "dimensions");
    assert_errors("fn main() { let b = 5 < 1.0 [m] }", "dimensions");
    assert_errors("fn main() { let v = [1, 2.0 [m]] }", "physical units");
    assert_errors(
        "fn main() { let v: Vec<float[m], 2> = [1, 2] }",
        "type mismatch",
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
    // Comprehension variable MUST NOT leak out of comprehension
    assert_errors(
        r#"
fn main() {
    let sq = [for k in 0..5 { k * k }]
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
    let sol = ode.solve(rhs, y0: [1.0, 0.0], t_span: (0.0 [s], 5.0 [s]))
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

#[test]
fn strict_imports_enforced_consistently_for_stdlib() {
    // 1. Unimported stdlib module is rejected (no implicit std.* prelude)
    assert_errors(
        r#"
fn main() {
    let f = plot.figure()
}
"#,
        "E0202",
    );
    assert_errors(
        r#"
fn main() {
    let g = consts.G_0
}
"#,
        "E0202",
    );
    // Unimported stdlib extern type is rejected
    assert_errors(
        r#"
fn accept(f: Figure) {}
fn main() {}
"#,
        "E0208",
    );

    // 2. Selective braced import `use std.consts.{G_0}` does NOT bind `consts`
    assert_errors(
        r#"
use std.consts.{G_0}
fn main() {
    let a = G_0
    let b = consts.C
}
"#,
        "E0202",
    );

    // 3. Single-item import `use std.plot.figure` does NOT bind `plot`
    assert_errors(
        r#"
use std.plot.figure
fn main() {
    let f1 = figure()
    let f2 = plot.figure()
}
"#,
        "E0202",
    );

    // 4. Module alias `use std.consts as c` binds ONLY `c`, not `consts`
    assert_errors(
        r#"
use std.consts as c
fn main() {
    let a = c.G_0
    let b = consts.G_0
}
"#,
        "E0202",
    );

    // 5. Unknown item in selective import is rejected
    assert_errors(
        r#"
use std.consts.{NONEXISTENT}
fn main() {}
"#,
        "E0202",
    );
    assert_errors(
        r#"
use std.plot.nonexistent_fn
fn main() {}
"#,
        "E0202",
    );

    // 6. Whole-module import `use std.plot` scopes types under `plot.Figure`, NOT bare `Figure`
    assert_errors(
        r#"
use std.plot
fn inspect(f: Figure) {}
fn main() {}
"#,
        "E0208",
    );

    // 7. Qualified module types (`plot.Figure`, aliased `plt.Figure`), `{self, ...}`,
    //    single-item alias, and explicit selective type imports all work cleanly
    assert_ok(
        r#"
use std.consts.{self, G_0}
use std.plot as plt
use std.plot.figure as make_fig
use std.plot.{Axes}

fn inspect_fig(f: plt.Figure) {}
fn inspect_ax(a: Axes) {}

fn main() {
    let g1: float[m/s^2] = G_0
    let c1: float[m/s] = consts.C
    let f: plt.Figure = make_fig(title: "Strict")
    let a: Axes = f.axes()
    inspect_fig(f)
    inspect_ax(a)
}
"#,
    );
}

#[test]
fn static_impl_methods_checked_for_structs_and_extern_types() {
    // 1. Static method on user struct works via `Vec2.origin()`, instance method via `v.norm_sq()`
    assert_ok(
        r#"
struct Vec2 { x: float, y: float }

impl Vec2 {
    pub fn origin() -> Self {
        Vec2 { x: 0.0, y: 0.0 }
    }
    pub fn norm_sq(self) -> float {
        self.x^2 + self.y^2
    }
}

fn main() {
    let o: Vec2 = Vec2.origin()
    let d: float = o.norm_sq()
}
"#,
    );

    // 2. Calling a static method on an instance is rejected
    assert_errors(
        r#"
struct Vec2 { x: float, y: float }
impl Vec2 {
    pub fn origin() -> Self { Vec2 { x: 0.0, y: 0.0 } }
}
fn main() {
    let o = Vec2.origin()
    let bad = o.origin()
}
"#,
        "must be called on type",
    );

    // 3. Calling an instance method statically on a type is rejected
    assert_errors(
        r#"
struct Vec2 { x: float, y: float }
impl Vec2 {
    pub fn norm_sq(self) -> float { self.x^2 + self.y^2 }
}
fn main() {
    let bad = Vec2.norm_sq()
}
"#,
        "cannot be called statically",
    );
}

#[test]
fn indexing_slicing_unary_casts_and_control_flow_conditions() {
    // Valid slices, 2D matrix indexing, unary ops, casts, bytes, complex, enums, traits
    assert_ok(
        r#"
enum Mode { Idle, Active(float) }
trait Metric { fn value(self) -> float }

fn main() {
    let v = [1.0, 2.0, 3.0, 4.0]
    let s1 = v[0..2]
    let s2 = v[..2]
    let s3 = v[1..]
    let s4 = v[..]
    let M: Mat<float, 2, 2> = [1.0, 2.0; 3.0, 4.0]
    let elem: float = M[0, 1]
    let row = M[0, ..]
    let b: bool = !false
    let bits: int = ~7
    let n: int = (3.7 as int)
    let f: float = (n as float)
    let raw = b"hello"
    let blen: int = raw.len()
    let z = 3.0 + 4.0i
    let zr: float = z.re
    let zi: float = z.im
    let zmag: float = abs(z)
    let filt = [for i in 0..=6 if i % 2 == 0 { i * 2 }]
    assert b
}
"#,
    );

    // Non-int slice bounds & non-indexable scalar
    assert_errors("fn main() { let v = [1.0, 2.0]\n let _ = v[0.5..1] }", "int");
    assert_errors("fn main() { let v = [1.0, 2.0]\n let _ = v[0..1.5] }", "int");
    assert_errors("fn main() { let v = [1.0, 2.0]\n let _ = v[1.5] }", "int");
    assert_errors("fn main() { let x = 42\n let _ = x[0] }", "index");

    // Invalid unary operators & invalid casts
    assert_errors("fn main() { let _ = !42 }", "cannot apply");
    assert_errors("fn main() { let _ = ~1.5 }", "cannot apply");
    assert_errors("fn main() { let _ = -\"abc\" }", "cannot apply");
    assert_errors("fn main() { let _ = \"abc\" as float }", "cast");

    // Non-bool conditions & bad set-builder / for / const-field / fn assignment
    assert_errors("fn main() { if 42 { print(1) } }", "bool");
    assert_errors("fn main() { while 1 { break } }", "bool");
    assert_errors("fn main() { assert 123 }", "bool");
    assert_errors("fn main() { for x in 42 { print(x) } }", "iter");
    assert_errors("fn main() { let _ = [for x in 42 { x }] }", "iter");
    assert_errors("fn main() { let _ = [for i in 0..5 if i + 1 { i }] }", "bool");
    assert_errors(
        "const V: Vec<float, 2> = [1.0, 2.0]\nfn main() { V[0] = 3.0 }",
        "const",
    );
    assert_errors("fn foo() {}\nfn main() { foo = 1 }", "function");
}

#[test]
fn broadcast_matrices_builtins_and_autodiff_validation() {
    // Valid scalar-op-vec, mat-op-mat broadcast, cross, ones/zeros/linspace, ad.deriv/ad.grad
    assert_ok(
        r#"
use std.ad
fn f(x: float) -> float = sin(x)
fn g(v: Vec<float, 2>) -> float = dot(v, v)
fn main() {
    let v = [1.0, 2.0, 3.0]
    let w = [4.0, 5.0, 6.0]
    let sv1 = 2.0 .+ v
    let sv2 = 2.0 .- v
    let sv3 = 2.0 .* v
    let sv4 = 2.0 ./ v
    let A = [1.0, 2.0; 3.0, 4.0]
    let B = [5.0, 6.0; 7.0, 8.0]
    let C = A .+ B
    let D = A .* B
    let E = A + B
    let F = A - B
    let cr = cross(v, w)
    let o = ones(4)
    let z = zeros(4)
    let ls = linspace(0.0 [m], 10.0 [m], 5)
    let sb = sin.(v)
    let df = ad.deriv(f, 1.0)
    let gv = ad.grad(g, [1.0, 2.0])
}
"#,
    );

    // Shape mismatches on matrices & broadcast ops
    assert_errors(
        "fn main() { let A = [1.0, 2.0; 3.0, 4.0]\n let B = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]\n let _ = A + B }",
        "shape",
    );
    assert_errors(
        "fn main() { let A = [1.0, 2.0; 3.0, 4.0]\n let B = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]\n let _ = A .+ B }",
        "shape",
    );
    // Builtin argument errors
    assert_errors("fn main() { let _ = 1.0 % \"x\" }", "cannot apply");
    assert_errors("fn main() { let _ = \"a\" ^ 2 }", "cannot apply");
    assert_errors("fn main() { let _ = \"a\" .+ 1.0 }", "cannot apply");
    assert_errors("fn main() { let _ = sin.([1.0, 2.0] [m]) }", "mismatch");
    assert_errors("fn main() { let _ = sin.(42) }", "non-tensor");
    assert_errors("fn main() { let _ = cross([1.0, 2.0], [3.0, 4.0]) }", "3");
    assert_errors("fn main() { let _ = zeros(\"bad\") }", "int");
    assert_errors("fn main() { let _ = linspace(0.0 [m], 1.0 [s], 5) }", "mismatch");
    assert_errors("fn main() { let _ = sum(42) }", "Vec");
    assert_errors("fn main() { let _ = dot([1.0, 2.0], [1.0, 2.0, 3.0]) }", "shape");
    // ad.deriv / ad.grad error validation
    assert_errors("use std.ad\nfn main() { let _ = ad.deriv(123, 1.0) }", "function");
    assert_errors("use std.ad\nfn f(x: float) -> float = x\nfn main() { let _ = ad.deriv(f) }", "argument");
}

#[test]
fn matrix_scalar_ops_unit_annotation_errors_and_builtin_diagnostics() {
    // Valid matrix-scalar ops, complex unit annotations, tensor type annotations, struct field reordering
    assert_ok(
        r#"
struct Pair { a: float, b: int }
fn add(x: float, y: float) -> float = x + y
fn main() {
    let M = [1.0, 2.0; 3.0, 4.0]
    let m1 = M * 2.0
    let m2 = 2.0 * M
    let m3 = M / 2.0
    let m4 = M .+ 1.0
    let m5 = 1.0 .+ M
    let m6 = M .* 3.0
    let m7 = 3.0 .* M
    let p = Pair { b: 2, a: 1.0 }
    let r = add(y: 2.0, x: 1.0)
    let c: complex[V] = 1.0 [V] + 2.0i [V]
    let _ = c.re
}
"#,
    );

    // Type annotation & unit conversion errors
    assert_errors("fn main() { let x: str[m] = \"a\" }", "non-numeric");
    assert_errors("fn main() { let x: float[furlong] = 1.0 }", "unknown physical unit");
    assert_errors("fn main() { let _ = \"a\" in [m] }", "cannot apply unit conversion");
    assert_errors("fn main() { let _ = 1.0 [m] in [furlong] }", "unknown physical unit");

    // Matrix broadcast comparison shape mismatch & unknown named argument
    assert_errors(
        "fn main() { let A = [1.0, 2.0; 3.0, 4.0]\n let B = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]\n let _ = A .== B }",
        "shape",
    );
    assert_errors(
        "fn add(x: float, y: float) -> float = x + y\nfn main() { let _ = add(1.0, bogus: 2.0) }",
        "unknown named argument",
    );

    // Unknown field on extern type & invalid assignment target
    assert_errors(
        "use std.ode\nfn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> { y }\nfn main() { let sol = ode.solve(rhs, y0: [1.0, 0.0], t_span: (0.0 [s], 1.0 [s]))\n let _ = sol.nope }",
        "unknown field",
    );
    assert_errors("fn main() { (1 + 2) = 3 }", "invalid assignment");

    // Builtin type & arity errors across dot, cross, linspace, sqrt, abs, norm, min, max, ones
    assert_errors("fn main() { let _ = dot(1, 2) }", "dot");
    assert_errors("fn main() { let _ = dot([1.0]) }", "argument");
    assert_errors("fn main() { let _ = cross(1, 2) }", "cross");
    assert_errors("fn main() { let _ = cross([1.0, 2.0, 3.0]) }", "argument");
    assert_errors("fn main() { let _ = linspace(0.0, 1.0, 2.5) }", "int");
    assert_errors("fn main() { let _ = linspace(0.0, 1.0) }", "argument");
    assert_errors("fn main() { let _ = sqrt(\"x\") }", "numeric");
    assert_errors("fn main() { let _ = sqrt(1.0, 2.0) }", "argument");
    assert_errors("fn main() { let _ = abs(\"x\") }", "numeric");
    assert_errors("fn main() { let _ = abs(1.0, 2.0) }", "argument");
    assert_errors("fn main() { let _ = norm(42) }", "Vec");
    assert_errors("fn main() { let _ = norm() }", "argument");
    assert_errors("fn main() { let _ = ones(\"x\") }", "int");

    // Binary operator error formatting for remaining operators
    for expr in [
        "\"a\" - 1",
        "\"a\" * 1",
        "\"a\" / 1",
        "\"a\" .- 1",
        "\"a\" .* 1",
        "\"a\" ./ 1",
        "\"a\" .^ 1",
        "\"a\" < 1",
        "\"a\" <= 1",
        "\"a\" > 1",
        "\"a\" >= 1",
        "\"a\" .< 1",
        "\"a\" .<= 1",
        "\"a\" .> 1",
        "\"a\" .>= 1",
        "\"a\" .== 1",
        "\"a\" .!= 1",
        "\"a\" && true",
        "\"a\" || true",
    ] {
        assert_errors(&format!("fn main() {{ let _ = {expr} }}"), "cannot apply");
    }
}

#[test]
fn mut_parameter_call_site_enforcement_and_copy_deepcopy_builtins() {
    // 1. Passing immutable `let` binding to `mut` parameter is rejected with E0206
    assert_errors(
        r#"
fn bump(mut v: Vec<float, ?>) {
    v[0] = 1.0
}
fn main() {
    let a = [0.0, 0.0]
    bump(a)
}
"#,
        "E0206",
    );

    // 2. Passing a field of an immutable `let` struct to `mut` parameter is rejected with E0206
    assert_errors(
        r#"
struct Boxed { data: Vec<float, ?> }
fn bump(mut v: Vec<float, ?>) { v[0] = 1.0 }
fn main() {
    let b = Boxed { data: [0.0] }
    bump(b.data)
}
"#,
        "E0206",
    );

    // 3. Calling a `mut self` method on an immutable `let` binding is rejected with E0206
    assert_errors(
        r#"
struct Acc { total: float }
impl Acc {
    fn add(mut self, x: float) { self.total += x }
}
fn main() {
    let a = Acc { total: 0.0 }
    a.add(1.0)
}
"#,
        "E0206",
    );

    // 4. Passing `var`, forwarding `mut` param, `copy(a)`, `deepcopy(a)`, and `mut self` on `var` all succeed
    assert_ok(
        r#"
struct Body {
    pos: Vec<float[m], 3>,
    mass: float[kg],
}
impl Body {
    fn shift(mut self, dx: float[m]) {
        self.pos[0] = self.pos[0] + dx
    }
}
fn step(mut v: Vec<float[m], ?>) {
    v[0] = 1.0 [m]
}
fn forward(mut v: Vec<float[m], ?>) {
    step(v)
}
fn main() {
    let ro = [0.0, 0.0, 0.0] [m]
    var rw = copy(ro)
    step(rw)
    forward(rw)
    step(copy(ro))
    var b = Body { pos: [1.0, 2.0, 3.0] [m], mass: 5.0 [kg] }
    b.shift(2.0 [m])
    let b2: Body = copy(b)
    let b3: Body = deepcopy(b)
    let m: Mat<float, ?, ?> = zeros(4, 4)
    let o: Mat<float, ?, ?> = ones(2, 3)
    let _ = (b2, b3, m, o)
}
"#,
    );

    // 5. Wrong arity for copy / deepcopy rejected
    assert_errors("fn main() { let _ = copy() }", "argument");
    assert_errors("fn main() { let _ = deepcopy(1, 2) }", "argument");

    // 6. `@drop("sym")` on `extern type` is recorded in `CheckedProgram`
    let src = r#"
@drop("res_free")
pub extern type Resource
fn main() {}
"#;
    let (prog, p_diags) = parse(FileId(0), src);
    assert!(!p_diags.has_errors(), "parse errors: {:?}", p_diags.items());
    let (checked, t_diags) = sciscript_ty::check(&prog);
    assert!(
        !t_diags.has_errors(),
        "unexpected errors: {:?}",
        t_diags.items()
    );
    assert_eq!(
        checked
            .extern_types
            .get("Resource")
            .and_then(|e| e.drop_sym.as_deref()),
        Some("res_free")
    );
}

#[test]
fn dynamic_to_fixed_shape_narrowing_rejected_and_widening_allowed() {
    // Exact reproduction of `examples/test.sci`: catches E0206, E0306, AND E0307 simultaneously!
    let test_sci_let = r#"
fn main() {
    let a: Vec<float, ?> = [1.0, 2.2]
    function(a)
    print(a)
}

fn function(mut a: Vec<float, 1>) {
    a[0] = 2.0
    a[2] = 3.0
}
"#;
    let (prog, _) = parse(FileId(0), test_sci_let);
    let (_, diags) = sciscript_ty::check(&prog);
    let rendered: Vec<String> = diags
        .items()
        .iter()
        .map(|d| format!("{:?}: {}", d.code, d.message))
        .collect();
    assert!(
        rendered.iter().any(|s| s.contains("E0206")),
        "expected E0206 (let -> mut), got: {rendered:?}"
    );
    assert!(
        rendered.iter().any(|s| s.contains("E0306")),
        "expected E0306 (Vec<float, ?> -> Vec<float, 1>), got: {rendered:?}"
    );
    assert!(
        rendered.iter().any(|s| s.contains("E0307")),
        "expected E0307 (index 2 out of bounds for length 1), got: {rendered:?}"
    );

    // Dynamic Vec -> fixed Vec in arg, let-annotation, reassignment, return, struct field, tuple, cross
    assert_errors(
        r#"
fn take3(v: Vec<float, 3>) {}
fn main() {
    let d: Vec<float, ?> = [1.0, 2.0, 3.0]
    take3(d)
}
"#,
        "E0306",
    );
    assert_errors(
        r#"
fn main() {
    let d: Vec<float, ?> = [1.0, 2.0]
    let f: Vec<float, 2> = d
}
"#,
        "E0306",
    );
    assert_errors(
        r#"
fn main() {
    var f: Vec<float, 2> = [1.0, 2.0]
    var d: Vec<float, ?> = [3.0, 4.0]
    f = d
}
"#,
        "E0306",
    );
    assert_errors(
        r#"
fn narrow(d: Vec<float, ?>) -> Vec<float, 2> { d }
"#,
        "E0306",
    );
    assert_errors(
        r#"
struct S { v: Vec<float, 3> }
fn main() {
    let d: Vec<float, ?> = [1.0, 2.0, 3.0]
    let _ = S { v: d }
}
"#,
        "E0306",
    );
    assert_errors(
        r#"
fn take_pair(p: (Vec<float, 2>, int)) {}
fn main() {
    let d: Vec<float, ?> = [1.0, 2.0]
    take_pair((d, 1))
}
"#,
        "E0306",
    );
    assert_errors(
        r#"
fn main() {
    let d: Vec<float, ?> = [1.0, 2.0, 3.0]
    let _ = cross(d, [1.0, 0.0, 0.0])
}
"#,
        "E0306",
    );

    // Dynamic Mat -> fixed Mat (both axes or single axis)
    assert_errors(
        r#"
fn take22(m: Mat<float, 2, 2>) {}
fn main() {
    let m: Mat<float, ?, ?> = [1.0, 2.0; 3.0, 4.0]
    take22(m)
}
"#,
        "E0306",
    );
    assert_errors(
        r#"
fn take22(m: Mat<float, 2, 2>) {}
fn main() {
    let m: Mat<float, 2, ?> = [1.0, 2.0; 3.0, 4.0]
    take22(m)
}
"#,
        "E0306",
    );

    // Runtime-length `zeros(n)` is dynamic and cannot narrow to fixed `Vec<float, 3>`
    assert_errors(
        r#"
fn take3(v: Vec<float, 3>) {}
fn main() {
    let n = 3
    let v = zeros(n)
    take3(v)
}
"#,
        "E0306",
    );

    // `if` branch joining fixed + dynamic widens to dynamic and cannot narrow to fixed
    assert_errors(
        r#"
fn take2(v: Vec<float, 2>) {}
fn main() {
    let d: Vec<float, ?> = [1.0, 2.0]
    let picked = if true { [1.0, 2.0] } else { d }
    take2(picked)
}
"#,
        "E0306",
    );

    // Widening fixed -> dynamic and constant-length zeros/ones/linspace ARE allowed
    assert_ok(
        r#"
fn take_dyn_v(v: Vec<float, ?>) {}
fn take_dyn_m(m: Mat<float, ?, ?>) {}
fn take_pair(p: (Vec<float, ?>, int)) {}
fn take3(v: Vec<float, 3>) {}
fn take23(m: Mat<float, 2, 3>) {}

fn main() {
    let v3: Vec<float, 3> = zeros(3)
    let o3: Vec<float, 3> = ones(3)
    let l3: Vec<float, 3> = linspace(0.0, 1.0, 3)
    let m23: Mat<float, 2, 3> = zeros(2, 3)
    take3(v3)
    take3(o3)
    take3(l3)
    take23(m23)
    take_dyn_v(v3)
    take_dyn_m(m23)
    take_pair((v3, 7))
}
"#,
    );
}

#[test]
fn compile_time_bounds_index_arity_masks_dims_and_square_solve_checked() {
    // Out-of-bounds positive & negative constant indices on Vec
    assert_errors("fn main() { let v = [1.0]; let _ = v[1] }", "E0307");
    assert_errors("fn main() { let v = [1.0]; let _ = v[2] }", "E0307");
    assert_errors("fn main() { let v = [1.0]; let _ = v[-2] }", "E0307");
    assert_errors("fn main() { let v: Vec<float, 0> = []; let _ = v[0] }", "E0307");
    assert_errors("fn main() { let v: Vec<float, 0> = []; let _ = v[-1] }", "E0307");
    assert_errors(
        "const K: int = 5\nfn main() { let v = [1.0, 2.0]; let _ = v[K] }",
        "E0307",
    );
    assert_errors("fn main() { let v = [1.0, 2.0]; let _ = v[1 + 1] }", "E0307");

    // Out-of-bounds constant indices on Mat
    assert_errors(
        "fn main() { let M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]; let _ = M[2, 0] }",
        "E0307",
    );
    assert_errors(
        "fn main() { let M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]; let _ = M[-3, 0] }",
        "E0307",
    );
    assert_errors(
        "fn main() { let M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]; let _ = M[0, 3] }",
        "E0307",
    );
    assert_errors(
        "fn main() { let M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]; let _ = M[0, -4] }",
        "E0307",
    );

    // Out-of-bounds & inverted slices
    assert_errors("fn main() { let v = [1.0, 2.0, 3.0]; let _ = v[0..=3] }", "E0307");
    assert_errors("fn main() { let v = [1.0, 2.0, 3.0]; let _ = v[2..1] }", "E0307");
    assert_errors("fn main() { let v = [1.0, 2.0, 3.0]; let _ = v[-5..1] }", "E0307");

    // Wrong index arity on Vec & Mat
    assert_errors("fn main() { let v = [1.0, 2.0]; let _ = v[0, 1] }", "E0306");
    assert_errors("fn main() { let M = [1.0, 2.0; 3.0, 4.0]; let _ = M[0] }", "E0306");
    assert_errors(
        "fn main() { let M = [1.0, 2.0; 3.0, 4.0]; let _ = M[0, 1, 2] }",
        "E0306",
    );

    // Boolean mask length mismatch & correct Vec return type
    assert_errors(
        "fn main() { let v = [1.0, 2.0, 3.0]; let m = [true, false]; let _ = v[m] }",
        "E0306",
    );
    assert_errors(
        "fn main() { let v = [1.0, 2.0]; let m = [true, false]; let s: float = v[m] }",
        "E0204",
    );

    // Negative / invalid tensor dimensions & non-square linear solve
    assert_errors("fn main() { let _ = zeros(-1) }", "E0301");
    assert_errors("fn main() { let _ = ones(-2, 3) }", "E0301");
    assert_errors("fn main() { let _ = linspace(0.0, 1.0, -4) }", "E0301");
    assert_errors("fn f(v: Vec<float, UnknownDim>) {}", "E0301");
    assert_errors("fn f(m: Mat<float, 2>) {}", "E0301");
    assert_errors("fn main() { let _ = ['a', 'b'; 'c', 'd'] }", "E0301");
    assert_errors("fn main() { let _ = ['a', 'b'] + ['c'] }", "E0304");
    assert_errors("fn main() { let _ = ['a', 'b'] - ['c', 'd'] }", "E0204");
    assert_errors(
        "fn main() { let A = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]; let _ = A \\ [1.0, 2.0] }",
        "E0305",
    );

    // Valid edge indices & slices pass
    assert_ok(
        r#"
fn main() {
    let v = [10.0, 20.0, 30.0]
    let a = v[0]
    let b = v[2]
    let c = v[-1]
    let d = v[-3]
    let s1 = v[0..3]
    let s2 = v[0..=2]
    let mask = v .> 15.0
    let filtered: Vec<float, ?> = v[mask]
    let M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]
    let e1 = M[1, 2]
    let e2 = M[-2, -3]
    let row0: Vec<float, 3> = M[0, ..]
    let col1: Vec<float, 2> = M[.., 1]
    let _ = (a, b, c, d, s1, s2, filtered, e1, e2, row0, col1)
}
"#,
    );
}

#[test]
fn all_let_to_mut_aliasing_bypasses_rejected() {
    // 1. `var b = a` aliasing immutable `let` vector/matrix/struct
    assert_errors(
        r#"
fn main() {
    let a = [1.0, 2.0]
    var b = a
}
"#,
        "E0206",
    );
    // 2. `var b = a` aliasing non-`mut` parameter
    assert_errors(
        r#"
fn sneak(a: Vec<float, ?>) {
    var b = a
    b[0] = 99.0
}
"#,
        "E0206",
    );
    // 3. Reassigning mutable `var` to immutable `let` reference
    assert_errors(
        r#"
fn main() {
    let ro = [1.0, 2.0]
    var rw = [3.0, 4.0]
    rw = ro
}
"#,
        "E0206",
    );
    // 4. Pipe operator passing immutable `let` to `mut` param
    assert_errors(
        r#"
fn mutate(mut v: Vec<float, ?>) { v[0] = 1.0 }
fn main() {
    let a = [0.0, 0.0]
    a |> mutate
}
"#,
        "E0206",
    );
    // 5. Closure with `mut` parameter called with `let`
    assert_errors(
        r#"
fn main() {
    let f = |mut v: Vec<float, ?>| { v[0] = 1.0 }
    let a = [0.0]
    f(a)
}
"#,
        "E0206",
    );
    // 6. Function value alias with `mut` parameter called with `let`
    assert_errors(
        r#"
fn mutate(mut v: Vec<float, ?>) { v[0] = 1.0 }
fn main() {
    let g = mutate
    let a = [0.0]
    g(a)
}
"#,
        "E0206",
    );
    // 7. Generic user function enforces both `mut` and matching `const N`
    assert_errors(
        r#"
fn scale<const N: int>(mut v: Vec<float, N>) { v[0] = 1.0 }
fn main() {
    let a = [1.0, 2.0]
    scale(a)
}
"#,
        "E0206",
    );
    assert_errors(
        r#"
fn pair_same<const N: int>(a: Vec<float, N>, b: Vec<float, N>) {}
fn main() {
    pair_same([1.0, 2.0], [1.0, 2.0, 3.0])
}
"#,
        "E0304",
    );
    // 8. Scalars and explicit `copy` are still allowed!
    assert_ok(
        r#"
fn main() {
    let n = 5
    var m = n
    m += 1
    let s = "hello"
    var s2 = s
    s2 = "world"
    let ro = [1.0, 2.0]
    var rw = copy(ro)
    rw[0] = 9.0
    var rw2 = [0.0, 0.0]
    rw2 = copy(ro)
}
"#,
    );
}

#[test]
fn autodiff_rejects_non_differentiable_targets_and_bodies() {
    // 1. Extern function passed directly to ad.deriv
    assert_errors(
        r#"
use std.ad
@link_name("sci_floor")
extern "C" fn raw_floor(x: float) -> float

fn main() {
    let _ = ad.deriv(raw_floor, 1.5)
}
"#,
        "E0211",
    );

    // 2. Function-typed parameter passed to ad.deriv
    assert_errors(
        r#"
use std.ad
fn apply(f: fn(float) -> float, x: float) -> float {
    ad.deriv(f, x)
}
"#,
        "E0211",
    );

    // 3. Local variable aliasing a top-level function
    assert_errors(
        r#"
use std.ad
fn sq(x: float) -> float = x * x
fn main() {
    let g = sq
    let _ = ad.deriv(g, 2.0)
}
"#,
        "E0211",
    );

    // 4. Inline closure passed to ad.deriv
    assert_errors(
        r#"
use std.ad
fn main() {
    let _ = ad.deriv(|x: float| -> float { x * x }, 2.0)
}
"#,
        "E0211",
    );

    // 5. Wrong parameter count or non-scalar parameter/return types
    assert_errors(
        r#"
use std.ad
fn two(x: float, y: float) -> float = x + y
fn main() { let _ = ad.deriv(two, 1.0) }
"#,
        "E0211",
    );
    assert_errors(
        r#"
use std.ad
fn zero() -> float = 1.0
fn main() { let _ = ad.deriv(zero, 1.0) }
"#,
        "E0211",
    );
    assert_errors(
        r#"
use std.ad
fn takes_vec(v: Vec<float, 2>) -> float = dot(v, v)
fn main() { let _ = ad.deriv(takes_vec, [1.0, 2.0]) }
"#,
        "E0211",
    );
    assert_errors(
        r#"
use std.ad
fn ret_int(x: float) -> int = 1
fn main() { let _ = ad.deriv(ret_int, 1.0) }
"#,
        "E0211",
    );
    assert_errors(
        r#"
use std.ad
fn ret_void(x: float) {}
fn main() { let _ = ad.deriv(ret_void, 1.0) }
"#,
        "E0211",
    );
    assert_errors(
        r#"
use std.ad
fn gen_id<T>(x: float) -> float = x
fn main() { let _ = ad.deriv(gen_id, 1.0) }
"#,
        "E0211",
    );

    // 6. Non-differentiable builtins (floor, ceil, round) on active x
    assert_errors(
        r#"
use std.ad
fn f(x: float) -> float = floor(x)
fn main() { let _ = ad.deriv(f, 1.5) }
"#,
        "E0211",
    );
    assert_errors(
        r#"
use std.ad
fn f(x: float) -> float = ceil(x) + 1.0
fn main() { let _ = ad.deriv(f, 1.5) }
"#,
        "E0211",
    );
    assert_errors(
        r#"
use std.ad
fn f(x: float) -> float = round(x)
fn main() { let _ = ad.deriv(f, 1.5) }
"#,
        "E0211",
    );

    // 7. Extern function called inside f with active x
    assert_errors(
        r#"
use std.ad
@link_name("sci_floor")
extern "C" fn raw_floor(x: float) -> float
fn f(x: float) -> float = raw_floor(x) * 2.0
fn main() { let _ = ad.deriv(f, 1.5) }
"#,
        "E0211",
    );

    // 8. Helper user function, structs, container mutation, and comprehensions are now differentiable!
    assert_ok(
        r#"
use std.ad
fn helper(u: float) -> float = u * u
fn f(x: float) -> float = helper(x)
fn main() { let _ = ad.deriv(f, 2.0) }
"#,
    );

    // 9. Remainder operator `%` and cast to `int` on active x
    assert_errors(
        r#"
use std.ad
fn f(x: float) -> float = x % 2.0
fn main() { let _ = ad.deriv(f, 3.5) }
"#,
        "E0211",
    );
    assert_errors(
        r#"
use std.ad
fn f(x: float) -> float {
    let n = x as int
    return n as float
}
fn main() { let _ = ad.deriv(f, 3.5) }
"#,
        "E0211",
    );

    // 10. Pipe into non-differentiable builtin
    assert_errors(
        r#"
use std.ad
fn f(x: float) -> float = x |> floor
fn main() { let _ = ad.deriv(f, 1.5) }
"#,
        "E0211",
    );

    // 11. Loop-carried indirect activity into a non-differentiable call
    assert_errors(
        r#"
use std.ad
fn f(x: float) -> float {
    var a = 0.0
    var b = 0.0
    for i in 0..3 {
        a = b
        b = x
    }
    return floor(a)
}
fn main() { let _ = ad.deriv(f, 1.5) }
"#,
        "E0211",
    );

    // 12. Composite values & container mutation with active x are now differentiable!
    assert_ok(
        r#"
use std.ad
struct Boxed { v: float }
fn f(x: float) -> float {
    let b = Boxed { v: x }
    return b.v
}
fn main() { let _ = ad.deriv(f, 1.0) }
"#,
    );
    assert_ok(
        r#"
use std.ad
fn f(x: float) -> float {
    var v = [0.0]
    v[0] = x
    return v[0]
}
fn main() { let _ = ad.deriv(f, 1.0) }
"#,
    );
    assert_ok(
        r#"
use std.ad
fn g(v: Vec<float, 2>) -> float = dot(v, v)
fn main() {
    let _ = ad.grad(g, [1.0, 2.0])
    let _ = ad.value_and_grad(g, [1.0, 2.0])
    let _ = ad.stop_grad([1.0, 2.0])
}
"#,
    );

    // 13. ad.grad arity and non-function validation
    assert_errors(
        "use std.ad\nfn main() { let _ = ad.grad(123, [1.0]) }",
        "function",
    );
    assert_ok(
        "use std.ad\nfn g(v: Vec<float, 2>) -> float = dot(v, v)\nfn main() { let _ = ad.grad(g) }",
    );
    assert_errors(
        "use std.ad\nfn g(v: Vec<float, 2>) -> float = dot(v, v)\nfn main() { let _ = ad.grad(g, [1.0, 2.0], 3.0) }",
        "argument",
    );

    // 14. Valid differentiable functions must still pass cleanly:
    // forward references, loops, branches, constants, inactive floor/helper calls, print, pipe
    assert_ok(
        r#"
use std.ad
fn main() {
    let _ = ad.deriv(loop_fn, 0.5)
    let _ = ad.deriv(branch_fn, 0.5)
    let _ = ad.deriv(const_fn, 0.5)
    let _ = ad.deriv(inactive_calls_fn, 2.0)
    let _ = ad.deriv(pipe_fn, 0.5)
    let _ = ad.deriv(shadow_fn, 2.0)
}

fn helper(u: float) -> float = u * u

fn loop_fn(x: float) -> float {
    var total = 0.0
    for i in 0..10 {
        total += cos(x) - x
    }
    return total
}

fn branch_fn(x: float) -> float {
    if x > 0.0 {
        return x * x
    } else {
        return -x
    }
}

fn const_fn(x: float) -> float = 42.0

fn inactive_calls_fn(x: float) -> float {
    print(x)
    let c = floor(3.7) + helper(2.0)
    return x * c
}

fn pipe_fn(x: float) -> float = x |> sin |> cos

fn shadow_fn(x: float) -> float {
    let y = {
        let x = 3.7
        floor(x)
    }
    return x * y
}
"#,
    );
}

#[test]
fn brace_comprehension_typechecking_and_scoping() {
    assert_ok(
        r#"
struct Pt {
    pub x: float
    pub y: float
}

fn main() {
    // Range comprehensions with units, expected int->float promotion, multi-statement blocks
    let dists: Vec<float[m], ?> = [for i in 0..5 { (i as float) * 2.5 [m] }]
    let promoted: Vec<float, ?> = [for i in 0..5 { i }]
    let multi: Vec<float, ?> = [for i in 0..5 if i % 2 == 0 {
        let f = i as float
        f * f + 1.0
    }]

    // Iterating over typed vectors (numeric, strings, structs, tuples)
    let scaled: Vec<float[m], ?> = [for d in dists { d * 2.0 }]
    let names = ["a", "bb", "ccc"]
    let greetings: Vec<str, ?> = [for s in names { s + "!" }]
    let pts: Vec<Pt, ?> = [for i in 0..3 { Pt { x: i as float, y: 1.0 } }]
    let xs: Vec<float, ?> = [for p in pts if p.x > 0.0 { p.x }]
    let pairs = [(1, 2.0), (3, 4.0)]
    let sums: Vec<float, ?> = [for (a, b) in pairs { (a as float) + b }]

    // Nested comprehensions
    let grid: Vec<Vec<int, ?>, ?> = [for i in 0..3 { [for j in 0..4 { i * 4 + j }] }]

    let _ = (promoted.len(), multi.len(), scaled.len(), greetings.len(), xs.len(), sums.len(), grid.len())
}
"#,
    );

    // Block body producing unit `()` (e.g. accidental trailing semicolon or empty block) must error
    assert_errors(
        "fn main() { let _ = [for i in 0..5 { let x = i; }] }",
        "must produce a value",
    );
    assert_errors(
        "fn main() { let _ = [for i in 0..5 { }] }",
        "must produce a value",
    );

    // Inner block local MUST NOT leak outside comprehension
    assert_errors(
        r#"
fn main() {
    let _ = [for i in 0..5 { let tmp = i * 2; tmp }]
    let leaked = tmp
}
"#,
        "undefined",
    );

    // `break` and `continue` inside a comprehension inside an outer loop MUST be rejected
    assert_errors(
        r#"
fn main() {
    for outer in 0..3 {
        let _ = [for i in 0..5 {
            if i == 2 { break }
            i
        }]
    }
}
"#,
        "inside a loop",
    );
    assert_errors(
        r#"
fn main() {
    while true {
        let _ = [for i in 0..5 {
            if i == 2 { continue }
            i
        }]
        break
    }
}
"#,
        "inside a loop",
    );

    // `ad` is not in the implicit prelude and must be imported via `use std.ad`
    assert_errors(
        "fn sq(x: float) -> float = x * x\nfn main() { let _ = ad.deriv(sq, 2.0) }",
        "E0202",
    );

    // `ad.deriv` now supports comprehensions that depend on the differentiation variable
    assert_ok(
        r#"
use std.ad
fn good_comp(x: float) -> float {
    let v = [for i in 0..3 { x * (i as float) }]
    sum(v)
}
fn main() {
    let _ = ad.deriv(good_comp, 1.0)
}
"#,
    );
}

#[test]
fn static_dispatch_traits_type_checking_and_errors() {
    // 1. Valid traits: structs, enums, primitives, Self, mut self, static methods, nested generic forwarding
    assert_ok(
        r#"
trait Area {
    fn area(self) -> float
}

trait Zero {
    fn zero() -> Self
}

trait Combine {
    fn combine(self, other: Self) -> Self
}

trait Scale {
    fn scale(mut self, k: float)
}

struct Rect { w: float, h: float }
struct Circle { r: float }
enum UnitShape { Square(float), Point }

impl Area for Rect {
    fn area(self) -> float = self.w * self.h
}
impl Zero for Rect {
    fn zero() -> Self = Rect { w: 0.0, h: 0.0 }
}
impl Combine for Rect {
    fn combine(self, other: Self) -> Self = Rect { w: self.w + other.w, h: self.h + other.h }
}
impl Scale for Rect {
    fn scale(mut self, k: float) {
        self.w = self.w * k
        self.h = self.h * k
    }
}
impl Area for Circle {
    fn area(self) -> float = 3.141592653589793 * self.r * self.r
}
impl Area for UnitShape {
    fn area(self) -> float {
        match self {
            UnitShape.Square(s) => s * s,
            UnitShape.Point => 0.0,
        }
    }
}
impl Area for float {
    fn area(self) -> float = self * self
}
impl Zero for float {
    fn zero() -> Self = 0.0
}

fn get_area<T: Area>(x: T) -> float = x.area()
fn double_area<U: Area>(x: U) -> float = 2.0 * get_area(x)
fn total_area<T: Area>(items: Vec<T, ?>) -> float {
    var acc = 0.0
    for it in items {
        acc = acc + it.area()
    }
    acc
}
fn default_val<T: Zero>() -> T = T.zero()
fn merge_two<T: Combine>(a: T, b: T) -> T = a.combine(b)
fn scale_in_place<T: Scale>(mut x: T, k: float) { x.scale(k) }

fn main() {
    var r = Rect { w: 3.0, h: 4.0 }
    let c = Circle { r: 2.0 }
    let u = UnitShape.Square(5.0)
    let _ = double_area(r)
    let _ = double_area(c)
    let _ = double_area(u)
    let _ = double_area(3.0)
    let _ = total_area([r, Rect { w: 1.0, h: 2.0 }])
    let _ = total_area([1.0, 2.0, 3.0])
    let z: Rect = default_val()
    let zf: float = default_val()
    let _ = merge_two(r, z)
    scale_in_place(r, 2.0)
    let _ = zf
}
"#,
    );

    // 2. Unknown trait in impl
    assert_errors(
        r#"
struct S { x: float }
impl Missing for S {
    fn f(self) -> float = self.x
}
"#,
        "unknown trait",
    );

    // 3. Duplicate impl of same trait for same type
    assert_errors(
        r#"
trait A { fn f(self) -> float }
struct S { x: float }
impl A for S { fn f(self) -> float = self.x }
impl A for S { fn f(self) -> float = self.x }
"#,
        "duplicate",
    );

    // 4. Missing required trait method
    assert_errors(
        r#"
trait A {
    fn f(self) -> float
    fn g(self) -> float
}
struct S { x: float }
impl A for S {
    fn f(self) -> float = self.x
}
"#,
        "missing trait method",
    );

    // 5. Extra method not in trait
    assert_errors(
        r#"
trait A { fn f(self) -> float }
struct S { x: float }
impl A for S {
    fn f(self) -> float = self.x
    fn extra(self) -> float = 0.0
}
"#,
        "not a member of trait",
    );

    // 6. Signature / return type mismatch
    assert_errors(
        r#"
trait A { fn f(self) -> float }
struct S { x: int }
impl A for S {
    fn f(self) -> int = self.x
}
"#,
        "returns `int`, but trait `A` requires `float`",
    );

    // 7. Receiver mismatch (mut self vs self)
    assert_errors(
        r#"
trait A { fn f(mut self) }
struct S { x: float }
impl A for S {
    fn f(self) {}
}
"#,
        "receiver does not match",
    );

    // 8. Unknown trait bound on generic param
    assert_errors(
        r#"
fn f<T: NoSuchTrait>(x: T) -> float = 0.0
"#,
        "unknown trait",
    );

    // 9. Calling bounded generic fn with a type that doesn't implement the trait
    assert_errors(
        r#"
trait Area { fn area(self) -> float }
struct Unimplemented { x: float }
fn get_area<T: Area>(x: T) -> float = x.area()
fn main() {
    let u = Unimplemented { x: 1.0 }
    let _ = get_area(u)
}
"#,
        "does not implement trait",
    );

    // 10. Calling a method on an unbounded type parameter T
    assert_errors(
        r#"
fn bad<T>(x: T) -> float = x.area()
"#,
        "has no trait bound providing method",
    );
}

#[test]
fn generic_structs_and_enums_type_checking_and_errors() {
    // 1. Valid generic structs, nested generics, generic enums, impl<T>, trait bounds
    assert_ok(
        r#"
trait Area { fn area(self) -> float }
struct Rect { w: float, h: float }
impl Area for Rect { fn area(self) -> float = self.w * self.h }

struct Box<T> {
    value: T,
}

impl<T> Box<T> {
    fn get(self) -> T = self.value
    fn set(mut self, v: T) {
        self.value = v
    }
}

struct Pair<A, B> {
    first: A,
    second: B,
}

struct Measurable<T: Area> {
    item: T,
}

enum MyOpt<T> {
    None,
    Some(T),
}

enum Either<L, R> {
    Left(L),
    Right(R),
}

fn unbox<T>(b: Box<T>) -> T = b.value

fn main() {
    var bi: Box<int> = Box { value: 10 }
    let bf: Box<float> = Box { value: 2.5 }
    let bs = Box { value: "hello" }
    bi.set(20)
    let _i: int = bi.get()
    let _f: float = bf.get()
    let _s: str = bs.get()
    let _ui: int = unbox(bi)
    let _uf: float = unbox(bf)

    let p: Pair<int, float> = Pair { first: 1, second: 2.0 }
    let nested: Box<Pair<int, float>> = Box { value: p }
    let _n: float = nested.value.second

    let m = Measurable { item: Rect { w: 3.0, h: 4.0 } }
    let _a: float = m.item.area()

    let o1: MyOpt<float> = MyOpt.None
    let o2 = MyOpt.Some(42.0)
    let v1: float = match o1 {
        MyOpt.None => 0.0,
        MyOpt.Some(x) => x,
    }
    let v2: float = match o2 {
        MyOpt.None => 0.0,
        MyOpt.Some(x) => x,
    }
    let e: Either<int, str> = Either.Right("ok")
    let _es: str = match e {
        Either.Left(_) => "",
        Either.Right(s) => s,
    }
    let _ = v1 + v2
}
"#,
    );

    // 2. Wrong number of type arguments on struct
    assert_errors(
        r#"
struct Box<T> { value: T }
fn f(b: Box<int, float>) {}
"#,
        "expects 1 type argument",
    );

    // 3. Wrong number of type arguments on enum
    assert_errors(
        r#"
enum MyOpt<T> { None, Some(T) }
fn f(o: MyOpt<int, str>) {}
"#,
        "expects 1 type argument",
    );

    // 4. Missing type arguments on generic struct annotation
    assert_errors(
        r#"
struct Box<T> { value: T }
fn f(b: Box) {}
"#,
        "expects 1 type argument",
    );

    // 5. Distinct instantiations are incompatible (Box<int> vs Box<str>)
    assert_errors(
        r#"
struct Box<T> { value: T }
fn main() {
    let b: Box<int> = Box { value: "not an int" }
}
"#,
        "expected",
    );

    // 6. Unsatisfied trait bound on generic struct
    assert_errors(
        r#"
trait Area { fn area(self) -> float }
struct NotArea { x: float }
struct Measurable<T: Area> { item: T }
fn main() {
    let m = Measurable { item: NotArea { x: 1.0 } }
}
"#,
        "does not implement trait",
    );

    // 7. Generic enum/struct implementing a trait passed to a trait-bounded generic fn
    assert_ok(
        r#"
enum A<Type> { A(a: Type) }
struct Wrap<Inner> { val: Inner }
trait Trait { fn must_have(self) -> int }
impl<T> Trait for A<T> { fn must_have(self) -> int = 12 }
impl<T> Trait for Wrap<T> { fn must_have(self) -> int = 7 }
fn call<U: Trait>(x: U) -> int = x.must_have()
fn main() {
    let a = A.A(1)
    let w = Wrap { val: "ok" }
    let _ = call(a) + call(w)
}
"#,
    );

    // 8. Generic enum without trait impl is still rejected by a bounded generic fn
    assert_errors(
        r#"
enum NoImpl<T> { Val(T) }
trait Trait { fn must_have(self) -> int }
fn call<U: Trait>(x: U) -> int = x.must_have()
fn main() {
    let x = NoImpl.Val(1)
    let _ = call(x)
}
"#,
        "does not implement trait",
    );

    // 9. Specialized impl on A<float> must NOT satisfy bound for A<int>
    assert_errors(
        r#"
enum A<Type> { A(a: Type) }
trait Trait { fn must_have(self) -> int }
impl Trait for A<float> { fn must_have(self) -> int = 12 }
fn call<T: Trait>(a: T) -> int = a.must_have()
fn main() {
    let a = A.A(1)
    let _ = call(a)
}
"#,
        "does not implement trait",
    );

    // 10. Specialized impl on A<float> must NOT allow direct method call on A<int>
    assert_errors(
        r#"
enum A<Type> { A(a: Type) }
trait Trait { fn must_have(self) -> int }
impl Trait for A<float> { fn must_have(self) -> int = 12 }
fn main() {
    let a = A.A(1)
    let _ = a.must_have()
}
"#,
        "no method `must_have`",
    );

    // 11. Specialized impl on struct Box<float> must NOT satisfy bound for Box<int>
    assert_errors(
        r#"
struct Box<T> { val: T }
trait Trait { fn must_have(self) -> int }
impl Trait for Box<float> { fn must_have(self) -> int = 12 }
fn call<T: Trait>(b: T) -> int = b.must_have()
fn main() {
    let b = Box { val: 1 }
    let _ = call(b)
}
"#,
        "does not implement trait",
    );

    // 12. Specialized impl on Box<float> must NOT allow direct method call on Box<int>
    assert_errors(
        r#"
struct Box<T> { val: T }
trait Trait { fn must_have(self) -> int }
impl Trait for Box<float> { fn must_have(self) -> int = 12 }
fn main() {
    let b = Box { val: 1 }
    let _ = b.must_have()
}
"#,
        "no method `must_have`",
    );

    // 13. Specialized impl on A<float> DOES satisfy bound for A<float> AND distinct impl for A<int> coexists
    assert_ok(
        r#"
enum A<Type> { A(a: Type) }
trait Trait { fn must_have(self) -> int }
impl Trait for A<float> { fn must_have(self) -> int = 12 }
impl Trait for A<int> { fn must_have(self) -> int = 99 }
fn call<T: Trait>(a: T) -> int = a.must_have()
fn main() {
    let af: A<float> = A.A(1.5)
    let ai: A<int> = A.A(1)
    let _ = call(af) + call(ai)
}
"#,
    );

    // 14. Duplicate specialized impl on A<float> is rejected
    assert_errors(
        r#"
enum A<Type> { A(a: Type) }
trait Trait { fn must_have(self) -> int }
impl Trait for A<float> { fn must_have(self) -> int = 12 }
impl Trait for A<float> { fn must_have(self) -> int = 13 }
"#,
        "duplicate implementation",
    );

    // 15. Duplicate blanket impl on A<T> is rejected
    assert_errors(
        r#"
enum A<Type> { A(a: Type) }
trait Trait { fn must_have(self) -> int }
impl<T> Trait for A<T> { fn must_have(self) -> int = 12 }
impl<T> Trait for A<T> { fn must_have(self) -> int = 13 }
"#,
        "duplicate implementation",
    );

    // 16. Unbounded generic fn calling a trait-bounded generic fn is rejected
    assert_errors(
        r#"
trait Area { fn area(self) -> float }
fn need_area<T: Area>(x: T) -> float = x.area()
fn unbounded<U>(x: U) -> float = need_area(x)
"#,
        "does not implement trait",
    );

    // 17. Immutable `let` cannot call `mut self` trait method
    assert_errors(
        r#"
trait Bump { fn bump(mut self) }
struct C { n: int }
impl Bump for C { fn bump(mut self) { self.n = self.n + 1 } }
fn main() {
    let c = C { n: 0 }
    c.bump()
}
"#,
        "immutable",
    );

    // 18. Multiple traits on the same struct + physical units in trait methods
    assert_ok(
        r#"
trait Mass { fn mass(self) -> float[kg] }
trait Force { fn force(self, a: float[m/s^2]) -> float[N] }
struct Body { m: float[kg] }
impl Mass for Body { fn mass(self) -> float[kg] = self.m }
impl Force for Body { fn force(self, a: float[m/s^2]) -> float[N] = self.m * a }
fn get_mass<T: Mass>(x: T) -> float[kg] = x.mass()
fn get_force<T: Force>(x: T, a: float[m/s^2]) -> float[N] = x.force(a)
fn main() {
    let b = Body { m: 2.0 [kg] }
    let _m: float[kg] = get_mass(b)
    let _f: float[N] = get_force(b, 9.81 [m/s^2])
}
"#,
    );

    // 19. Non-generic struct/enum given type arguments is rejected
    assert_errors(
        r#"
struct Plain { x: int }
fn f(p: Plain<int>) {}
"#,
        "does not take type arguments",
    );
    assert_errors(
        r#"
enum PlainEnum { A, B }
fn f(p: PlainEnum<int>) {}
"#,
        "does not take type arguments",
    );

    // 20. Conflicting field types for the same type parameter T in struct literal
    assert_errors(
        r#"
struct Same<T> { a: T, b: T }
fn main() {
    let _ = Same { a: 1, b: "oops" }
}
"#,
        "type mismatch",
    );

    // 21. Passing Box<int> where Box<float> is expected (and MyOpt<int> where MyOpt<float> is expected)
    assert_errors(
        r#"
struct Box<T> { v: T }
fn take_f(b: Box<float>) {}
fn main() {
    let bi: Box<int> = Box { v: 1 }
    take_f(bi)
}
"#,
        "type mismatch",
    );
    assert_errors(
        r#"
enum MyOpt<T> { None, Some(T) }
fn take_opt(o: MyOpt<float>) {}
fn main() {
    let oi: MyOpt<int> = MyOpt.Some(1)
    take_opt(oi)
}
"#,
        "type mismatch",
    );

    // 22. Unsatisfied trait bound on generic enum
    assert_errors(
        r#"
trait Area { fn area(self) -> float }
struct Plain { x: float }
enum Bounded<T: Area> { Val(T) }
fn main() {
    let _ = Bounded.Val(Plain { x: 1.0 })
}
"#,
        "does not implement trait",
    );

    // 23. Deeply nested generics, generic enum impl<T>, defaults, named enum fields
    assert_ok(
        r#"
struct Box<T> { val: T }
struct Tagged<T> { val: T, label: str = "def" }
struct Pair<A, B> { first: A, second: B }
enum MyOpt<T> { None, Some(val: T) }

impl<T> MyOpt<T> {
    fn is_some(self) -> bool {
        match self {
            MyOpt.None => false,
            MyOpt.Some(_) => true,
        }
    }
    fn unwrap_or(self, fallback: T) -> T {
        match self {
            MyOpt.None => fallback,
            MyOpt.Some(v) => v,
        }
    }
}

impl<A, B> Pair<A, B> {
    fn fst(self) -> A = self.first
    fn snd(self) -> B = self.second
}

fn main() {
    let deep: Box<Box<int>> = Box { val: Box { val: 42 } }
    let _d: int = deep.val.val
    let t: Tagged<float> = Tagged { val: 3.0 }
    let _tl: str = t.label
    let p: Pair<int, str> = Pair { first: 1, second: "hi" }
    let _pf: int = p.fst()
    let _ps: str = p.snd()
    let o: MyOpt<Pair<int, str>> = MyOpt.Some(p)
    let _b: bool = o.is_some()
    let _u: Pair<int, str> = o.unwrap_or(Pair { first: 0, second: "" })
    let vs: Vec<Box<int>, ?> = [Box { val: 1 }, Box { val: 2 }]
    let _v0: int = vs[0].val
}
"#,
    );

    // 24. Constructing generic struct with in-scope type param E inside impl<E: T> and static `new` -> `Self`
    assert_ok(
        r#"
trait T { fn val(self) -> int }
struct S { x: int }
impl T for S { fn val(self) -> int = self.x }
struct S2 { y: int }
impl T for S2 { fn val(self) -> int = self.y * 2 }

struct Box1<E: T> { inner: E }
impl<E: T> Box1<E> {
    fn new(inner: E) -> Self {
        let b: Box1<E> = Box1 { inner: inner }
        b
    }
    fn get(self) -> int = self.inner.val()
}

fn wrap_in_fn<E: T>(inner: E) -> Box1<E> {
    Box1 { inner: inner }
}

fn main() {
    let b1 = Box1.new(S { x: 42 })
    let b2 = wrap_in_fn(S2 { y: 10 })
    let _ = b1.get() + b2.get() + Box1.new(S { x: 1 }).get()
}
"#,
    );
}
