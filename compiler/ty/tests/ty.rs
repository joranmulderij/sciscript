use sciscript_ast::PackageSource;
use sciscript_parser::parse;
use sciscript_span::FileId;
use sciscript_ty::{check, check_with_packages, SymbolKind};

fn check_err_code(src: &str) -> Option<&'static str> {
    let (prog, pdiags) = parse(FileId(0), src);
    assert!(!pdiags.has_errors(), "parse failed: {:?}", pdiags);
    let (_, tdiags) = check(&prog);
    tdiags.items().first().and_then(|d| d.code)
}

#[test]
fn catches_float_plus_string() {
    let src = r#"
fn main() {
    var x = 0.5
    var y = "f"
    var z = x + y
}
"#;
    assert_eq!(check_err_code(src), Some("E0204"));
}

#[test]
fn allows_int_float_arithmetic_and_rejects_narrowing_or_unit_mix() {
    let ok = r#"
fn main() {
    let a = 1
    let b = 2.5
    let c: float = a + b
    let d: float = 5 * 1.2
    let q: float = 5 / 2
    let v: Vec<float, 3> = [1, 2, 3]
    let m = [1, 2.5, 3]
    let _ = (c, d, q, v, m)
}
"#;
    assert_eq!(check_err_code(ok), None);

    // Narrowing float -> int still requires explicit `as int`
    assert_eq!(
        check_err_code("fn main() { let n: int = 5 / 2 }"),
        Some("E0204")
    );
    // Dimensionless int cannot mix additively with dimensional float
    assert_eq!(
        check_err_code("fn main() { let x = 1 + 2.5 [m] }"),
        Some("E0201")
    );
    // Existing Vec<int> variable does NOT implicitly widen to Vec<float>
    assert_eq!(
        check_err_code("fn main() { let vi = [1, 2]\n let vf: Vec<float, 2> = vi }"),
        Some("E0204")
    );
}

#[test]
fn catches_bad_comparisons_logical_and_arity() {
    assert_eq!(
        check_err_code("fn main() { let b = 1.0 == \"a\" }"),
        Some("E0204")
    );
    assert_eq!(
        check_err_code("fn main() { let b = 1 && true }"),
        Some("E0204")
    );
    assert_eq!(
        check_err_code("fn f(x: float) -> float = x\nfn main() { let y = f(1.0, 2.0) }"),
        Some("E0209")
    );
    assert_eq!(
        check_err_code("fn f(x: float) -> float = x\nfn main() { let y = f(\"bad\") }"),
        Some("E0204")
    );
    assert_eq!(
        check_err_code("fn f() -> float { let x = 1.0 }"),
        Some("E0204")
    );
}

#[test]
fn catches_unit_and_shape_mismatches() {
    assert_eq!(
        check_err_code("fn main() { let bad = 10.0 [m] + 2.0 [s] }"),
        Some("E0201")
    );
    assert_eq!(
        check_err_code("fn main() { let bad = \"hi\" [m] }"),
        Some("E0200")
    );
    assert_eq!(
        check_err_code("fn main() { let A = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]\n let x = [1.0, 2.0]\n let y = A * x }"),
        Some("E0304")
    );
}

#[test]
fn symbol_index_tracks_scoped_definitions_and_references() {
    let src = "fn f(x: float) -> float {\n    x + 1.0\n}\nfn main() {\n    var x = 0.5\n    let y = f(x)\n}\n";
    let (prog, _) = parse(FileId(0), src);
    let (checked, diags) = check(&prog);
    assert!(!diags.has_errors(), "{:?}", diags);

    let f_param_sym = checked.symbol_at(5).expect("param x");
    let f_param = checked.symbol(f_param_sym);
    assert_eq!(f_param.name, "x");
    assert_eq!(f_param.kind, SymbolKind::Parameter);
    assert_eq!(checked.references_of(f_param_sym).len(), 1);

    let f_sym = checked.symbol_at(3).expect("fn f");
    assert_eq!(checked.symbol(f_sym).kind, SymbolKind::Function);
    assert_eq!(checked.references_of(f_sym).len(), 1);
}

#[test]
fn ode_solve_checks_signatures_and_returns_ode_solution() {
    let src = r#"
use std.ode

fn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> {
    [y[1], -25.0 * y[0]]
}

fn main() {
    let sol: ode.OdeSolution = ode.solve(rhs, y0: [0.25, 0.0], t_span: (0.0 [s], 6.0 [s]))?
    let ts: Vec<float[s], ?> = sol.t
    let xs: Vec<float, ?> = sol.y[0]
    let x_end: float = xs[-1]
    print("${ts.len()} ${x_end}")
}
"#;
    let (ode_prog, ode_pdiags) = parse(
        FileId(1),
        include_str!("../../../stdlib/ode/ode.sci"),
    );
    assert!(!ode_pdiags.has_errors(), "{:?}", ode_pdiags);
    let ode_pkg = PackageSource {
        path: vec!["std".into(), "ode".into()],
        name: "ode".into(),
        doc: None,
        source_path: None,
        program: ode_prog,
    };
    let (prog, pdiags) = parse(FileId(0), src);
    assert!(!pdiags.has_errors(), "{:?}", pdiags);
    let (checked, tdiags) = check_with_packages(&prog, &[ode_pkg]);
    assert!(!tdiags.has_errors(), "{:?}", tdiags);
    let sol = checked.symbols.iter().find(|s| s.name == "sol").unwrap();
    assert_eq!(sol.ty.to_string(), "OdeSolution");

    let (_, bare_diags) = check(&prog);
    assert!(
        bare_diags.has_errors(),
        "type checker should not know about `ode` or `OdeSolution` without packages"
    );
}
