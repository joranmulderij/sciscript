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
    let sol: ode.OdeSolution = ode.solve(rhs, y0: [0.25, 0.0], t_span: (0.0 [s], 6.0 [s]))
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


#[test]
fn checks_growable_vec_option_result_panic_slicing_and_match_patterns() {
    // 1. Valid usages of all new features
    let ok_src = r#"
struct Pt { x: float, y: float, tag: str }
enum Kind { A(v: int, w: float), B(w: float, v: int), Empty }

fn may_opt(flag: bool) -> Option<int> {
    if flag { Some(42) } else { None }
}

fn use_try_opt(flag: bool) -> Option<int> {
    let v = may_opt(flag)?
    Some(v + 1)
}

fn may_res(flag: bool) -> Result<float, str> {
    if flag { Ok(3.5) } else { Err("nope") }
}

fn use_try_res(flag: bool) -> Result<float, str> {
    let v = may_res(flag)?
    Ok(v * 2.0)
}

fn diverge_ok(x: int) -> int {
    if x < 0 {
        panic("negative")
    }
    match may_opt(x > 0) {
        Some(n) => n
        None => panic("missing")
    }
}

fn demo() {
    var xs: Vec<int, ?> = []
    xs.push(1)
    xs.extend([2, 3])
    xs.insert(0, 0)
    let _r: int = xs.remove(1)
    let _p: Option<int> = xs.pop()
    xs.reverse()
    let _e: bool = xs.is_empty()
    xs.clear()

    let mask = [1.0, 2.0, 3.0] .> 1.5
    let inv_mask = !mask
    var v = [10.0, 20.0, 30.0]
    let _g = v[[0, 2]]
    let _m = v[inv_mask]
    v[0..2] = 5.0
    v[[0, 2]] += [1.0, 2.0]
    v[mask] = 0.0

    var M = eye(3)
    let _sub: Mat<float, ?, ?> = M[0..2, 1..3]
    let _rr: Vec<float, ?> = M[0, 1..3]
    let _cc: Vec<float, ?> = M[0..2, 1]
    M[0..2, 0..2] = eye(2)
    M[[0, 2], [0, 2]] += eye(2)
    M[0, ..] = [1.0, 2.0, 3.0]

    let dist: float[m] = hypot(3.0 [m], 4.0 [m])
    let ang: float = atan2(1.0 [m], 1.0 [m])
    let area: Mat<float[m^2], 2, 3> = outer([1.0 [m], 2.0 [m]], [3.0 [m], 4.0 [m], 5.0 [m]])
    let _d: float[m] = clamp(dist, 0.0 [m], 10.0 [m])
    let _mn: float[m] = min(dist, 2.0 [m])
    let _mx: int = max(3, 5)
    let _s: float = sign(dist)
    let _c: float = cbrt(-8.0)
    let _ = (ang, area, _d, _mn, _mx, _s, _c)

    let k = Kind.A(1, 2.0)
    let _z = match k {
        Kind.A(v, w) | Kind.B(w, v) => w + (v as float)
        Kind.Empty => 0.0
    }
    let _named = match k {
        Kind.A(w: ww, ..) => ww
        _ => 0.0
    }
    let pt = Pt { x: 1.0, y: 2.0, tag: "p" }
    let _px = match pt {
        Pt { x: 0.0, .. } => 0.0
        Pt { x, y, .. } => x + y
    }
    let _sl = match xs {
        [] => 0
        [a] => a
        [first, ..rest, last] => first + last + rest.len()
    }
    for (i, val) in enumerate(v) {
        let _ = (i, val)
    }
    for (a, b) in zip([1, 2], ["x", "y"]) {
        let _ = (a, b)
    }
}
"#;
    let (prog, pdiags) = parse(FileId(0), ok_src);
    assert!(!pdiags.has_errors(), "parse errors: {:?}", pdiags);
    let (_, tdiags) = check(&prog);
    assert!(!tdiags.has_errors(), "unexpected type errors: {:?}", tdiags);

    // 2. Negative edge cases: every static rule must fire the expected diagnostic code
    let bad_cases = [
        // Push on immutable Vec
        ("fn main() { let v: Vec<int, ?> = []\n v.push(1) }", "E0206"),
        // Push / pop / extend / clear / insert / remove on fixed-size Vec
        ("fn main() { var v = [1, 2, 3]\n v.push(4) }", "E0306"),
        ("fn main() { var v = [1, 2, 3]\n let _ = v.pop() }", "E0306"),
        ("fn main() { var v = [1, 2, 3]\n v.clear() }", "E0306"),
        ("fn main() { var v = [1, 2, 3]\n v.extend([4]) }", "E0306"),
        ("fn main() { var v = [1, 2, 3]\n v.insert(0, 9) }", "E0306"),
        ("fn main() { var v = [1, 2, 3]\n let _ = v.remove(0) }", "E0306"),
        // `?` on non-Option/Result and mismatched enclosing return type
        ("fn f() -> int { let x = 5? \n x }", "E0204"),
        ("fn f() -> int { let x: Option<int> = Some(1)\n x? }", "E0204"),
        ("fn f() -> Result<int, int> { let x: Result<int, str> = Err(\"a\")\n x? }", "E0204"),
        // `panic` with non-string message
        ("fn main() { panic(123) }", "E0204"),
        // Unit mismatch in hypot / atan2
        ("fn main() { let _ = hypot(1.0 [m], 2.0 [s]) }", "E0201"),
        ("fn main() { let _ = atan2(1.0 [m], 2.0 [kg]) }", "E0201"),
        // Or-pattern mismatched bindings
        ("enum E { A(int), B(int) }\nfn f(e: E) -> int { match e { E.A(x) | E.B(y) => x } }", "E0204"),
        // Inverted range pattern & float bound on int
        ("fn f(x: int) -> int { match x { 5..2 => 1, _ => 0 } }", "E0204"),
        ("fn f(x: int) -> int { match x { 5..=4 => 1, _ => 0 } }", "E0204"),
        ("fn f(x: int) -> int { match x { 0.0..1.0 => 1, _ => 0 } }", "E0204"),
        // Struct pattern missing field without `..` and unknown field
        ("struct S { a: int, b: int }\nfn f(s: S) -> int { match s { S { a } => a } }", "E0207"),
        ("struct S { a: int }\nfn f(s: S) -> int { match s { S { nope, .. } => 0 } }", "E0207"),
        // Variant pattern mixing positional & named or missing named field without `..`
        ("enum E { V(a: int, b: int) }\nfn f(e: E) -> int { match e { E.V(a: x) => x } }", "E0204"),
        // Slice pattern on non-Vec
        ("fn f(x: int) -> int { match x { [a] => a, _ => 0 } }", "E0204"),
        // Tuple pattern with too many elements even with `..`
        ("fn f(t: (int, int)) -> int { match t { (a, b, c, ..) => a } }", "E0204"),
    ];

    for (src, code) in bad_cases {
        let (p, pd) = parse(FileId(0), src);
        assert!(!pd.has_errors(), "unexpected parse error for `{src}`: {:?}", pd);
        let (_, td) = check(&p);
        assert!(
            td.items().iter().any(|d| d.code.as_deref() == Some(code)),
            "expected error `{code}` for `{src}`, got: {:?}",
            td.items()
        );
    }
}

#[test]
fn if_expr_uses_expected_dynamic_vec_type() {
    // 1. Valid cases where `expected` allows differing fixed shapes to coerce to `Vec<T, ?>`
    let ok_src = r#"
fn roots(c: float, d: float) -> Vec<float, ?> {
    return if c == 0.0 { [] } else { [-d / c] }
}

fn roots_elseif(n: int) -> Vec<float, ?> {
    if n == 0 {
        []
    } else if n == 1 {
        [1.0]
    } else if n == 2 {
        [1.0, 2.0]
    } else {
        [1.0, 2.0, 3.0]
    }
}

fn take_dyn(v: Vec<float, ?>) -> int {
    v.len()
}

fn let_and_arg_expected(flag: bool) -> int {
    let v: Vec<float, ?> = if flag { [] } else { [1.0, 2.0] }
    let n = take_dyn(if flag { [1.0] } else { [1.0, 2.0, 3.0] })
    v.len() + n
}

fn diverging_branch(flag: bool) -> Vec<float, ?> {
    if flag {
        return []
    } else {
        [42.0]
    }
}

fn match_dyn(n: int) -> Vec<float, ?> {
    match n {
        0 => [],
        1 => [1.0],
        _ => [1.0, 2.0],
    }
}

fn opt_and_res(flag: bool) -> (Option<int>, Result<int, str>) {
    let o: Option<int> = if flag { Some(1) } else { None }
    let r: Result<int, str> = if flag { Ok(1) } else { Err("bad") }
    (o, r)
}
"#;
    let (prog, pdiags) = parse(FileId(0), ok_src);
    assert!(!pdiags.has_errors(), "{:?}", pdiags);
    let (_, tdiags) = check(&prog);
    assert!(
        !tdiags.has_errors(),
        "unexpected type errors: {:?}",
        tdiags.items()
    );

    // 2. Invalid cases that MUST still fail type/shape/unit checking
    let bad_cases = [
        // Fixed expected shape `Vec<float, 2>` must reject branch of length 1
        (
            "fn f(flag: bool) -> Vec<float, 2> { if flag { [1.0] } else { [1.0, 2.0] } }",
            "E0304",
        ),
        // Fixed expected shape `Vec<float, 2>` must reject empty branch `[]`
        (
            "fn f(flag: bool) -> Vec<float, 2> { if flag { [] } else { [1.0, 2.0] } }",
            "E0304",
        ),
        // Without an expected type, mismatched fixed shapes must still error
        (
            "fn f(flag: bool) { let _ = if flag { [1.0] } else { [1.0, 2.0] } }",
            "E0304",
        ),
        // Element type mismatch under expected `Vec<float, ?>`
        (
            "fn f(flag: bool) -> Vec<float, ?> { if flag { [] } else { [\"nope\"] } }",
            "E0204",
        ),
        // Physical unit mismatch under expected `float[m]`
        (
            "fn f(flag: bool) -> float[m] { if flag { 1.0 [m] } else { 2.0 [s] } }",
            "E0201",
        ),
    ];

    for (src, code) in bad_cases {
        let (p, pd) = parse(FileId(0), src);
        assert!(!pd.has_errors(), "unexpected parse error for `{src}`: {:?}", pd);
        let (_, td) = check(&p);
        assert!(
            td.items().iter().any(|d| d.code.as_deref() == Some(code)),
            "expected error `{code}` for `{src}`, got: {:?}",
            td.items()
        );
    }
}

#[test]
fn imported_user_package_type_errors_are_reported() {
    let cases = [
        // Type mismatch in function body
        (
            "bad_fn",
            "pub fn broken() -> int { \"not an int\" }",
            "E0204",
        ),
        // Shape mismatch in function body
        (
            "bad_shape",
            "pub fn broken() -> Vec<float, 2> { [1.0, 2.0, 3.0] }",
            "E0304",
        ),
        // Unit mismatch in function body
        (
            "bad_unit",
            "pub fn broken() -> float[m] { 1.0 [m] + 2.0 [s] }",
            "E0201",
        ),
        // Error in `impl` method body
        (
            "bad_impl",
            "pub struct S { x: int }\nimpl S { pub fn get(self) -> int { \"wrong\" } }",
            "E0204",
        ),
        // Error in `const` initializer
        (
            "bad_const",
            "pub const X: int = \"wrong\"",
            "E0204",
        ),
        // Error in struct field default
        (
            "bad_default",
            "pub struct S { x: int = \"wrong\" }",
            "E0204",
        ),
    ];

    for (pkg_name, pkg_src, expected_code) in cases {
        let (pkg_prog, pkg_pdiags) = parse(FileId(1), pkg_src);
        assert!(!pkg_pdiags.has_errors(), "{:?}", pkg_pdiags);
        let pkg = PackageSource {
            path: vec![pkg_name.into()],
            name: pkg_name.into(),
            doc: None,
            source_path: Some(std::path::PathBuf::from(format!("{pkg_name}.sci"))),
            program: pkg_prog,
        };
        let main_src = format!("use {pkg_name}\nfn main() {{}}\n");
        let (prog, pdiags) = parse(FileId(0), &main_src);
        assert!(!pdiags.has_errors(), "{:?}", pdiags);
        let (_, tdiags) = check_with_packages(&prog, &[pkg]);
        assert!(
            tdiags.has_errors(),
            "expected type error from imported user package `{pkg_name}` to be reported"
        );
        assert!(
            tdiags
                .items()
                .iter()
                .any(|d| d.message.contains(pkg_name) && d.code.as_deref() == Some(expected_code)),
            "expected `{expected_code}` mentioning `{pkg_name}`, got: {:?}",
            tdiags.items()
        );
    }
}

#[test]
fn imported_user_package_with_traits_and_generic_impls_checks_cleanly() {
    let pkg_src = r#"
pub trait Scorable {
    fn score(self) -> float
}

pub struct Boxed<T: Scorable> {
    item: T,
}

impl<T: Scorable> Boxed<T> {
    pub fn new(item: T) -> Self {
        Boxed { item: item }
    }

    pub fn value(self) -> float {
        self.item.score()
    }
}
"#;
    let (pkg_prog, pkg_pdiags) = parse(FileId(1), pkg_src);
    assert!(!pkg_pdiags.has_errors(), "{:?}", pkg_pdiags);
    let pkg = PackageSource {
        path: vec!["generic_pkg".into()],
        name: "generic_pkg".into(),
        doc: None,
        source_path: Some(std::path::PathBuf::from("generic_pkg.sci")),
        program: pkg_prog,
    };
    let main_src = r#"
use generic_pkg.{Scorable, Boxed}

struct Val { v: float }
impl Scorable for Val {
    fn score(self) -> float { self.v }
}

fn main() -> float {
    let b = Boxed.new(Val { v: 3.5 })
    b.value()
}
"#;
    let (prog, pdiags) = parse(FileId(0), main_src);
    assert!(!pdiags.has_errors(), "{:?}", pdiags);
    let (_, tdiags) = check_with_packages(&prog, &[pkg]);
    assert!(
        !tdiags.has_errors(),
        "valid generic/trait package should typecheck cleanly, got: {:?}",
        tdiags.items()
    );
}
