use sciscript_ast::{BinaryOp, ExprKind, InterpPart, UnaryOp};
use sciscript_parser::{parse, parse_expr_str};
use sciscript_span::FileId;

#[test]
fn math_power_and_unary_precedence() {
    let (expr, diags) = parse_expr_str(FileId(0), "-x^2");
    assert!(!diags.has_errors(), "{:?}", diags);
    match expr.unwrap().kind {
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => assert!(matches!(
            expr.kind,
            ExprKind::Binary {
                op: BinaryOp::Pow,
                ..
            }
        )),
        other => panic!("expected Unary(Neg, Pow), got {:?}", other),
    }

    let (expr2, diags2) = parse_expr_str(FileId(0), "2^-3");
    assert!(!diags2.has_errors(), "{:?}", diags2);
    match expr2.unwrap().kind {
        ExprKind::Binary {
            op: BinaryOp::Pow,
            rhs,
            ..
        } => assert!(matches!(
            rhs.kind,
            ExprKind::Unary {
                op: UnaryOp::Neg,
                ..
            }
        )),
        other => panic!("expected Pow(_, Neg(3)), got {:?}", other),
    }
}

#[test]
fn parses_full_engineering_program() {
    let src = r#"
use std.ode
use std.plot

struct Body {
    x: float[m],
    v: float[m/s],
}

fn main() {
    let k = 50.0 [N/m]
    let m = 2.0 [kg]
    let K = [2.0, -1.0; -1.0, 2.0]
    let f = [1.0, 0.0]
    let u = K \ f
    let sq = [i^2 | i in 0..5]
    print("u0 = ${u[0]:.3f}")
}
"#;
    let (prog, diags) = parse(FileId(0), src);
    assert!(!diags.has_errors(), "{:?}", diags);
    assert_eq!(prog.items.len(), 4);
}

#[test]
fn parses_all_top_level_items_and_control_flow() {
    let src = r#"
use std.linalg as la
use std.signal.{fft_mag}

pub type Scalar = float
pub unit knot = 1852.0 [m] / 3600.0 [s]
pub dim Speed = m/s
pub const LIMIT: float[m/s] = 10.0 [m/s]

pub extern type Handle {
    @get("get_x")
    pub x: float,
}

@link_name("c_fn")
extern "C" fn raw_fn<dim D>(x: float[D]) -> float[D]

pub enum Mode {
    Idle,
    Active(float),
    Named { gain: float, offset: float },
}

pub trait Measurable<T> {
    fn measure(self) -> T
}

impl Measurable<float> for Mode {
    fn measure(self) -> float {
        match self {
            Idle => 0.0,
            Active(v) if v > 0.0 => v,
            _ => -1.0,
        }
    }
}

fn demo(mut x: float, y: float = 1.0) -> float {
    let f = |a: float, b: float| -> float { a + b }
    let piped = x |> f(y)
    var acc = 0.0
    for i in 0..=4 {
        if i == 2 { continue }
        if i == 4 { break }
        acc += (i as float)
    }
    let slice = [1.0, 2.0, 3.0][0..2]
    let filt = [i * 2 | i in 0..5, i > 1]
    piped + acc
}
"#;
    let (prog, diags) = parse(FileId(0), src);
    assert!(!diags.has_errors(), "{:?}", diags);
    assert!(prog.items.len() >= 11);
}

#[test]
fn parses_operator_precedence_and_right_assoc_power() {
    let (e1, d1) = parse_expr_str(FileId(0), "2^3^4");
    assert!(!d1.has_errors(), "{:?}", d1);
    match e1.unwrap().kind {
        ExprKind::Binary {
            op: BinaryOp::Pow,
            lhs,
            rhs,
        } => {
            assert!(matches!(lhs.kind, ExprKind::Int(2)));
            assert!(matches!(
                rhs.kind,
                ExprKind::Binary {
                    op: BinaryOp::Pow,
                    ..
                }
            ));
        }
        other => panic!("expected right-assoc Pow, got {other:?}"),
    }

    let (e2, d2) = parse_expr_str(FileId(0), "a || b && c");
    assert!(!d2.has_errors(), "{:?}", d2);
    match e2.unwrap().kind {
        ExprKind::Binary {
            op: BinaryOp::Or,
            rhs,
            ..
        } => assert!(matches!(
            rhs.kind,
            ExprKind::Binary {
                op: BinaryOp::And,
                ..
            }
        )),
        other => panic!("expected Or(_, And), got {other:?}"),
    }
}

#[test]
fn parses_escaped_dollar_and_nested_braces_in_interp_strings() {
    let (e, d) = parse_expr_str(FileId(0), r#""cost=\${x}, val=${f("}"):.2f}""#);
    assert!(!d.has_errors(), "{:?}", d);
    match e.unwrap().kind {
        ExprKind::InterpStr(parts) => {
            assert_eq!(parts.len(), 2);
            assert!(matches!(&parts[0], InterpPart::Literal(s) if s == "cost=${x}, val="));
            assert!(matches!(
                &parts[1],
                InterpPart::Expr {
                    format_spec: Some(spec),
                    ..
                } if spec == ".2f"
            ));
        }
        other => panic!("expected InterpStr, got {other:?}"),
    }
}

#[test]
fn parses_spaceless_unit_attachments_on_numeric_literals() {
    for src in [
        "2[N]",
        "9.81[m/s^2]",
        "3.0i[V]",
        "2[1/s]",
        "5[(m/s)^2]",
    ] {
        let (expr, diags) = parse_expr_str(FileId(0), src);
        assert!(!diags.has_errors(), "failed to parse `{src}`: {:?}", diags);
        assert!(
            matches!(expr.unwrap().kind, ExprKind::UnitAttach { .. }),
            "expected UnitAttach for `{src}`"
        );
    }

    // Unary minus binds looser than postfix unit attachment: `-9.81[m/s^2]` -> `-(9.81[m/s^2])`
    let (neg_expr, neg_diags) = parse_expr_str(FileId(0), "-9.81[m/s^2]");
    assert!(!neg_diags.has_errors(), "{:?}", neg_diags);
    match neg_expr.unwrap().kind {
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => assert!(matches!(expr.kind, ExprKind::UnitAttach { .. })),
        other => panic!("expected Unary(Neg, UnitAttach), got {other:?}"),
    }

    // Indexing syntax remains unaffected for identifiers and numeric-index errors
    for src in ["a[m]", "v[0]", "42[0]"] {
        let (expr, diags) = parse_expr_str(FileId(0), src);
        assert!(!diags.has_errors(), "failed to parse `{src}`: {:?}", diags);
        assert!(
            matches!(expr.unwrap().kind, ExprKind::Index { .. }),
            "expected Index for `{src}`"
        );
    }
}

#[test]
fn parser_recovers_from_malformed_syntax_without_panicking() {
    let bad_cases = [
        "fn ( { }",
        "let = 123",
        "struct Broken { a: , b: float }",
        "fn f() { let x = 1.0 [m^abc] }",
        "fn f() { let x = 1.0 [m^(1/0)] }",
        "fn f() { match { => } }",
        "fn f() { let a = [1, 2, }",
    ];
    for src in bad_cases {
        let (_prog, diags) = parse(FileId(0), src);
        assert!(diags.has_errors(), "expected parse error for `{src}`");
    }
}
