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
    let sq = [for i in 0..5 { i^2 }]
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
    let filt = [for i in 0..5 if i > 1 { i * 2 }]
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

#[test]
fn parses_brace_comprehensions_and_rejects_old_pipe_syntax() {
    let valid_cases = [
        "[for i in 0..5 { i^2 }]",
        "[for i in 1..=5 { i * 2 }]",
        "[for _ in 0..n { false }]",
        "[for i in 0..10 if i % 2 == 0 { i }]",
        // Identifier iter and identifier filter MUST NOT be parsed as struct literals!
        "[for x in xs { x * 2.0 }]",
        "[for x in xs if ok { x }]",
        // Struct literal INSIDE comprehension body MUST still parse cleanly
        "[for i in 0..3 { Point { x: i as float, y: 0.0 } }]",
        // Multi-statement block body
        "[for i in 0..5 { let a = i * 2; a + 1 }]",
        // Multi-line comprehension with newlines around `for`, `if`, `{`, `]`
        "[\n    for i in 0..10\n    if i % 2 == 0 {\n        let x = i as float\n        x * x\n    }\n]",
        // Nested comprehensions
        "[for i in 0..3 { [for j in 0..4 { i * 4 + j }] }]",
        // Tuple pattern destructuring
        "[for (a, b) in pairs { a + b }]",
        // Unary minus / parenthesized / array literal in body (unambiguous thanks to braces)
        "[for i in 0..5 { -i }]",
        "[for i in 0..5 { (i + 1) }]",
        "[for _ in 0..5 { [0, 0, 0] }]",
    ];

    for src in valid_cases {
        let (expr, diags) = parse_expr_str(FileId(0), src);
        assert!(!diags.has_errors(), "failed to parse `{src}`: {:?}", diags);
        match expr.unwrap().kind {
            ExprKind::SetBuilder { body, generators, .. } => {
                assert_eq!(generators.len(), 1, "expected 1 generator for `{src}`");
                assert!(
                    matches!(body.kind, ExprKind::Block(_)),
                    "expected Block body for `{src}`"
                );
            }
            other => panic!("expected SetBuilder for `{src}`, got {other:?}"),
        }
    }

    // Array of closures still parses cleanly (leading `|` is a closure, not old set-builder)
    let (closure_arr, closure_diags) = parse_expr_str(FileId(0), "[|x: float| x + 1.0]");
    assert!(!closure_diags.has_errors(), "{:?}", closure_diags);
    assert!(matches!(closure_arr.unwrap().kind, ExprKind::Array { .. }));

    // Old pipe comprehension syntax and missing braces must be rejected cleanly
    let invalid_cases = [
        "[i^2 | i in 0..5]",
        "[i * 2 | i in 0..5, i > 1]",
        "[for i in 0..5 i * 2]",
        "[for i in 0..5 if i > 0 i]",
        "[for i in 0..5 { i }",
    ];
    for src in invalid_cases {
        let (_expr, diags) = parse_expr_str(FileId(0), src);
        assert!(diags.has_errors(), "expected parse error for `{src}`");
    }
}


#[test]
fn parses_all_match_patterns_and_multiline_arms() {
    let src = r#"
fn classify(x: int) -> int {
    match x {
        | -10..=-1 => -1
        0 => 0
        1 | 2 | 3 =>
            10
        n @ 4..10 => n * 2
        ..100 => 50
        100.. => 100
    }
}

fn destructure(v: Vec<int, ?>, p: Node, t: (int, int, int, int), e: Shape) -> int {
    let a = match v {
        [] => 0
        [x] => x
        [first, ..mid, last] => first + last + mid.len()
        [head, ..] => head
    }
    let b = match p {
        Node { x: 0.0, y: -1.5, .. } => 1
        model.Node { x, y, .. } => 2
    }
    let c = match t {
        (first, .., last) => first + last
        (a, b, ..) => a + b
    }
    let d = match e {
        Shape.Rect(width: w, height: h, ..) => 1
        Shape.Circle(r) | Shape.Square(r) => 2
        Shape.Empty => 0
    }
    a + b + c + d
}
"#;
    let (prog, diags) = parse(FileId(0), src);
    assert!(!diags.has_errors(), "unexpected parse errors: {:?}", diags);
    assert_eq!(prog.items.len(), 2);

    // Invalid pattern edge cases: duplicate `..` in tuple/slice, `..=` without upper bound
    let invalid = [
        "fn f(t: (int, int)) -> int { match t { (.., ..) => 0 } }",
        "fn f(v: Vec<int, ?>) -> int { match v { [.., ..] => 0 } }",
        "fn f(x: int) -> int { match x { 1..= => 0 } }",
        "fn f(x: int) -> int { match x { .. => 0 } }",
    ];
    for bad in invalid {
        let (_, d) = parse(FileId(0), bad);
        assert!(d.has_errors(), "expected parse error for `{bad}`");
    }
}
