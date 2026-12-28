use sciscript_lexer::{lex, TokenKind};
use sciscript_span::FileId;

#[test]
fn lexes_units_broadcast_and_unicode() {
    let (toks, diags) = lex(
        FileId(0),
        "let ω_n = 9.81 [m/s^2]\nlet y = a[0] .+ 2.0i\n",
    );
    assert!(!diags.has_errors(), "{:?}", diags);
    let lbrackets: Vec<_> = toks
        .iter()
        .filter(|t| t.kind == TokenKind::LBracket)
        .collect();
    assert_eq!(lbrackets.len(), 2);
    assert!(lbrackets[0].had_whitespace_before);
    assert!(!lbrackets[1].had_whitespace_before);
    assert!(toks.iter().any(|t| t.kind == TokenKind::DotPlus));
    assert!(toks
        .iter()
        .any(|t| matches!(t.kind, TokenKind::Imag(v) if (v - 2.0).abs() < 1e-12)));
}

#[test]
fn nested_block_comments() {
    let (toks, diags) = lex(FileId(0), "/* outer /* inner */ still comment */ let x = 1");
    assert!(!diags.has_errors());
    assert_eq!(toks[0].kind, TokenKind::KwLet);
}

#[test]
fn lexes_single_quoted_strings_raw_bytes_and_interp() {
    let (toks, diags) = lex(
        FileId(0),
        r#"let a = 'hello \'world\''
let b = 'val = ${x:.2f} "quoted"'
let c = r'C:\raw\npath'
let d = b'hi\''
"#,
    );
    assert!(!diags.has_errors(), "{:?}", diags);
    assert!(toks
        .iter()
        .any(|t| t.kind == TokenKind::Str("hello 'world'".into())));
    assert!(toks
        .iter()
        .any(|t| t.kind == TokenKind::InterpStr("val = ${x:.2f} \"quoted\"".into())));
    assert!(toks
        .iter()
        .any(|t| t.kind == TokenKind::Str(r"C:\raw\npath".into())));
    assert!(toks
        .iter()
        .any(|t| t.kind == TokenKind::Bytes(b"hi'".to_vec())));
}

#[test]
fn lexes_numeric_bases_scientific_doc_comments_and_all_operators() {
    let src = r#"
/// doc line
//// not a doc comment
let a = 0xFF_00 + 0b1010_0101 + 0o77
let b = 1_000.5e-3 + 2E+4 + 3i
let c = a ..= b .. c |> d => e -> f
x .+= y .-= z .*= w ./= u
p .== q .!= r .<= s .>= t .< u .> v
"#;
    let (toks, diags) = lex(FileId(0), src);
    assert!(!diags.has_errors(), "{:?}", diags);
    assert!(toks
        .iter()
        .any(|t| t.kind == TokenKind::DocComment("doc line".into())));
    assert_eq!(
        toks.iter()
            .filter(|t| matches!(t.kind, TokenKind::DocComment(_)))
            .count(),
        1,
        "//// must be treated as regular comment, not doc comment"
    );
    assert!(toks.iter().any(|t| t.kind == TokenKind::Int(0xFF00)));
    assert!(toks.iter().any(|t| t.kind == TokenKind::Int(0b1010_0101)));
    assert!(toks.iter().any(|t| t.kind == TokenKind::Int(0o77)));
    assert!(toks
        .iter()
        .any(|t| matches!(t.kind, TokenKind::Float(v) if (v - 1.0005).abs() < 1e-12)));
    assert!(toks
        .iter()
        .any(|t| matches!(t.kind, TokenKind::Float(v) if (v - 2e4).abs() < 1e-9)));
    assert!(toks
        .iter()
        .any(|t| matches!(t.kind, TokenKind::Imag(v) if (v - 3.0).abs() < 1e-12)));
    for op in [
        TokenKind::DotDotEq,
        TokenKind::DotDot,
        TokenKind::PipeGt,
        TokenKind::FatArrow,
        TokenKind::Arrow,
        TokenKind::DotPlusEq,
        TokenKind::DotMinusEq,
        TokenKind::DotStarEq,
        TokenKind::DotSlashEq,
        TokenKind::DotEqEq,
        TokenKind::DotBangEq,
        TokenKind::DotLtEq,
        TokenKind::DotGtEq,
        TokenKind::DotLt,
        TokenKind::DotGt,
    ] {
        assert!(toks.iter().any(|t| t.kind == op), "missing operator {op:?}");
    }
}

#[test]
fn lexes_byte_escapes_and_reports_all_lexer_errors() {
    let (toks, diags) = lex(FileId(0), r#"b"\n\r\t\\\"\'\0\x41""#);
    assert!(!diags.has_errors(), "{:?}", diags);
    assert!(toks
        .iter()
        .any(|t| t.kind == TokenKind::Bytes(b"\n\r\t\\\"'\0A".to_vec())));

    let (_, d1) = lex(FileId(0), "/* unclosed /* nested */");
    assert_eq!(d1.items()[0].code, Some("E0001"));

    let (_, d2) = lex(FileId(0), "let x = `");
    assert_eq!(d2.items()[0].code, Some("E0002"));

    let (_, d3) = lex(FileId(0), "0xZZ");
    assert_eq!(d3.items()[0].code, Some("E0003"));
    let (_, d4) = lex(FileId(0), "99999999999999999999999999999");
    assert_eq!(d4.items()[0].code, Some("E0003"));

    let (_, d5) = lex(FileId(0), "\"unterminated");
    assert_eq!(d5.items()[0].code, Some("E0005"));
    let (_, d6) = lex(FileId(0), "r'unterminated");
    assert_eq!(d6.items()[0].code, Some("E0005"));
    let (_, d7) = lex(FileId(0), "b\"unterminated");
    assert_eq!(d7.items()[0].code, Some("E0005"));
}
