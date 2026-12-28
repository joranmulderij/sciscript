use sciscript_span::{LineCol, SourceMap, Span};

#[test]
fn line_col_and_slice() {
    let mut sm = SourceMap::new();
    let id = sm.add_file("test.sci", "let x = 1\nlet y = 2\n");
    let f = sm.get(id);
    assert_eq!(f.line_col(0), LineCol { line: 1, col: 1 });
    assert_eq!(f.line_col(10), LineCol { line: 2, col: 1 });
    assert_eq!(f.line_col(14), LineCol { line: 2, col: 5 });
    assert_eq!(f.line_text(2), "let y = 2");
    assert_eq!(f.slice(Span::new(id, 4, 5)), "x");
}

#[test]
fn span_helpers_utf8_crlf_and_bounds() {
    let mut sm = SourceMap::new();
    let id = sm.add_file("uni.sci", "let ω = 1\r\nlet µ = 2");
    let f = sm.get(id);

    assert_eq!(f.line_col(4), LineCol { line: 1, col: 5 });
    assert_eq!(f.line_col(5), LineCol { line: 1, col: 5 });
    assert_eq!(f.line_col(6), LineCol { line: 1, col: 6 });
    assert_eq!(f.line_text(1), "let ω = 1");
    assert_eq!(f.line_text(2), "let µ = 2");
    assert_eq!(f.line_text(0), "");
    assert_eq!(f.line_text(99), "");
    assert_eq!(f.line_col(9999), LineCol { line: 2, col: 10 });
    assert_eq!(format!("{}", LineCol { line: 3, col: 7 }), "3:7");

    let a = Span::new(id, 4, 6);
    let b = Span::new(id, 8, 9);
    let m = a.merge(b);
    assert_eq!((m.start, m.end, m.len()), (4, 9, 5));
    assert!(!m.is_empty());
    assert!(Span::DUMMY.is_empty());
    assert_eq!(f.slice(Span::new(id, 5, 5)), "");
    assert_eq!(f.slice(Span::new(id, 9, 4)), "");
    assert_eq!(f.slice(Span::new(id, 4, 6)), "ω");
}
