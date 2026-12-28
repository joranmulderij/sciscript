use sciscript_diag::{DiagBag, Diagnostic, Severity};
use sciscript_span::{SourceMap, Span};

#[test]
fn renders_pretty_unit_error() {
    let mut sm = SourceMap::new();
    let file = sm.add_file("osc.sci", "let x = 1.0 [m] + 2.0 [s]\n");
    let diag = Diagnostic::error("incompatible physical dimensions in addition")
        .with_code("E0201")
        .with_label(Span::new(file, 8, 25), "cannot add `float[m]` and `float[s]`")
        .with_help("dimensions must match when adding quantities");
    let rendered = diag.render(&sm);
    assert!(rendered.contains("error[E0201]"));
    assert!(rendered.contains("osc.sci:1:9"));
    assert!(rendered.contains("cannot add `float[m]` and `float[s]`"));
}

#[test]
fn warnings_secondary_labels_multiline_and_bag_operations() {
    let mut sm = SourceMap::new();
    let file = sm.add_file("multi.sci", "let a = 1\nlet b = 2\n");

    let mut bag = DiagBag::new();
    let warn = Diagnostic::warning("unused variable")
        .with_label(Span::new(file, 4, 5), "defined here")
        .with_secondary(Span::new(file, 0, 15), "spans multiple lines");
    bag.push(warn);
    assert!(!bag.has_errors(), "warning-only bag must not report errors");

    let mut other = DiagBag::new();
    other.push(Diagnostic {
        severity: Severity::Note,
        code: None,
        message: "just a note".into(),
        labels: Vec::new(),
        help: None,
    });
    bag.extend(other);
    assert!(!bag.has_errors());
    assert_eq!(bag.items().len(), 2);

    let all = bag.render_all(&sm);
    assert!(all.contains("warning: unused variable"));
    assert!(all.contains("^ defined here"));
    assert!(all.contains("- spans multiple lines"));
    assert!(all.contains("note: just a note"));

    bag.push(Diagnostic::error("hard error"));
    assert!(bag.has_errors());
}
