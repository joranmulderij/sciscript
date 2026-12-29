use sciscript_lsp::format::{compute_folding_ranges, format_document};

#[test]
fn formats_braces_and_indentation_cleanly() {
    let ugly = "fn main(){\nlet x = 1\nif x > 0{\nprint(\"hi\")\n}\n}\n";
    let expected =
        "fn main() {\n    let x = 1\n    if x > 0 {\n        print(\"hi\")\n    }\n}\n";
    assert_eq!(format_document(ugly, 4), expected);
}

#[test]
fn formats_brace_comprehensions_cleanly() {
    let ugly = "fn main() {\nlet a = [for i in 0..5{ i * i }]\nlet b = [for i in 0..10 if i % 2 == 0{ i }]\n}\n";
    let expected = "fn main() {\n    let a = [for i in 0..5 { i * i }]\n    let b = [for i in 0..10 if i % 2 == 0 { i }]\n}\n";
    assert_eq!(format_document(ugly, 4), expected);
}

#[test]
fn extracts_block_and_comment_folding_ranges() {
    let src = "/* multi\nline\ncomment */\nfn main() {\n    let K = [\n        1.0, 2.0;\n        3.0, 4.0\n    ]\n}\n";
    let ranges = compute_folding_ranges(src);
    assert_eq!(ranges.len(), 3);
    assert_eq!(ranges[0]["kind"], "comment");
    assert_eq!(ranges[0]["startLine"], 0);
    assert_eq!(ranges[0]["endLine"], 2);
}
