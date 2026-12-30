//! Adversarial test suite trying to crash or violate invariants in `sciscript-lsp`.

use sciscript_lsp::format::{compute_folding_ranges, format_document};
use sciscript_lsp::LspServer;
use serde_json::{json, Value};

/// Exercise EVERY single LSP capability at a given position and assert none panic
/// and basic structural invariants hold.
fn exercise_all_endpoints(srv: &LspServer, uri: &str, line: usize, col: usize) {
    let _ = srv.hover(uri, line, col);
    let _ = srv.definition(uri, line, col);
    let _ = srv.references(uri, line, col, true);
    let _ = srv.references(uri, line, col, false);
    let _ = srv.prepare_rename(uri, line, col);
    let _ = srv.rename(uri, line, col, "renamed_var");
    let _ = srv.signature_help(uri, line, col);
    let _ = srv.completions(uri, line, col);
    let _ = srv.document_highlights(uri, line, col);
    let _ = srv.code_actions(uri, line, line.saturating_add(1));
    let _ = srv.prepare_call_hierarchy(uri, line, col);
}

fn check_semantic_tokens_invariants(tokens: &Value) {
    let data = tokens["data"].as_array().expect("semanticTokens.data must be array");
    assert_eq!(data.len() % 5, 0, "semantic token data must be a multiple of 5");
    let mut prev_line: u64 = 0;
    let mut prev_start: u64 = 0;
    let mut prev_end: u64 = 0;
    for (idx, chunk) in data.chunks_exact(5).enumerate() {
        let dl = chunk[0].as_u64().expect("deltaLine must be non-negative u64");
        let ds = chunk[1].as_u64().expect("deltaStart must be non-negative u64");
        let len = chunk[2].as_u64().expect("length must be u64");
        let ty = chunk[3].as_u64().expect("tokenType must be u64");
        assert!(len > 0, "semantic token #{idx} has zero length");
        assert!(ty < 9, "semantic token #{idx} has out-of-range type {ty}");
        let line = prev_line + dl;
        let start = if dl == 0 { prev_start + ds } else { ds };
        if idx > 0 && line == prev_line {
            assert!(
                start >= prev_end,
                "overlapping semantic tokens on line {line}: prev_end={prev_end}, start={start}"
            );
        }
        prev_line = line;
        prev_start = start;
        prev_end = start + len;
    }
}

fn pos_le(a: &Value, b: &Value) -> bool {
    let al = a["line"].as_u64().unwrap();
    let ac = a["character"].as_u64().unwrap();
    let bl = b["line"].as_u64().unwrap();
    let bc = b["character"].as_u64().unwrap();
    (al, ac) <= (bl, bc)
}

fn check_document_symbols_invariants(syms: &Value) {
    let arr = syms.as_array().expect("documentSymbols must be array");
    for s in arr {
        let name = s["name"].as_str().expect("symbol must have name");
        assert!(!name.is_empty(), "VS Code rejects DocumentSymbol with empty name");
        let range = &s["range"];
        let sel = &s["selectionRange"];
        assert!(
            pos_le(&range["start"], &range["end"]),
            "symbol `{name}` range start > end: {range}"
        );
        assert!(
            pos_le(&sel["start"], &sel["end"]),
            "symbol `{name}` selectionRange start > end: {sel}"
        );
        assert!(
            pos_le(&range["start"], &sel["start"]) && pos_le(&sel["end"], &range["end"]),
            "VS Code invariant violated for `{name}`: selectionRange {sel} not inside range {range}"
        );
        if let Some(children) = s.get("children") {
            check_document_symbols_invariants(children);
        }
    }
}

// ============================================================================
// 1. Out-of-Bounds, Empty, CRLF, Emoji (UTF-16 Surrogates), & Malformed Code
// ============================================================================

#[test]
fn fuzz_malformed_and_incomplete_documents_never_panic() {
    let samples = [
        "",
        " ",
        "\n\n\n",
        "\r\nfn main() {\r\n    let x = 1.0\r\n}\r\n",
        "// 🚀🧪 em-dash — micro µ ohm Ω degree ° pi π\nfn main() { let x = 1.0; print(\"🚀 ${x:.2f} —\") }\n",
        "fn broken(x: float) -> {\n    let y = \"unterminated ${x + \n",
        "fn f() {\n    sol.\n}\n",
        "fn f() {\n    foo(1, \"a, b\", \n",
        "fn f() {\n    let a = [1, 2\n",
        "struct {\n    x:\n",
        "/// doc only without item",
        "fn main() { let x = 1 + 2.5; let y = 1; y = 2 }",
        "/* nested /* comment */ still open",
        "fn a() { b() }\nfn b() { a() }",
        // Regression: keyword or unexpected token inside struct decl / struct literal
        // previously caused an infinite loop + OOM crash in the parser/LSP.
        "struct A {\n    a: int\ntrait\n}\nfn main() {}\n",
        "struct A {\n    a: int\nfn\n}\n",
        "struct A {\n    a: int\nimpl\n}\n",
        "fn main() {\n    let a = A {\n        trait\n    }\n}\n",
        "fn main() {\n    let a = A { let x = 1 }\n}\n",
    ];

    let mut srv = LspServer::default();
    for (idx, src) in samples.iter().enumerate() {
        let uri = format!("file:///fuzz_{idx}.sci");
        let _diags = srv.update_doc(uri.clone(), (*src).to_string());

        check_semantic_tokens_invariants(&srv.semantic_tokens(&uri));
        check_document_symbols_invariants(&srv.document_symbols(&uri));
        let _ = srv.workspace_symbols("");
        let _ = srv.workspace_symbols("main");
        let _ = srv.inlay_hints(&uri);
        let _ = srv.code_lenses(&uri);
        let _ = srv.formatting(&uri, 4);
        let _ = srv.folding_ranges(&uri);

        // Extreme out-of-bounds positions
        for &(l, c) in &[(0, 0), (0, 999), (999, 0), (999, 999)] {
            exercise_all_endpoints(&srv, &uri, l, c);
        }

        // Sweep every line and column (including mid-UTF-16 surrogate offsets!)
        let line_count = src.lines().count().max(1);
        for l in 0..line_count {
            let line_len = src.lines().nth(l).map(|s| s.encode_utf16().count()).unwrap_or(0);
            for c in 0..=(line_len + 2) {
                exercise_all_endpoints(&srv, &uri, l, c);
            }
        }
    }
}

#[test]
fn utf16_surrogate_pair_positions_map_accurately() {
    let mut srv = LspServer::default();
    // '🚀' is 4 UTF-8 bytes, 2 UTF-16 code units!
    // Line 0: `fn main() { print("🚀"); let val = 42.0; print("${val}") }`
    let src = "fn main() { let msg = \"🚀\"; let val = 42.0; print(\"${val}\") }\n";
    let uri = "file:///emoji.sci";
    srv.update_doc(uri.into(), src.into());

    // Compute exact UTF-16 column of `val` definition
    let byte_pos = src.find("val =").unwrap();
    let utf16_col = src[..byte_pos].encode_utf16().count();

    let h = srv.hover(uri, 0, utf16_col);
    assert!(
        h["contents"]["value"].as_str().unwrap_or("").contains("let val: float"),
        "Hover after emoji failed! got: {h}"
    );

    check_semantic_tokens_invariants(&srv.semantic_tokens(uri));
}

// ============================================================================
// 2. Signature Help Edge Cases (Commas in Strings, Nested Calls, Arrays)
// ============================================================================

#[test]
fn signature_help_ignores_commas_and_parens_inside_strings_and_nested_calls() {
    let mut srv = LspServer::default();
    let src = concat!(
        "fn calc(a: str, b: float, c: float) -> float { b + c }\n",
        "fn pair(x: float, y: float) -> float { x + y }\n",
        "fn main() {\n",
        "    let r1 = calc(\"hello, world, (fake\", 1.0, 2.0)\n",
        "    let r2 = calc(\"ok\", pair(1.0, 2.0), 3.0)\n",
        "}\n",
    );
    let uri = "file:///sig.sci";
    srv.update_doc(uri.into(), src.into());

    // Line 3: inside `calc("hello, world, (fake", 1.0, 2.0)` on `1.0` -> MUST be activeParameter == 1 (not 3!)
    let col_1 = src.lines().nth(3).unwrap().find("1.0").unwrap();
    let sig1 = srv.signature_help(uri, 3, col_1);
    assert_eq!(
        sig1["activeParameter"], 1,
        "Commas/parens inside string corrupted signature_help: {sig1}"
    );
    assert!(
        sig1["signatures"][0]["label"].as_str().unwrap().starts_with("fn calc("),
        "Paren inside string hijacked callee: {sig1}"
    );

    // Line 4: on `3.0` after nested `pair(1.0, 2.0)` -> activeParameter == 2 on `calc`
    let col_3 = src.lines().nth(4).unwrap().find("3.0").unwrap();
    let sig2 = srv.signature_help(uri, 4, col_3);
    assert_eq!(sig2["activeParameter"], 2, "Nested call corrupted activeParameter: {sig2}");
}

// ============================================================================
// 3. Completions Scoping, Unit Brackets, & Chained Member Access
// ============================================================================

#[test]
fn completions_do_not_leak_other_function_locals_and_dont_hijack_array_literals() {
    let mut srv = LspServer::default();
    let src = concat!(
        "struct Body { mass: float[kg] }\n",
        "fn secret_fn(hidden_param: float) {\n",
        "    let secret_local = 99.0\n",
        "}\n",
        "fn main() {\n",
        "    let my_var = 1.0\n",
        "    let arr = [my_var, \n",
        "}\n",
    );
    let uri = "file:///comp.sci";
    srv.update_doc(uri.into(), src.into());

    // Inside `let arr = [my_var, ` (line 6, col 23): MUST suggest `my_var` (NOT only SI units!),
    // and MUST NOT suggest `secret_local` or `hidden_param` from `secret_fn`!
    let comp = srv.completions(uri, 6, 23);
    let labels: Vec<&str> = comp
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["label"].as_str())
        .collect();
    assert!(
        labels.contains(&"my_var"),
        "Array literal `[` wrongly hijacked by unit completions! labels={labels:?}"
    );
    assert!(
        !labels.contains(&"secret_local") && !labels.contains(&"hidden_param"),
        "Completions leaked locals from another function! labels={labels:?}"
    );
}

#[test]
fn completions_member_access_respects_enclosing_function_scope() {
    let mut srv = LspServer::default();
    let src = concat!(
        "struct Point { px: float, py: float }\n",
        "fn first() {\n",
        "    let s = Point { px: 1.0, py: 2.0 }\n",
        "}\n",
        "fn second() {\n",
        "    let s = [1.0, 2.0, 3.0]\n",
        "    let n = s.\n",
        "}\n",
    );
    let uri = "file:///member.sci";
    srv.update_doc(uri.into(), src.into());

    // On `s.` inside `second()` (line 6, col 14): `s` is Vec<float>, NOT Point!
    let comp = srv.completions(uri, 6, 14);
    let labels: Vec<&str> = comp
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["label"].as_str())
        .collect();
    assert!(
        labels.contains(&"len"),
        "Expected Vec method `len` for `s.` in second(), got {labels:?}"
    );
    assert!(
        !labels.contains(&"px"),
        "Wrongly picked `Point` from first() for `s.` in second()! got {labels:?}"
    );
}

#[test]
fn ode_solution_hover_signature_help_inlay_hint_and_completions_match_compiler_type() {
    let mut srv = LspServer::default();
    let src = concat!(
        "use std.ode\n",
        "fn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> {\n",
        "    [y[1], -25.0 * y[0]]\n",
        "}\n",
        "fn main() {\n",
        "    let sol = ode.solve(rhs, y0: [0.25, 0.0], t_span: (0.0 [s], 1.0 [s]))\n",
        "    let p = sol.\n",
        "}\n",
    );
    let uri = "file:///ode_comp.sci";
    srv.update_doc(uri.into(), src.into());

    // 1. Hover on `ode.solve` returns `-> OdeSolution` (never `OdeSolution<S>` or `OdeSol:Vec`)
    let col_solve = src.lines().nth(5).unwrap().find("ode.solve").unwrap() + 4;
    let h_solve = srv.hover(uri, 5, col_solve);
    let h_solve_md = h_solve["contents"]["value"].as_str().unwrap();
    assert!(h_solve_md.contains("-> OdeSolution"), "got {h_solve_md}");
    assert!(!h_solve_md.contains("OdeSol:"), "stale handle name leaked: {h_solve_md}");
    assert!(!h_solve_md.contains("OdeSolution<"), "stale generic leaked: {h_solve_md}");

    // 2. Signature help inside `ode.solve(...)` matches exact same `-> OdeSolution`
    let col_arg = src.lines().nth(5).unwrap().find("y0:").unwrap();
    let sig = srv.signature_help(uri, 5, col_arg);
    let sig_lbl = sig["signatures"][0]["label"].as_str().unwrap();
    assert!(sig_lbl.contains("-> OdeSolution"), "got {sig_lbl}");
    assert!(!sig_lbl.contains("S.deriv"), "stale OdeState deriv leaked: {sig_lbl}");

    // 3. Hover on `sol` shows `let sol: OdeSolution` (exact match!)
    let h_sol = srv.hover(uri, 5, 9);
    assert_eq!(
        h_sol["contents"]["value"],
        "```sciscript\nlet sol: OdeSolution\n```"
    );

    // 4. Inlay hint on `let sol` shows `: OdeSolution`
    let hints = srv.inlay_hints(uri);
    assert!(
        hints
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["label"] == ": OdeSolution"),
        "Expected `: OdeSolution` inlay hint, got {hints}"
    );

    // 5. Completions on `sol.` suggest `t` and `y` with canonical types
    let comp = srv.completions(uri, 6, 16);
    let labels: Vec<&str> = comp
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["label"].as_str())
        .collect();
    assert!(
        labels.contains(&"t") && labels.contains(&"y"),
        "Expected `t` and `y` on `sol.`, got {labels:?}"
    );

    // 6. Chained completion on `sol.t.` suggests `len`
    let src2 = src.replace("let p = sol.", "let p = sol.t.");
    srv.update_doc(uri.into(), src2);
    let comp2 = srv.completions(uri, 6, 18);
    let labels2: Vec<&str> = comp2
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["label"].as_str())
        .collect();
    assert!(
        labels2.contains(&"len"),
        "Expected `len` on `sol.t.`, got {labels2:?}"
    );
}

#[test]
fn compiler_and_lsp_report_identical_diagnostics() {
    let cases = [
        // Clean program
        "fn main() { let x = 1.0 [m] + 2.0 [m]; print('${x}') }\n",
        // Unit mismatch
        "fn main() { let x = 1.0 [m] + 2.0 [s] }\n",
        // Int + float mismatch
        "fn main() { let x = 1 + 2.5 }\n",
        // Shape mismatch
        "fn main() { let v = [1.0, 2.0] + [1.0, 2.0, 3.0] }\n",
        // Mutability error
        "fn main() { let x = 1.0; x = 2.0 }\n",
        // Break outside loop
        "fn main() { break }\n",
        // Partial return
        "fn f(x: float) -> float { if x > 0.0 { return 1.0 } }\n",
        // Unknown method & field
        "fn main() { let x = 42; x.nope(); let y = x.bad }\n",
        // ODE bad arguments
        "use std.ode\nfn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> { y }\nfn main() { let s = ode.solve(rhs, y0: [1.0, 2.0, 3.0], t_span: (0.0 [m], 1.0 [m])) }\n",
        // Syntax error
        "fn main() { let x = }\n",
    ];

    let mut srv = LspServer::default();
    for (idx, src) in cases.iter().enumerate() {
        let uri = format!("file:///parity_{idx}.sci");
        let compiler_res = sciscript_driver::check_source(&uri, src);
        let lsp_notif = srv.update_doc(uri.clone(), (*src).to_string());
        let lsp_diags = lsp_notif["params"]["diagnostics"].as_array().unwrap();

        assert_eq!(
            lsp_diags.len(),
            compiler_res.diags.items().len(),
            "Diagnostic count mismatch between compiler and LSP on case #{idx}:\n{src}"
        );

        for (c_diag, l_diag) in compiler_res.diags.items().iter().zip(lsp_diags.iter()) {
            assert_eq!(
                l_diag["code"].as_str().unwrap(),
                c_diag.code.unwrap_or("E0000"),
                "Error code mismatch on case #{idx}"
            );
            assert_eq!(
                l_diag["message"].as_str().unwrap(),
                c_diag.message,
                "Error message mismatch on case #{idx}"
            );
        }
    }
}

// ============================================================================
// 4. Stale Call Hierarchy Items & Recursive Call Graphs
// ============================================================================

#[test]
fn stale_call_hierarchy_symbol_id_never_panics() {
    let mut srv = LspServer::default();
    let uri = "file:///ch.sci";
    srv.update_doc(uri.into(), "fn a() { a() }\nfn main() { a() }\n".into());

    // Valid recursive call hierarchy
    let prep = srv.prepare_call_hierarchy(uri, 0, 3);
    let item = &prep[0];
    let inc = srv.incoming_calls(item);
    let out = srv.outgoing_calls(item);
    assert_eq!(inc.as_array().unwrap().len(), 2); // `a` and `main`
    assert_eq!(out.as_array().unwrap().len(), 1); // `a`

    // Now shrink the file and send stale/huge symbolId -> MUST NOT PANIC!
    srv.update_doc(uri.into(), "fn main() {}\n".into());
    let stale = json!({
        "uri": uri,
        "name": "a",
        "data": { "symbolId": 99999 }
    });
    assert_eq!(srv.incoming_calls(&stale), json!([]));
    assert_eq!(srv.outgoing_calls(&stale), json!([]));
}

// ============================================================================
// 5. Rename, Highlights, Struct Fields with Same Name, & Code Actions
// ============================================================================

#[test]
fn rename_rejects_keywords_and_isolates_shadowed_variables_and_struct_fields() {
    let mut srv = LspServer::default();
    let src = concat!(
        "struct A { x: float }\n",
        "struct B { x: float }\n",
        "fn main() {\n",
        "    let a = A { x: 1.0 }\n",
        "    let b = B { x: 2.0 }\n",
        "    var v = a.x + b.x\n",
        "    v += 1.0\n",
        "    print(\"v = ${v}\")\n",
        "}\n",
    );
    let uri = "file:///ren.sci";
    srv.update_doc(uri.into(), src.into());

    // Reject reserved keyword & invalid names
    assert!(srv.rename(uri, 5, 8, "while").is_err());
    assert!(srv.rename(uri, 5, 8, "123bad").is_err());
    assert!(srv.rename(uri, 5, 8, "").is_err());

    // Rename `A.x` (line 0, col 11) -> MUST NOT touch `B.x` or `b.x`!
    let edit = srv.rename(uri, 0, 11, "ax").expect("rename A.x should succeed");
    let edits = edit["changes"][uri].as_array().unwrap();
    let lines: Vec<u64> = edits.iter().map(|e| e["range"]["start"]["line"].as_u64().unwrap()).collect();
    assert!(lines.contains(&0), "should rename A.x decl");
    assert!(lines.contains(&5), "should rename a.x read");
    assert!(!lines.contains(&1), "must NOT rename B.x decl!");
    assert!(!lines.contains(&4), "must NOT rename B literal field!");

    // Document highlights on `v` (line 5, col 8): decl (write=3), `v += 1.0` (write=3), `${v}` (read=2)
    let hl = srv.document_highlights(uri, 5, 8);
    let hl_arr = hl.as_array().unwrap();
    assert_eq!(hl_arr.len(), 3, "expected 3 highlights for `v`, got {hl}");
    assert_eq!(hl_arr[0]["kind"], 3); // declaration
    assert_eq!(hl_arr[1]["kind"], 3); // compound assignment write
    assert_eq!(hl_arr[2]["kind"], 2); // read inside `${v}`
}

#[test]
fn quick_fix_let_to_var_and_int_float_cast_actually_fix_errors() {
    let mut srv = LspServer::default();
    let src = "fn main() {\n    let x = 1.0\n    x = 2.0\n}\n";
    let uri = "file:///qf.sci";
    let diags = srv.update_doc(uri.into(), src.into());
    assert!(!diags["params"]["diagnostics"].as_array().unwrap().is_empty());

    let actions = srv.code_actions(uri, 2, 2);
    let qf = actions
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["kind"] == "quickfix")
        .expect("expected let->var quickfix");
    let edit = &qf["edit"]["changes"][uri][0];
    assert_eq!(edit["newText"], "var");
    assert_eq!(edit["range"]["start"]["line"], 1);

    // Mixed `1 + 2.5` is now valid without a cast; narrowing `let n: int = 5 / 2` offers `(5 / 2) as int`!
    let ok_src = "fn main() {\n    let z = 1 + 2.5\n}\n";
    let ok_diags = srv.update_doc("file:///qf_ok.sci".into(), ok_src.into());
    assert!(
        ok_diags["params"]["diagnostics"].as_array().unwrap().is_empty(),
        "1 + 2.5 should typecheck cleanly"
    );

    let src2 = "fn main() {\n    let n: int = 5 / 2\n}\n";
    let uri2 = "file:///qf2.sci";
    srv.update_doc(uri2.into(), src2.into());
    let actions2 = srv.code_actions(uri2, 1, 1);
    let qf2 = actions2
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["kind"] == "quickfix")
        .expect("expected float->int quickfix");
    let txt = qf2["edit"]["changes"][uri2][0]["newText"].as_str().unwrap();
    assert_eq!(txt, "(5 / 2) as int", "Quick fix should wrap float expression with `as int`, got: {txt}");
}

// ============================================================================
// 6. Formatter & Folding Ranges Adversarial Tests
// ============================================================================

#[test]
fn formatter_escaped_backslashes_nested_comments_and_idempotency() {
    // Regression: string ending in `\\` must NOT swallow closing quote!
    let src = concat!(
        "fn main() {\n",
        "    let path = \"C:\\\\dir\\\\\"\n",
        "    if true {\n",
        "        print(path)\n",
        "    }\n",
        "}\n",
    );
    let formatted = format_document(src, 4);
    assert_eq!(formatted, src, "Escaped backslash before quote broke formatter!");
    // Idempotency
    assert_eq!(format_document(&formatted, 4), formatted);

    // Regression: nested block comments `/* outer /* inner */ still comment */`
    let nested = concat!(
        "/* outer\n",
        "/* inner */\n",
        "still in comment {\n",
        "*/\n",
        "fn main() {\n",
        "    let x = 1\n",
        "}\n",
    );
    let fmt_nested = format_document(nested, 4);
    assert_eq!(fmt_nested, nested, "Nested block comment corrupted indentation!");

    // Folding ranges with escaped backslashes and nested comments
    let ranges = compute_folding_ranges(src);
    assert_eq!(ranges.len(), 2, "Expected 2 folding ranges (fn + if), got {ranges:?}");
    let nested_ranges = compute_folding_ranges(nested);
    assert_eq!(
        nested_ranges[0]["endLine"], 3,
        "Nested block comment folded early! {nested_ranges:?}"
    );
}

#[test]
fn single_quoted_strings_work_in_lsp_hover_sighelp_and_formatter() {
    let mut srv = LspServer::default();
    let src = concat!(
        "fn calc(a: str, b: float) -> float { b }\n",
        "fn main() {\n",
        "    let x = 2.5\n",
        "    let msg = 'it\\'s {not a block}, x = ${x:.2f}'\n",
        "    let r = calc('a, b, (fake', x)\n",
        "    print(msg)\n",
        "}\n",
    );
    let uri = "file:///single_quotes.sci";
    let diags = srv.update_doc(uri.into(), src.into());
    assert!(
        diags["params"]["diagnostics"].as_array().unwrap().is_empty(),
        "Unexpected diagnostics: {diags}"
    );

    // No hover on plain prose inside single-quoted string
    assert_eq!(srv.hover(uri, 3, 22), Value::Null);
    // Hover on interpolated `x` inside single-quoted string works!
    let col_x = src.lines().nth(3).unwrap().find("${x").unwrap() + 2;
    let h_x = srv.hover(uri, 3, col_x);
    assert!(
        h_x["contents"]["value"].as_str().unwrap_or("").contains("let x: float"),
        "Hover inside single-quoted interpolation failed: {h_x}"
    );

    // Signature help ignores commas & parens inside single-quoted string
    let col_arg = src.lines().nth(4).unwrap().rfind('x').unwrap();
    let sig = srv.signature_help(uri, 4, col_arg);
    assert_eq!(sig["activeParameter"], 1, "Single-quoted string broke signature_help: {sig}");

    // Formatter preserves `{` inside single-quoted string without shifting indentation
    assert_eq!(format_document(src, 4), src);
}
