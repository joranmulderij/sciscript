use sciscript_lsp::{path_to_uri, read_rpc_message, run_server_io, LspServer};
use serde_json::{json, Value};
use std::io::BufReader;

#[test]
fn lsp_signature_help_active_param() {
    let mut srv = LspServer::default();
    let src = "fn drag(rho: float[kg/m^3], v: float[m/s], cd: float) -> float {\n    0.5 * rho * v^2 * cd\n}\nfn main() {\n    let x = drag(1.225 [kg/m^3], 30.0 [m/s])\n}\n";
    srv.update_doc("file:///sig.sci".into(), src.into());
    let help = srv.signature_help("file:///sig.sci", 4, 33);
    assert_eq!(help["activeParameter"], 1);
    assert!(help["signatures"][0]["label"].as_str().unwrap().contains("rho: float"));
}

#[test]
fn lsp_code_action_let_to_var_and_insert_type() {
    let mut srv = LspServer::default();
    let src = "fn main() {\n    let x = 1.0 [m]\n    x = 2.0 [m]\n}\n";
    srv.update_doc("file:///qa.sci".into(), src.into());

    let actions = srv.code_actions("file:///qa.sci", 2, 2);
    let arr = actions.as_array().unwrap();
    assert!(
        arr.iter()
            .any(|a| a["title"].as_str().unwrap().contains("Change `let x` to `var x`")),
        "got actions: {actions}"
    );

    let actions1 = srv.code_actions("file:///qa.sci", 1, 1);
    assert!(
        actions1
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["title"].as_str().unwrap().contains(": float[m]")),
        "got actions1: {actions1}"
    );
}

#[test]
fn lsp_highlights_codelens_semantic_tokens_and_call_hierarchy() {
    let mut srv = LspServer::default();
    let src = concat!(
        "fn helper(x: float) -> float = x * 2.0\n",
        "@test\n",
        "fn test_helper() {\n",
        "    assert helper(2.0) == 4.0\n",
        "}\n",
        "fn main() {\n",
        "    var a = 1.0\n",
        "    a = helper(a)\n",
        "}\n",
    );
    srv.update_doc("file:///all.sci".into(), src.into());

    let hl = srv.document_highlights("file:///all.sci", 6, 8);
    let harr = hl.as_array().unwrap();
    assert_eq!(harr.len(), 3, "expected 3 highlights for `a`, got {hl}");
    assert!(harr.iter().any(|h| h["kind"] == 2));
    assert!(harr.iter().any(|h| h["kind"] == 3));

    let lenses = srv.code_lenses("file:///all.sci");
    let titles: Vec<&str> = lenses
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["command"]["title"].as_str().unwrap())
        .collect();
    assert_eq!(titles, vec!["▶ Run Test", "▶ Run"]);

    let st = srv.semantic_tokens("file:///all.sci");
    let data = st["data"].as_array().unwrap();
    assert!(!data.is_empty() && data.len() % 5 == 0);

    let prep = srv.prepare_call_hierarchy("file:///all.sci", 0, 3);
    let item = &prep.as_array().unwrap()[0];
    let incoming = srv.incoming_calls(item);
    assert_eq!(incoming.as_array().unwrap().len(), 2);

    let main_prep = srv.prepare_call_hierarchy("file:///all.sci", 5, 3);
    let outgoing = srv.outgoing_calls(&main_prep.as_array().unwrap()[0]);
    assert_eq!(outgoing.as_array().unwrap().len(), 1);
    assert_eq!(outgoing[0]["to"]["name"], "helper");

    let ws = srv.workspace_symbols("help");
    assert!(ws.as_array().unwrap().len() >= 2);
}

#[test]
fn lsp_formatting_and_folding() {
    let mut srv = LspServer::default();
    let src = "fn main(){\nlet x = 1\n}\n";
    srv.update_doc("file:///fmt.sci".into(), src.into());
    let edits = srv.formatting("file:///fmt.sci", 4);
    assert_eq!(edits[0]["newText"], "fn main() {\n    let x = 1\n}\n");

    let folds = srv.folding_ranges("file:///fmt.sci");
    assert_eq!(folds.as_array().unwrap().len(), 1);
}

#[test]
fn lsp_builtin_hover_signatures_and_no_string_prose_hover() {
    let mut srv = LspServer::default();
    let src = concat!(
        "fn main() {\n",
        "    let x = 0.5\n",
        "    let c = cos(x)\n",
        "    let a = abs(c)\n",
        "    print(\"hello world ${a:.2f}\")\n",
        "}\n",
    );
    srv.update_doc("file:///h.sci".into(), src.into());

    let h_cos = srv.hover("file:///h.sci", 2, 13);
    assert!(h_cos["contents"]["value"].as_str().unwrap().contains("fn cos(x: float) -> float"));
    assert_eq!(h_cos["range"]["start"]["character"], 12);
    assert_eq!(h_cos["range"]["end"]["character"], 15);

    let h_abs = srv.hover("file:///h.sci", 3, 13);
    assert!(h_abs["contents"]["value"].as_str().unwrap().contains("fn abs(x: T) -> T"));

    let h_print = srv.hover("file:///h.sci", 4, 6);
    assert!(h_print["contents"]["value"].as_str().unwrap().contains("fn print(args...)"));

    assert_eq!(srv.hover("file:///h.sci", 4, 13), Value::Null);

    let h_interp = srv.hover("file:///h.sci", 4, 25);
    assert!(h_interp["contents"]["value"].as_str().unwrap().contains("let a: float"));

    let h_main = srv.hover("file:///h.sci", 0, 4);
    assert_eq!(h_main["contents"]["value"], "```sciscript\nfn main()\n```");

    srv.update_doc(
        "file:///doc.sci".into(),
        "/// Computes cos(x) - x.\n/// Used for Dottie number root finding.\nfn f(x: float) -> float = cos(x) - x\nfn main() { let y = f(0.5) }\n".into(),
    );
    let h_doc = srv.hover("file:///doc.sci", 3, 20);
    let md = h_doc["contents"]["value"].as_str().unwrap();
    assert!(md.contains("fn f(x: float) -> float"), "got {md}");
    assert!(md.contains("Computes cos(x) - x.\nUsed for Dottie number root finding."), "got {md}");

    let sig = srv.signature_help("file:///doc.sci", 3, 22);
    assert!(sig["signatures"][0]["documentation"]["value"]
        .as_str()
        .unwrap()
        .contains("Computes cos(x) - x."));
}

#[test]
fn lsp_multibyte_utf8_never_panics() {
    let mut srv = LspServer::default();
    let src = concat!(
        "// Damped Harmonic Oscillator — SI Units (µm, Ω, °C)\n",
        "fn main() {\n",
        "    let x = 1.0\n",
        "    // —foo(x) and —bar.\n",
        "    print(\"x = ${x}\")\n",
        "}\n",
    );
    srv.update_doc("file:///utf8.sci".into(), src.into());

    let _ = srv.references("file:///utf8.sci", 2, 8, true);
    let _ = srv.hover("file:///utf8.sci", 0, 31);
    let _ = srv.signature_help("file:///utf8.sci", 3, 13);
    let _ = srv.completions("file:///utf8.sci", 3, 24);
}

#[test]
fn lsp_references_are_strictly_scoped_no_same_name_leaks() {
    let mut srv = LspServer::default();
    let file_a = concat!(
        "fn f(x: float) -> float {\n",
        "    cos(x) - x\n",
        "}\n",
        "fn helper() {\n",
        "    let f = 42.0\n",
        "    print(\"${f}\")\n",
        "}\n",
        "fn main() {\n",
        "    let x = 0.5\n",
        "    let y = f(x)\n",
        "    print(\"${y}\")\n",
        "}\n",
    );
    let file_b = concat!(
        "// Unrelated file with local `f` and comment mentioning f\n",
        "fn main() {\n",
        "    let f = [0.0, 50.0]\n",
        "    print(\"${f}\")\n",
        "}\n",
    );
    srv.update_doc("file:///a.sci".into(), file_a.into());
    srv.update_doc("file:///b.sci".into(), file_b.into());

    let f_refs = srv.references("file:///a.sci", 0, 3, true);
    let f_arr = f_refs.as_array().unwrap();
    assert_eq!(f_arr.len(), 2, "expected only fn f decl + f(x) call, got {f_refs}");
    assert!(f_arr.iter().all(|loc| loc["uri"] == "file:///a.sci"));
    let f_lines: Vec<u64> = f_arr.iter().map(|loc| loc["range"]["start"]["line"].as_u64().unwrap()).collect();
    assert_eq!(f_lines, vec![0, 9]);

    let local_f_refs = srv.references("file:///a.sci", 4, 8, true);
    let local_f_lines: Vec<u64> = local_f_refs
        .as_array()
        .unwrap()
        .iter()
        .map(|loc| loc["range"]["start"]["line"].as_u64().unwrap())
        .collect();
    assert_eq!(local_f_lines, vec![4, 5]);

    let param_x_refs = srv.references("file:///a.sci", 0, 5, true);
    let param_x_lines: Vec<u64> = param_x_refs
        .as_array()
        .unwrap()
        .iter()
        .map(|loc| loc["range"]["start"]["line"].as_u64().unwrap())
        .collect();
    assert_eq!(param_x_lines, vec![0, 1, 1]);
}

#[test]
fn lsp_stdlib_hover_for_modules_functions_methods_fields_and_constants() {
    let mut srv = LspServer::default();
    let src = concat!(
        "use std.ode\n",
        "use std.plot\n",
        "use std.signal\n",
        "use std.stats\n",
        "use std.consts\n",
        "fn osc_rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> {\n",
        "    [y[1], -25.0 * y[0]]\n",
        "}\n",
        "fn main() {\n",
        "    let sol = ode.solve(osc_rhs, y0: [1.0, 0.0], t_span: (0.0 [s], 1.0 [s]))?\n",
        "    let n = sol.t.len()\n",
        "    let xs = sol.y[0]\n",
        "    let fig = plot.figure(title: \"Demo\")\n",
        "    fig.line(sol.t in [s], xs, label: \"x\")\n",
        "    fig.scatter(sol.t in [s], xs, label: \"pts\")\n",
        "    fig.xlabel(\"Time [s]\")\n",
        "    fig.ylabel(\"x\")\n",
        "    fig.save(\"demo.png\")\n",
        "    let ax = fig.axes()\n",
        "    ax.save(\"ax.svg\")\n",
        "    let spec = signal.fft_mag(xs)\n",
        "    let g = consts.G\n",
        "    print(\"${stats.mean(xs):.2f} ${stats.std(xs):.2f} ${PI:.2f} ${max(spec):.2f} ${n} ${g}\")\n",
        "}\n",
    );
    srv.update_doc("file:///stdlib.sci".into(), src.into());

    let hover_md = |line: usize, needle: &str| -> String {
        let line_text = src.lines().nth(line).unwrap();
        let col = line_text.find(needle).expect("needle must exist on line");
        let h = srv.hover("file:///stdlib.sci", line, col + 1);
        h["contents"]["value"]
            .as_str()
            .unwrap_or_else(|| panic!("expected hover for `{needle}` on line {line}, got {h}"))
            .to_string()
    };

    let h_use = hover_md(1, "plot");
    assert!(h_use.contains("module std.plot"), "got {h_use}");
    assert!(h_use.contains("ruviz"), "got {h_use}");

    assert!(hover_md(9, "ode.").contains("module std.ode"));
    let h_solve = hover_md(9, "solve");
    assert!(h_solve.contains("fn ode.solve("), "got {h_solve}");
    assert!(h_solve.contains("RK45"), "got {h_solve}");

    assert!(hover_md(10, ".t.").contains("OdeSolution.t"));
    let h_len = hover_md(10, "len");
    assert!(h_len.contains("fn Vec.len() -> int"), "got {h_len}");
    assert!(h_len.contains("number of elements"), "got {h_len}");
    assert!(hover_md(11, ".y[").contains("OdeSolution.y"));

    assert!(hover_md(12, "plot.").contains("module std.plot"));
    let h_figure = hover_md(12, "figure");
    assert!(h_figure.contains("fn plot.figure("), "got {h_figure}");
    assert!(h_figure.contains(".png"), "got {h_figure}");

    assert!(hover_md(13, "line").contains("fn Figure.line("));
    assert!(hover_md(14, "scatter").contains("fn Figure.scatter("));
    assert!(hover_md(15, "xlabel").contains("fn Figure.xlabel("));
    assert!(hover_md(16, "ylabel").contains("fn Figure.ylabel("));
    let h_save = hover_md(17, "save");
    assert!(h_save.contains("fn Figure.save(path: str)"), "got {h_save}");
    assert!(h_save.contains(".png"), "got {h_save}");
    assert!(hover_md(18, "axes").contains("fn Figure.axes() -> Axes"));
    assert!(hover_md(19, "save").contains("fn Axes.save(path: str)"));

    assert!(hover_md(20, "fft_mag").contains("fn signal.fft_mag("));
    assert!(hover_md(21, ".G").contains("const consts.G:"));
    assert!(hover_md(22, "mean").contains("fn stats.mean("));
    assert!(hover_md(22, "std").contains("fn stats.std("));
    assert!(hover_md(22, "PI").contains("const PI: float"));
    assert!(hover_md(22, "max").contains("fn max("));
}

#[test]
fn lsp_fig_dot_and_stdlib_completions() {
    let mut srv = LspServer::default();
    let labels = |srv: &LspServer, uri: &str, line: usize, col: usize| -> Vec<String> {
        srv.completions(uri, line, col)
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["label"].as_str().unwrap().to_string())
            .collect()
    };

    let src_mid = concat!(
        "use std.plot\n",
        "fn main() {\n",
        "    let fig = plot.figure(title: \"Osc\")\n",
        "    fig.\n",
        "    fig.save(\"out.png\")\n",
        "}\n",
    );
    srv.update_doc("file:///mid.sci".into(), src_mid.into());
    let fig_items = srv.completions("file:///mid.sci", 3, 8);
    let fig_labels: Vec<&str> = fig_items
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["label"].as_str().unwrap())
        .collect();
    for expected in [
        "line", "scatter", "xlabel", "ylabel", "title", "legend", "size", "show", "save",
        "axes",
    ] {
        assert!(
            fig_labels.contains(&expected),
            "expected `{expected}` in `fig.` completions, got {fig_labels:?}"
        );
    }
    assert!(fig_items
        .as_array()
        .unwrap()
        .iter()
        .all(|c| c["detail"].as_str().is_some()
            && c["documentation"]["value"].as_str().is_some()));

    let src_chains = concat!(
        "use std.plot\n",
        "fn main() {\n",
        "    let my_chart = plot.figure(title: \"A\")\n",
        "    my_chart.\n",
        "    let ax = my_chart.axes()\n",
        "    ax.\n",
        "    plot.figure().\n",
        "    my_chart.sa\n",
        "}\n",
    );
    srv.update_doc("file:///chains.sci".into(), src_chains.into());
    let my_labels = labels(&srv, "file:///chains.sci", 3, 13);
    assert!(my_labels.contains(&"save".to_string()) && my_labels.contains(&"scatter".to_string()));
    let ax_labels = labels(&srv, "file:///chains.sci", 5, 7);
    assert!(ax_labels.contains(&"save".to_string()) && ax_labels.contains(&"line".to_string()));
    assert!(!ax_labels.contains(&"axes".to_string()));
    let chained_labels = labels(&srv, "file:///chains.sci", 6, 18);
    assert!(chained_labels.contains(&"save".to_string()) && chained_labels.contains(&"axes".to_string()));
    let partial_labels = labels(&srv, "file:///chains.sci", 7, 15);
    assert!(partial_labels.contains(&"save".to_string()));

    let src_mods = concat!(
        "use std.\n",
        "fn main() {\n",
        "    plot.\n",
        "    stats.\n",
        "    signal.\n",
        "    ode.\n",
        "}\n",
    );
    srv.update_doc("file:///mods.sci".into(), src_mods.into());
    let std_labels = labels(&srv, "file:///mods.sci", 0, 8);
    assert!(std_labels.contains(&"plot".to_string()) && std_labels.contains(&"ode".to_string()));
    assert_eq!(
        labels(&srv, "file:///mods.sci", 2, 9),
        vec!["figure", "Figure", "Axes"]
    );
    let stats_labels = labels(&srv, "file:///mods.sci", 3, 10);
    assert!(stats_labels.contains(&"mean".to_string()) && stats_labels.contains(&"std".to_string()));
    assert_eq!(labels(&srv, "file:///mods.sci", 4, 11), vec!["fft_mag"]);
    assert_eq!(
        labels(&srv, "file:///mods.sci", 5, 8),
        vec!["solve", "OdeSolution"]
    );
}

#[test]
fn lsp_method_signature_help_works_for_any_receiver_name() {
    let mut srv = LspServer::default();
    let src = concat!(
        "use std.plot\n",
        "fn main() {\n",
        "    let x = linspace(0.0, 1.0, 10)\n",
        "    let my_plot = plot.figure(title: \"Demo\")\n",
        "    my_plot.line(x, x, \"lbl\")\n",
        "    my_plot.size(1200, 720)\n",
        "    my_plot.show()\n",
        "    my_plot.save(\"out.png\")\n",
        "}\n",
    );
    srv.update_doc("file:///msig.sci".into(), src.into());

    let sig_line = srv.signature_help("file:///msig.sci", 4, 20);
    assert_eq!(sig_line["activeParameter"], 1);
    assert!(sig_line["signatures"][0]["label"]
        .as_str()
        .unwrap()
        .contains("Figure.line("));

    let sig_size = srv.signature_help("file:///msig.sci", 5, 23);
    assert_eq!(sig_size["activeParameter"], 1);
    assert!(sig_size["signatures"][0]["label"]
        .as_str()
        .unwrap()
        .contains("Figure.size(width: int, height: int)"));
    let h_size = srv.hover("file:///msig.sci", 5, 13);
    assert!(h_size["contents"]["value"]
        .as_str()
        .unwrap()
        .contains("Figure.size(width: int, height: int)"));

    let h_show = srv.hover("file:///msig.sci", 6, 13);
    assert!(h_show["contents"]["value"]
        .as_str()
        .unwrap()
        .contains("Figure.show(block?: bool)"));

    let sig_save = srv.signature_help("file:///msig.sci", 7, 17);
    assert_eq!(sig_save["activeParameter"], 0);
    assert!(sig_save["signatures"][0]["label"]
        .as_str()
        .unwrap()
        .contains("Figure.save(path: str)"));
    assert!(sig_save["signatures"][0]["documentation"]["value"]
        .as_str()
        .unwrap()
        .contains(".png"));
}

#[test]
fn lsp_stdio_transport_lifecycle_definition_and_symbols() {
    let frame = |v: Value| -> Vec<u8> {
        let body = serde_json::to_vec(&v).unwrap();
        let mut out = format!("content-length: {}\r\n\r\n", body.len()).into_bytes();
        out.extend_from_slice(&body);
        out
    };

    let uri = "file:///transport_test.sci";
    let src_v1 = "struct Beam { len: float[m] }\nfn compute(x: float) -> float = x * 2.0\nfn main() {\n    let y = compute(3.0)\n}\n";
    let src_v2 = "fn main() {\n    let bad = 1.0 [m] + 2.0 [s]\n}\n";

    let mut input = Vec::new();
    input.extend(frame(json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })));
    input.extend(frame(json!({ "jsonrpc": "2.0", "method": "initialized", "params": {} })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": { "textDocument": { "uri": uri, "text": src_v1 } }
    })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "textDocument/definition",
        "params": { "textDocument": { "uri": uri }, "position": { "line": 3, "character": 13 } }
    })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "textDocument/documentSymbol",
        "params": { "textDocument": { "uri": uri } }
    })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "textDocument/rename",
        "params": {
            "textDocument": { "uri": uri },
            "position": { "line": 3, "character": 13 },
            "newName": "fn"
        }
    })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": { "uri": uri },
            "contentChanges": [{ "text": src_v2 }]
        }
    })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didSave",
        "params": { "textDocument": { "uri": uri } }
    })));
    input.extend(frame(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didClose",
        "params": { "textDocument": { "uri": uri } }
    })));
    input.extend(frame(json!({ "jsonrpc": "2.0", "id": 5, "method": "shutdown" })));
    input.extend(frame(json!({ "jsonrpc": "2.0", "method": "exit" })));

    let mut reader = BufReader::new(&input[..]);
    let mut output = Vec::new();
    run_server_io(&mut reader, &mut output).expect("stdio server loop should succeed");

    let mut resp_reader = BufReader::new(&output[..]);
    let mut msgs = Vec::new();
    while let Some(m) = read_rpc_message(&mut resp_reader).unwrap() {
        msgs.push(m);
    }

    let init = msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "sciscript-lsp");

    let def = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
    assert_eq!(def["result"]["uri"], uri);
    assert_eq!(def["result"]["range"]["start"]["line"], 1);

    let dsym = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap();
    let sym_names: Vec<&str> = dsym["result"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(sym_names.contains(&"Beam"));
    assert!(sym_names.contains(&"compute"));
    assert!(sym_names.contains(&"main"));

    let ren_err = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap();
    assert_eq!(ren_err["error"]["code"], -32602);

    let diag_msgs: Vec<&Value> = msgs
        .iter()
        .filter(|m| m.get("method") == Some(&json!("textDocument/publishDiagnostics")))
        .collect();
    assert!(diag_msgs.len() >= 4);
    assert!(diag_msgs[0]["params"]["diagnostics"].as_array().unwrap().is_empty());
    assert!(!diag_msgs[1]["params"]["diagnostics"].as_array().unwrap().is_empty());
    assert!(diag_msgs.last().unwrap()["params"]["diagnostics"].as_array().unwrap().is_empty());

    let shut = msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap();
    assert!(shut["result"].is_null());
}

#[test]
fn lsp_index_workspace_and_workspace_symbols() {
    let dir = std::env::temp_dir().join(format!("sciscript_lsp_ws_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::create_dir_all(dir.join("target")).unwrap();

    std::fs::write(dir.join("alpha.sci"), "fn alpha_solver() -> float = 1.0\n").unwrap();
    std::fs::write(dir.join("sub/beta.sci"), "struct BetaMesh { n: int }\n").unwrap();
    std::fs::write(dir.join("target/ignored.sci"), "fn target_ignored() -> float = 0.0\n").unwrap();

    let mut srv = LspServer::default();
    let root_uri = path_to_uri(&dir);
    let _ = srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "rootUri": root_uri }
    }));

    let all = srv.workspace_symbols("");
    let names: Vec<&str> = all
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(names.contains(&"alpha_solver"), "missing alpha_solver in {names:?}");
    assert!(names.contains(&"BetaMesh"), "missing BetaMesh in {names:?}");
    assert!(!names.contains(&"target_ignored"), "target/ should be skipped");

    let filtered = srv.workspace_symbols("beta");
    let fnames: Vec<&str> = filtered
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert_eq!(fnames, vec!["BetaMesh"]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lsp_unit_completions_all_symbol_kinds_and_full_rpc_dispatch() {
    let mut srv = LspServer::default();
    let uri = "file:///rich.sci";
    let src = concat!(
        "use std.consts\n",
        "type Scalar = float\n",
        "unit knot = 1852.0 [m] / 3600.0 [s]\n",
        "const GRAV: float[m/s^2] = 9.81 [m/s^2]\n",
        "enum State { Idle, Running }\n",
        "struct Inner { val: float }\n",
        "struct Outer { inner: Inner }\n",
        "fn helper(x: float) -> float = x + 1.0\n",
        "fn main() {\n",
        "    let o = Outer { inner: Inner { val: 1.0 } }\n",
        "    let _ = o.inner.\n",
        "    let M = [1.0, 2.0; 3.0, 4.0]\n",
        "    let _ = M.T.\n",
        "    let z = 1.0 + 2.0i\n",
        "    let _ = z.re\n",
        "    let d = 9.81 [\n",
        "    let y = helper(2.0)\n",
        "    let _ = consts\n",
        "}\n",
    );
    srv.update_doc(uri.into(), src.into());

    // 1. Unit completions inside `[` (line 15, right after `[`)
    let unit_items = srv.completions(uri, 15, 18);
    let unit_labels: Vec<&str> = unit_items
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["label"].as_str().unwrap())
        .collect();
    assert!(unit_labels.contains(&"m/s^2"), "expected SI units, got {unit_labels:?}");
    assert!(unit_labels.contains(&"degC"));

    // 2. Chained struct field & matrix transpose completions
    let inner_items = srv.completions(uri, 10, 20);
    let inner_labels: Vec<&str> = inner_items
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["label"].as_str().unwrap())
        .collect();
    assert!(inner_labels.contains(&"val"), "got {inner_labels:?}");

    let mt_items = srv.completions(uri, 12, 16);
    let mt_labels: Vec<&str> = mt_items
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["label"].as_str().unwrap())
        .collect();
    assert!(mt_labels.contains(&"T") && mt_labels.contains(&"shape"), "got {mt_labels:?}");

    // 3. Hover on type alias, unit, const, enum, module expression
    assert!(srv.hover(uri, 1, 6)["contents"]["value"].as_str().unwrap().contains("type Scalar"));
    assert!(srv.hover(uri, 2, 6)["contents"]["value"].as_str().unwrap().contains("unit knot"));
    assert!(srv.hover(uri, 3, 7)["contents"]["value"].as_str().unwrap().contains("const GRAV"));
    assert!(srv.hover(uri, 4, 6)["contents"]["value"].as_str().unwrap().contains("enum State"));
    assert!(srv.hover(uri, 17, 13)["contents"]["value"].as_str().unwrap().contains("module std.consts"));

    // 4. Exercise every JSON-RPC request method through `handle_message`
    let requests = [
        json!({"jsonrpc":"2.0","id":10,"method":"textDocument/hover","params":{"textDocument":{"uri":uri},"position":{"line":7,"character":4}}}),
        json!({"jsonrpc":"2.0","id":11,"method":"textDocument/references","params":{"textDocument":{"uri":uri},"position":{"line":7,"character":4},"context":{"includeDeclaration":true}}}),
        json!({"jsonrpc":"2.0","id":12,"method":"textDocument/prepareRename","params":{"textDocument":{"uri":uri},"position":{"line":7,"character":4}}}),
        json!({"jsonrpc":"2.0","id":13,"method":"workspace/symbol","params":{"query":"State"}}),
        json!({"jsonrpc":"2.0","id":14,"method":"textDocument/inlayHint","params":{"textDocument":{"uri":uri}}}),
        json!({"jsonrpc":"2.0","id":15,"method":"textDocument/completion","params":{"textDocument":{"uri":uri},"position":{"line":15,"character":18}}}),
        json!({"jsonrpc":"2.0","id":16,"method":"textDocument/signatureHelp","params":{"textDocument":{"uri":uri},"position":{"line":16,"character":19}}}),
        json!({"jsonrpc":"2.0","id":17,"method":"textDocument/codeAction","params":{"textDocument":{"uri":uri},"range":{"start":{"line":9,"character":0},"end":{"line":9,"character":10}}}}),
        json!({"jsonrpc":"2.0","id":18,"method":"textDocument/documentHighlight","params":{"textDocument":{"uri":uri},"position":{"line":7,"character":4}}}),
        json!({"jsonrpc":"2.0","id":19,"method":"textDocument/codeLens","params":{"textDocument":{"uri":uri}}}),
        json!({"jsonrpc":"2.0","id":20,"method":"textDocument/semanticTokens/full","params":{"textDocument":{"uri":uri}}}),
        json!({"jsonrpc":"2.0","id":21,"method":"textDocument/formatting","params":{"textDocument":{"uri":uri},"options":{"tabSize":4}}}),
        json!({"jsonrpc":"2.0","id":22,"method":"textDocument/foldingRange","params":{"textDocument":{"uri":uri}}}),
        json!({"jsonrpc":"2.0","id":23,"method":"textDocument/prepareCallHierarchy","params":{"textDocument":{"uri":uri},"position":{"line":8,"character":4}}}),
    ];
    let mut main_call_item = Value::Null;
    for req in requests {
        let id = req["id"].clone();
        let resps = srv.handle_message(req).expect("expected response");
        assert_eq!(resps.len(), 1);
        assert_eq!(resps[0]["id"], id);
        if id == json!(23) {
            main_call_item = resps[0]["result"][0].clone();
        }
    }

    // Call hierarchy incoming/outgoing via JSON-RPC
    let out_resp = srv
        .handle_message(json!({"jsonrpc":"2.0","id":24,"method":"callHierarchy/outgoingCalls","params":{"item":main_call_item}}))
        .unwrap();
    assert_eq!(out_resp[0]["result"][0]["to"]["name"], "helper");
    let helper_item = out_resp[0]["result"][0]["to"].clone();
    let in_resp = srv
        .handle_message(json!({"jsonrpc":"2.0","id":25,"method":"callHierarchy/incomingCalls","params":{"item":helper_item}}))
        .unwrap();
    assert_eq!(in_resp[0]["result"][0]["from"]["name"], "main");
}

#[test]
fn lsp_auto_resolves_local_packages_without_pkg_flag_and_refreshes_on_live_edits() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let thermo_test = root.join("examples/packages/thermo/thermo_test.sci");
    let kalman_demo = root.join("examples/packages/kalman/demo.sci");

    let mut srv = LspServer::default();
    srv.handle_message(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "rootUri": path_to_uri(root) }
    }));

    // 1. Opening thermo_test.sci and kalman/demo.sci produces zero diagnostics
    for path in [&thermo_test, &kalman_demo] {
        let uri = path_to_uri(path);
        let text = std::fs::read_to_string(path).unwrap();
        let notif = srv.update_doc(uri.clone(), text);
        let diags = notif["params"]["diagnostics"].as_array().unwrap();
        assert!(
            diags.is_empty(),
            "expected zero diagnostics for `{}`, got: {diags:?}",
            path.display()
        );
    }

    // 2. Hover on imported custom package function (`thermo.ideal_gas_density`) works
    let thermo_uri = path_to_uri(&thermo_test);
    let hover = srv.hover(&thermo_uri, 10, 22);
    let hover_txt = hover["contents"]["value"].as_str().unwrap_or("");
    assert!(
        hover_txt.contains("ideal_gas_density"),
        "expected hover doc for `thermo.ideal_gas_density`, got: {hover:?}"
    );

    // 3. Live in-memory edits to an open package refresh diagnostics in an open importer
    let tmp = std::env::temp_dir().join(format!("sciscript_lsp_live_pkg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let pkg_path = tmp.join("mylib.sci");
    let app_path = tmp.join("app.sci");
    std::fs::write(&pkg_path, "pub fn foo(x: float) -> float = x\n").unwrap();
    std::fs::write(&app_path, "use mylib\nfn main() { let y = mylib.bar(1.0) }\n").unwrap();

    let pkg_uri = path_to_uri(&pkg_path);
    let app_uri = path_to_uri(&app_path);

    let mut live_srv = LspServer::default();
    // Open app.sci -> should report error because `mylib.bar` does not exist yet
    let open_app = live_srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": app_uri,
                    "text": "use mylib\nfn main() { let y = mylib.bar(1.0) }\n"
                }
            }
        }))
        .unwrap();
    assert!(
        !open_app[0]["params"]["diagnostics"].as_array().unwrap().is_empty(),
        "expected error before mylib.bar exists"
    );

    // Open and edit mylib.sci in memory (without saving to disk!) to add `pub fn bar`
    let _ = live_srv.handle_message(json!({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": pkg_uri,
                "text": "pub fn foo(x: float) -> float = x\n"
            }
        }
    }));
    let change_notifs = live_srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": pkg_uri },
                "contentChanges": [{ "text": "pub fn bar(x: float) -> float = x * 2.0\n" }]
            }
        }))
        .unwrap();
    let app_refresh = change_notifs
        .iter()
        .find(|n| n["params"]["uri"] == app_uri)
        .expect("editing mylib.sci should refresh open dependent app.sci");
    assert!(
        app_refresh["params"]["diagnostics"].as_array().unwrap().is_empty(),
        "expected zero diagnostics in app.sci after live package edit, got: {app_refresh:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
