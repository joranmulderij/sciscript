//! Full-featured Language Server Protocol (LSP) daemon over JSON-RPC stdio.
//!
//! Capabilities:
//! - Live diagnostics (`didOpen`, `didChange`, `didSave`, `didClose`)
//! - Rich hover tooltips (symbol signatures + inferred types & SI units)
//! - Signature help (`textDocument/signatureHelp`) with active parameter highlighting
//! - Code actions & quick fixes (`textDocument/codeAction`: `let`->`var`, `as float`, insert type annotation)
//! - Document highlight (`textDocument/documentHighlight`: Read vs. Write)
//! - CodeLens (`textDocument/codeLens`: `▶ Run` on `main`, `▶ Run Test` on `@test`)
//! - Semantic tokens (`textDocument/semanticTokens/full`: types + declaration/modification/readonly)
//! - Document formatting (`textDocument/formatting`)
//! - Folding ranges (`textDocument/foldingRange`)
//! - Call hierarchy (`prepareCallHierarchy`, `incomingCalls`, `outgoingCalls`)
//! - Go to Definition (`textDocument/definition`, same-file + workspace cross-file)
//! - Find All References (`textDocument/references`, same-file + workspace cross-file)
//! - Scope-aware Rename (`prepareRename` & `rename`, same-file + cross-file top-level)
//! - Document Symbols (`textDocument/documentSymbol`) & Workspace Symbols (`workspace/symbol`)
//! - Inlay Hints (`textDocument/inlayHint`) & Context-Aware Completions (`textDocument/completion`)

pub mod format;

use format::{compute_folding_ranges, format_document};
use indexmap::IndexMap;
use sciscript_diag::Severity;
use sciscript_driver::{check_source, CheckResult};
use sciscript_span::{SourceFile, Span};
use sciscript_ty::{SymbolDef, SymbolId, SymbolKind, Ty};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

pub const SEMANTIC_TOKEN_TYPES: &[&str] = &[
    "function",  // 0
    "struct",    // 1
    "enum",      // 2
    "parameter", // 3
    "variable",  // 4
    "property",  // 5
    "type",      // 6
    "macro",     // 7 (unit)
    "constant",  // 8
];

pub const SEMANTIC_TOKEN_MODIFIERS: &[&str] = &[
    "declaration",  // bit 0
    "modification", // bit 1 (mutable `var`)
    "readonly",     // bit 2 (immutable `let`/`const`)
];

pub fn run_stdio_server() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    let mut server = LspServer::default();

    while let Some(msg) = read_rpc_message(&mut reader)? {
        let is_exit = msg.get("method").and_then(|m| m.as_str()) == Some("exit");
        if let Some(responses) = server.handle_message(msg) {
            for resp in responses {
                write_rpc_message(&mut writer, &resp)?;
            }
        }
        if is_exit {
            break;
        }
    }
    Ok(())
}

#[derive(Default)]
pub struct LspServer {
    docs: IndexMap<String, (String, CheckResult)>,
    root_path: Option<PathBuf>,
}

impl LspServer {
    pub fn handle_message(&mut self, msg: Value) -> Option<Vec<Value>> {
        let method = msg.get("method").and_then(|m| m.as_str())?;
        let id = msg.get("id").cloned();

        match method {
            "initialize" => {
                if let Some(root_uri) = msg["params"]["rootUri"].as_str() {
                    if let Some(path) = uri_to_path(root_uri) {
                        self.root_path = Some(path.clone());
                        self.index_workspace(&path);
                    }
                }
                Some(vec![json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "capabilities": {
                            "textDocumentSync": 1,
                            "hoverProvider": true,
                            "definitionProvider": true,
                            "referencesProvider": true,
                            "renameProvider": { "prepareProvider": true },
                            "documentSymbolProvider": true,
                            "workspaceSymbolProvider": true,
                            "inlayHintProvider": true,
                            "signatureHelpProvider": { "triggerCharacters": ["(", ","] },
                            "codeActionProvider": true,
                            "documentHighlightProvider": true,
                            "codeLensProvider": { "resolveProvider": false },
                            "documentFormattingProvider": true,
                            "foldingRangeProvider": true,
                            "callHierarchyProvider": true,
                            "semanticTokensProvider": {
                                "legend": {
                                    "tokenTypes": SEMANTIC_TOKEN_TYPES,
                                    "tokenModifiers": SEMANTIC_TOKEN_MODIFIERS
                                },
                                "full": true
                            },
                            "completionProvider": { "triggerCharacters": [".", "["] }
                        },
                        "serverInfo": {
                            "name": "sciscript-lsp",
                            "version": "0.1.0"
                        }
                    }
                })])
            }
            "initialized" | "exit" => None,
            "shutdown" => Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": null })]),
            "textDocument/didOpen" => {
                let td = &msg["params"]["textDocument"];
                let uri = td["uri"].as_str()?.to_string();
                let text = td["text"].as_str()?.to_string();
                Some(vec![self.update_doc(uri, text)])
            }
            "textDocument/didChange" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?.to_string();
                let text = msg["params"]["contentChanges"][0]["text"]
                    .as_str()?
                    .to_string();
                Some(vec![self.update_doc(uri, text)])
            }
            "textDocument/didSave" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?.to_string();
                if let Some(text) = msg["params"].get("text").and_then(|t| t.as_str()) {
                    Some(vec![self.update_doc(uri, text.to_string())])
                } else if let Some((existing, _)) = self.docs.get(&uri) {
                    let t = existing.clone();
                    Some(vec![self.update_doc(uri, t)])
                } else {
                    None
                }
            }
            "textDocument/didClose" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?.to_string();
                // Keep workspace file indexed on disk if it exists, just clear live editor diagnostics
                Some(vec![json!({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": { "uri": uri, "diagnostics": [] }
                })])
            }
            "textDocument/hover" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.hover(uri, line, col) })])
            }
            "textDocument/definition" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.definition(uri, line, col) })])
            }
            "textDocument/references" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                let include_decl = msg["params"]["context"]["includeDeclaration"]
                    .as_bool()
                    .unwrap_or(true);
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.references(uri, line, col, include_decl) })])
            }
            "textDocument/prepareRename" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.prepare_rename(uri, line, col) })])
            }
            "textDocument/rename" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                let new_name = msg["params"]["newName"].as_str()?;
                match self.rename(uri, line, col, new_name) {
                    Ok(edit) => Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": edit })]),
                    Err(err_msg) => Some(vec![json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": err_msg }
                    })]),
                }
            }
            "textDocument/documentSymbol" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.document_symbols(uri) })])
            }
            "workspace/symbol" => {
                let query = msg["params"]["query"].as_str().unwrap_or("");
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.workspace_symbols(query) })])
            }
            "textDocument/inlayHint" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.inlay_hints(uri) })])
            }
            "textDocument/completion" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.completions(uri, line, col) })])
            }
            "textDocument/signatureHelp" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.signature_help(uri, line, col) })])
            }
            "textDocument/codeAction" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?;
                let start_line = msg["params"]["range"]["start"]["line"].as_u64()? as usize;
                let end_line = msg["params"]["range"]["end"]["line"].as_u64()? as usize;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.code_actions(uri, start_line, end_line) })])
            }
            "textDocument/documentHighlight" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.document_highlights(uri, line, col) })])
            }
            "textDocument/codeLens" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.code_lenses(uri) })])
            }
            "textDocument/semanticTokens/full" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.semantic_tokens(uri) })])
            }
            "textDocument/formatting" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?;
                let tab_size = msg["params"]["options"]["tabSize"].as_u64().unwrap_or(4) as usize;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.formatting(uri, tab_size) })])
            }
            "textDocument/foldingRange" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.folding_ranges(uri) })])
            }
            "textDocument/prepareCallHierarchy" => {
                let (uri, line, col) = extract_doc_pos(&msg["params"])?;
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.prepare_call_hierarchy(uri, line, col) })])
            }
            "callHierarchy/incomingCalls" => {
                let item = &msg["params"]["item"];
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.incoming_calls(item) })])
            }
            "callHierarchy/outgoingCalls" => {
                let item = &msg["params"]["item"];
                Some(vec![json!({ "jsonrpc": "2.0", "id": id, "result": self.outgoing_calls(item) })])
            }
            _ => None,
        }
    }

    // ---------- Workspace Indexing ----------

    pub fn index_workspace(&mut self, root: &Path) {
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !matches!(name, "target" | ".git" | "node_modules" | "dist") {
                        stack.push(p);
                    }
                } else if p.extension().and_then(|e| e.to_str()) == Some("sci") {
                    if let Ok(text) = std::fs::read_to_string(&p) {
                        let uri = path_to_uri(&p);
                        let res = check_source(&uri, &text);
                        self.docs.insert(uri, (text, res));
                    }
                }
            }
        }
    }

    pub fn update_doc(&mut self, uri: String, text: String) -> Value {
        let res = check_source(&uri, &text);
        let file = res.sources.get(res.file);
        let diags: Vec<Value> = res
            .diags
            .items()
            .iter()
            .map(|d| {
                let range = if let Some(lbl) = d.labels.first() {
                    span_to_lsp_range(file, lbl.span)
                } else {
                    json!({ "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 1 } })
                };
                json!({
                    "range": range,
                    "severity": match d.severity {
                        Severity::Error => 1,
                        Severity::Warning => 2,
                        Severity::Note => 3,
                    },
                    "code": d.code.unwrap_or("E0000"),
                    "source": "sciscript",
                    "message": d.message
                })
            })
            .collect();
        self.docs.insert(uri.clone(), (text, res));
        json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": { "uri": uri, "diagnostics": diags }
        })
    }

    // ---------- Hover, Definition, References, Rename ----------

    pub fn hover(&self, uri: &str, line_0: usize, col_0: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return Value::Null;
        };
        let file = res.sources.get(res.file);
        let off = lsp_pos_to_offset(src, line_0, col_0);

        // 1. User-defined symbols (variables, parameters, functions, structs, fields, units)
        if let Some(sym_id) = res.checked.symbol_at(off) {
            let sym = res.checked.symbol(sym_id);
            let hover_span = if !sym.def_span.is_empty()
                && sym.def_span.start <= off
                && off <= sym.def_span.end
            {
                sym.def_span
            } else {
                res.checked
                    .references_of(sym_id)
                    .into_iter()
                    .find(|s| s.start <= off && off <= s.end)
                    .unwrap_or(sym.def_span)
            };
            let sig = format_symbol_hover(&res.checked, sym);
            let value = if let Some(doc) = &sym.doc {
                format!("```sciscript\n{sig}\n```\n\n{doc}")
            } else {
                format!("```sciscript\n{sig}\n```")
            };
            return json!({
                "range": span_to_lsp_range(file, hover_span),
                "contents": {
                    "kind": "markdown",
                    "value": value
                }
            });
        }

        // 2. Builtin functions & stdlib module functions (`print`, `cos`, `abs`, `ode.solve`, `ad.deriv`, ...)
        if let Some((bspan, bname)) = res
            .checked
            .builtin_refs
            .iter()
            .filter(|(s, _)| !s.is_empty() && s.start <= off && off <= s.end)
            .min_by_key(|(s, _)| s.len())
        {
            let md = format_builtin_hover(bname);
            return json!({
                "range": span_to_lsp_range(file, *bspan),
                "contents": {
                    "kind": "markdown",
                    "value": md
                }
            });
        }

        // 3. Do NOT show noisy hover / word highlight on plain text inside string literals
        //    (symbols & builtins inside `${...}` interpolations were already handled above!)
        if res
            .checked
            .string_spans
            .iter()
            .any(|s| s.start <= off && off <= s.end)
        {
            return Value::Null;
        }

        // 4. Fall back to narrowest non-string expression type with explicit range
        let best = res
            .checked
            .expr_types
            .iter()
            .filter(|&(&(s, e), ty)| {
                s <= off && off <= e && *ty != Ty::Str && *ty != Ty::Unit && *ty != Ty::Error
            })
            .min_by_key(|&(&(s, e), _)| e.saturating_sub(s));
        match best {
            Some((&(s, e), Ty::Handle(h))) if h.starts_with("mod:") => json!({
                "range": span_to_lsp_range(file, Span::new(res.file, s, e)),
                "contents": {
                    "kind": "markdown",
                    "value": format_builtin_hover(h)
                }
            }),
            Some((&(s, e), ty)) => json!({
                "range": span_to_lsp_range(file, Span::new(res.file, s, e)),
                "contents": {
                    "kind": "markdown",
                    "value": format!("```sciscript\n{ty}\n```")
                }
            }),
            None => Value::Null,
        }
    }

    pub fn definition(&self, uri: &str, line_0: usize, col_0: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return Value::Null;
        };
        let off = lsp_pos_to_offset(src, line_0, col_0);
        if let Some(sym_id) = res.checked.symbol_at(off) {
            let sym = res.checked.symbol(sym_id);
            let file = res.sources.get(res.file);
            return json!({
                "uri": uri,
                "range": span_to_lsp_range(file, sym.def_span)
            });
        }
        Value::Null
    }

    pub fn references(&self, uri: &str, line_0: usize, col_0: usize, include_decl: bool) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        let off = lsp_pos_to_offset(src, line_0, col_0);
        let Some(sym_id) = res.checked.symbol_at(off) else {
            return json!([]);
        };
        let file = res.sources.get(res.file);
        let sym = res.checked.symbol(sym_id);

        let mut locs = Vec::new();
        let mut spans: BTreeSet<(u32, u32)> = BTreeSet::new();
        if include_decl && !sym.def_span.is_empty() {
            spans.insert((sym.def_span.start, sym.def_span.end));
        }
        for r in res.checked.references_of(sym_id) {
            if !r.is_empty() {
                spans.insert((r.start, r.end));
            }
        }
        for (s, e) in spans {
            locs.push(json!({
                "uri": uri,
                "range": span_to_lsp_range(file, Span::new(res.file, s, e))
            }));
        }
        json!(locs)
    }

    pub fn prepare_rename(&self, uri: &str, line_0: usize, col_0: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return Value::Null;
        };
        let off = lsp_pos_to_offset(src, line_0, col_0);
        let Some(sym_id) = res.checked.symbol_at(off) else {
            return Value::Null;
        };
        let sym = res.checked.symbol(sym_id);
        let file = res.sources.get(res.file);
        let target_span = if sym.def_span.start <= off && off <= sym.def_span.end {
            sym.def_span
        } else {
            res.checked
                .references_of(sym_id)
                .into_iter()
                .find(|s| s.start <= off && off <= s.end)
                .unwrap_or(sym.def_span)
        };
        json!({
            "range": span_to_lsp_range(file, target_span),
            "placeholder": sym.name
        })
    }

    pub fn rename(
        &self,
        uri: &str,
        line_0: usize,
        col_0: usize,
        new_name: &str,
    ) -> Result<Value, String> {
        if !is_valid_ident(new_name) {
            return Err(format!("`{new_name}` is not a valid SciScript identifier"));
        }
        let Some((src, res)) = self.docs.get(uri) else {
            return Err("document not open".into());
        };
        let off = lsp_pos_to_offset(src, line_0, col_0);
        let Some(sym_id) = res.checked.symbol_at(off) else {
            return Err("no renameable symbol at cursor".into());
        };
        let file = res.sources.get(res.file);
        let sym = res.checked.symbol(sym_id);

        let mut spans: BTreeSet<(u32, u32)> = BTreeSet::new();
        if !sym.def_span.is_empty() {
            spans.insert((sym.def_span.start, sym.def_span.end));
        }
        for r in res.checked.references_of(sym_id) {
            if !r.is_empty() {
                spans.insert((r.start, r.end));
            }
        }
        let edits: Vec<Value> = spans
            .into_iter()
            .map(|(s, e)| {
                json!({
                    "range": span_to_lsp_range(file, Span::new(res.file, s, e)),
                    "newText": new_name
                })
            })
            .collect();

        let mut changes = serde_json::Map::new();
        changes.insert(uri.to_string(), json!(edits));
        Ok(json!({ "changes": changes }))
    }

    // ---------- Signature Help ----------

    pub fn signature_help(&self, uri: &str, line_0: usize, col_0: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return Value::Null;
        };
        let off = floor_char_boundary(src, lsp_pos_to_offset(src, line_0, col_0) as usize);
        let prefix = &src[..off];

        // Forward lexer-aware scan over `prefix` skipping strings and comments
        // so commas and parentheses inside literals never corrupt active parameter count.
        let mut stack: Vec<(u8, usize, usize)> = Vec::new();
        let bytes = prefix.as_bytes();
        let mut i = 0usize;
        let mut in_str: Option<u8> = None;
        let mut comment_depth = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if comment_depth > 0 {
                if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    comment_depth += 1;
                    i += 2;
                    continue;
                }
                if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    comment_depth -= 1;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }
            if let Some(q) = in_str {
                if b == b'\\' {
                    i += 2;
                    continue;
                }
                if b == q {
                    in_str = None;
                }
                i += 1;
                continue;
            }
            if b == b'"' || b == b'\'' {
                in_str = Some(b);
                i += 1;
                continue;
            }
            if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                comment_depth = 1;
                i += 2;
                continue;
            }
            match b {
                b'(' | b'[' | b'{' => stack.push((b, i, 0)),
                b')' | b']' | b'}' => {
                    let expected = match b {
                        b')' => b'(',
                        b']' => b'[',
                        _ => b'{',
                    };
                    if stack.last().is_some_and(|&(d, _, _)| d == expected) {
                        stack.pop();
                    }
                }
                b',' => {
                    if let Some(top) = stack.last_mut() {
                        top.2 += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let Some(&(b'(', paren_idx, active_param)) = stack.last() else {
            return Value::Null;
        };

        // Extract callee path before `(` (including module prefix like `ode.solve` or `ad.deriv`)
        let before = prefix[..paren_idx].trim_end().trim_end_matches('.');
        let start = before
            .char_indices()
            .rev()
            .find(|&(_, c)| !(c.is_alphanumeric() || c == '_' || c == '.'))
            .map(|(p, c)| p + c.len_utf8())
            .unwrap_or(0);
        let callee = &before[start..];
        if callee.is_empty() {
            return Value::Null;
        }

        // Check user-defined functions first
        if let Some(finfo) = res.checked.functions.get(callee) {
            let params_str: Vec<String> = finfo
                .params
                .iter()
                .map(|(n, t)| format!("{n}: {t}"))
                .collect();
            let label = if finfo.ret == Ty::Unit {
                format!("fn {}({})", finfo.name, params_str.join(", "))
            } else {
                format!("fn {}({}) -> {}", finfo.name, params_str.join(", "), finfo.ret)
            };
            let params_json: Vec<Value> = params_str.iter().map(|p| json!({ "label": p })).collect();
            let mut sig_obj = json!({
                "label": label,
                "parameters": params_json
            });
            if let Some(doc) = &finfo.doc {
                sig_obj["documentation"] = json!({ "kind": "markdown", "value": doc });
            }
            return json!({
                "signatures": [sig_obj],
                "activeSignature": 0,
                "activeParameter": active_param.min(params_json.len().saturating_sub(1))
            });
        }

        // Builtin & stdlib signatures from canonical compiler registry (`sciscript_ty::builtins`)
        if let Some(sig) = sciscript_ty::builtins::lookup_builtin(callee) {
            let params_json: Vec<Value> = sig.params.iter().map(|p| json!({ "label": p })).collect();
            return json!({
                "signatures": [{
                    "label": sig.format_signature(),
                    "documentation": { "kind": "markdown", "value": sig.doc },
                    "parameters": params_json
                }],
                "activeSignature": 0,
                "activeParameter": active_param.min(params_json.len().saturating_sub(1))
            });
        }

        // Method call signature help via receiver type resolution (`fig.line(`, `my_plot.save(`, ...)
        if let Some(dot_idx) = before.rfind('.') {
            let method_name = &before[dot_idx + 1..];
            if !method_name.is_empty()
                && method_name.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                let recv_prefix = before[..dot_idx].trim_end();
                let enclosing_fn = enclosing_function_at(res, off);
                if let Some(recv_ty) = resolve_receiver_type(res, enclosing_fn, off, recv_prefix) {
                    if let Some(def) = sciscript_ty::builtins::lookup_type_member(&recv_ty, method_name) {
                        let params_json: Vec<Value> =
                            def.params.iter().map(|p| json!({ "label": p })).collect();
                        return json!({
                            "signatures": [{
                                "label": def.format_signature(),
                                "documentation": { "kind": "markdown", "value": def.doc },
                                "parameters": params_json
                            }],
                            "activeSignature": 0,
                            "activeParameter": active_param.min(params_json.len().saturating_sub(1))
                        });
                    }
                }
            }
        }
        Value::Null
    }

    // ---------- Code Actions / Quick Fixes ----------

    pub fn code_actions(&self, uri: &str, start_line: usize, end_line: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        let file = res.sources.get(res.file);
        let mut actions = Vec::new();

        // 1. Diagnostic-driven Quick Fixes
        for d in res.diags.items() {
            let Some(lbl) = d.labels.first() else {
                continue;
            };
            let diag_line = file.line_col(lbl.span.start).line.saturating_sub(1);
            if diag_line < start_line.saturating_sub(1) || diag_line > end_line + 1 {
                continue;
            }

            // E0206: Assigning to immutable `let` variable -> Quick Fix: change `let` to `var`!
            if d.code == Some("E0206") {
                if let Some(sym_id) = res.checked.symbol_at(lbl.span.start) {
                    let sym = res.checked.symbol(sym_id);
                    let decl_slice = file.slice(sym.full_span);
                    if decl_slice.starts_with("let") {
                        let let_span =
                            Span::new(res.file, sym.full_span.start, sym.full_span.start + 3);
                        actions.push(json!({
                            "title": format!("Change `let {}` to `var {}`", sym.name, sym.name),
                            "kind": "quickfix",
                            "isPreferred": true,
                            "edit": {
                                "changes": {
                                    uri: [{
                                        "range": span_to_lsp_range(file, let_span),
                                        "newText": "var"
                                    }]
                                }
                            }
                        }));
                    }
                }
            }

            // E0204: `int` combined with `float` -> Quick Fix: cast the `int` operand to `float`
            if d.code == Some("E0204")
                && (d.message.contains("`int` and `float`")
                    || d.message.contains("`float` and `int`"))
            {
                let int_subspan = res
                    .checked
                    .expr_types
                    .iter()
                    .filter(|&(&(s, e), ty)| {
                        *ty == Ty::Int
                            && s >= lbl.span.start
                            && e <= lbl.span.end
                            && (s > lbl.span.start || e < lbl.span.end)
                    })
                    .max_by_key(|&(&(s, e), _)| e.saturating_sub(s))
                    .map(|(&(s, e), _)| Span::new(res.file, s, e));

                if let Some(target_span) = int_subspan {
                    let snippet = file.slice(target_span);
                    actions.push(json!({
                        "title": format!("Cast `{snippet}` to `float`"),
                        "kind": "quickfix",
                        "edit": {
                            "changes": {
                                uri: [{
                                    "range": span_to_lsp_range(file, target_span),
                                    "newText": format!("({snippet}) as float")
                                }]
                            }
                        }
                    }));
                }
            }
        }

        // 2. Refactoring: Insert explicit inferred type & SI unit annotation on `let`/`var`
        for hint in &res.checked.inlay_hints {
            let lc = file.line_col(hint.offset);
            let hline = lc.line.saturating_sub(1);
            if hline >= start_line && hline <= end_line {
                let pos = offset_to_lsp_pos(file, hint.offset);
                let _ = src;
                actions.push(json!({
                    "title": format!("Insert explicit type annotation `{}`", hint.label),
                    "kind": "refactor.rewrite",
                    "edit": {
                        "changes": {
                            uri: [{
                                "range": { "start": pos, "end": pos },
                                "newText": hint.label
                            }]
                        }
                    }
                }));
            }
        }

        json!(actions)
    }

    // ---------- Document Highlights (Read vs. Write) ----------

    pub fn document_highlights(&self, uri: &str, line_0: usize, col_0: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        let off = lsp_pos_to_offset(src, line_0, col_0);
        let Some(sym_id) = res.checked.symbol_at(off) else {
            return json!([]);
        };
        let file = res.sources.get(res.file);
        let sym = res.checked.symbol(sym_id);

        let mut highlights = Vec::new();
        if !sym.def_span.is_empty() {
            highlights.push(json!({
                "range": span_to_lsp_range(file, sym.def_span),
                "kind": 3 // Write (definition)
            }));
        }
        for r in &res.checked.refs {
            if r.symbol == sym_id && !r.span.is_empty() {
                highlights.push(json!({
                    "range": span_to_lsp_range(file, r.span),
                    "kind": if r.is_write { 3 } else { 2 } // 3=Write, 2=Read
                }));
            }
        }
        json!(highlights)
    }

    // ---------- CodeLens (`▶ Run` / `▶ Run Test`) ----------

    pub fn code_lenses(&self, uri: &str) -> Value {
        let Some((_, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        let file = res.sources.get(res.file);
        let mut lenses = Vec::new();

        for sym in &res.checked.symbols {
            if sym.kind != SymbolKind::Function {
                continue;
            }
            if sym.name == "main" {
                lenses.push(json!({
                    "range": span_to_lsp_range(file, sym.def_span),
                    "command": {
                        "title": "▶ Run",
                        "command": "sciscript.runFile",
                        "arguments": [uri]
                    }
                }));
            } else if sym.is_test {
                lenses.push(json!({
                    "range": span_to_lsp_range(file, sym.def_span),
                    "command": {
                        "title": "▶ Run Test",
                        "command": "sciscript.testFile",
                        "arguments": [uri]
                    }
                }));
            }
        }
        json!(lenses)
    }

    // ---------- Semantic Tokens (Full Delta-Encoded) ----------

    pub fn semantic_tokens(&self, uri: &str) -> Value {
        let Some((_, res)) = self.docs.get(uri) else {
            return json!({ "data": [] });
        };
        let file = res.sources.get(res.file);

        // Collect `(line, start_col, length, token_type, modifiers)`
        let mut raw: Vec<(usize, usize, usize, u32, u32)> = Vec::new();

        let type_idx = |kind: SymbolKind| -> u32 {
            match kind {
                SymbolKind::Function => 0,
                SymbolKind::Struct => 1,
                SymbolKind::Enum => 2,
                SymbolKind::Parameter => 3,
                SymbolKind::Variable => 4,
                SymbolKind::Field => 5,
                SymbolKind::TypeAlias => 6,
                SymbolKind::Unit => 7,
                SymbolKind::Const => 8,
            }
        };

        let mut push_span = |span: Span, kind: SymbolKind, is_decl: bool, mutable: bool| {
            if span.is_empty() {
                return;
            }
            let s = file.line_col(span.start);
            let e = file.line_col(span.end);
            if s.line != e.line {
                return;
            }
            let line_str = file.line_text(s.line);
            let start_u16: usize = line_str
                .chars()
                .take(s.col.saturating_sub(1))
                .map(|c| c.len_utf16())
                .sum();
            let len_u16: usize = file.slice(span).chars().map(|c| c.len_utf16()).sum();
            if len_u16 == 0 {
                return;
            }
            let mut mods = 0u32;
            if is_decl {
                mods |= 1 << 0; // declaration
            }
            if mutable {
                mods |= 1 << 1; // modification (mutable var)
            } else if matches!(kind, SymbolKind::Variable | SymbolKind::Const) {
                mods |= 1 << 2; // readonly
            }
            raw.push((s.line - 1, start_u16, len_u16, type_idx(kind), mods));
        };

        for sym in &res.checked.symbols {
            push_span(sym.def_span, sym.kind, true, sym.mutable);
        }
        for r in &res.checked.refs {
            let sym = res.checked.symbol(r.symbol);
            push_span(r.span, sym.kind, false, sym.mutable || r.is_write);
        }

        // Sort and deduplicate by (line, start_col)
        raw.sort_by_key(|&(l, c, _, _, _)| (l, c));
        raw.dedup_by_key(|t| (t.0, t.1));

        // LSP delta encoding
        let mut data: Vec<u32> = Vec::with_capacity(raw.len() * 5);
        let (mut prev_line, mut prev_col) = (0usize, 0usize);
        for (line, col, len, ty, mods) in raw {
            let dl = line - prev_line;
            let dc = if dl == 0 { col - prev_col } else { col };
            data.push(dl as u32);
            data.push(dc as u32);
            data.push(len as u32);
            data.push(ty);
            data.push(mods);
            prev_line = line;
            prev_col = col;
        }
        json!({ "data": data })
    }

    // ---------- Formatting & Folding Ranges ----------

    pub fn formatting(&self, uri: &str, tab_size: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        let formatted = format_document(src, tab_size);
        if formatted == *src {
            return json!([]);
        }
        let file = res.sources.get(res.file);
        let end_pos = offset_to_lsp_pos(file, src.len() as u32);
        json!([{
            "range": {
                "start": { "line": 0, "character": 0 },
                "end": end_pos
            },
            "newText": formatted
        }])
    }

    pub fn folding_ranges(&self, uri: &str) -> Value {
        let Some((src, _)) = self.docs.get(uri) else {
            return json!([]);
        };
        json!(compute_folding_ranges(src))
    }

    // ---------- Call Hierarchy ----------

    pub fn prepare_call_hierarchy(&self, uri: &str, line_0: usize, col_0: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return Value::Null;
        };
        let off = lsp_pos_to_offset(src, line_0, col_0);
        let Some(sym_id) = res.checked.symbol_at(off) else {
            return Value::Null;
        };
        let sym = res.checked.symbol(sym_id);
        if sym.kind != SymbolKind::Function {
            return Value::Null;
        }
        let file = res.sources.get(res.file);
        json!([make_call_hierarchy_item(uri, file, sym)])
    }

    pub fn incoming_calls(&self, item: &Value) -> Value {
        let Some(uri) = item["uri"].as_str() else {
            return json!([]);
        };
        let Some(sym_idx) = item["data"]["symbolId"].as_u64() else {
            return json!([]);
        };
        let Some((_, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        if (sym_idx as usize) >= res.checked.symbols.len() {
            return json!([]);
        }
        let file = res.sources.get(res.file);
        let target_id = SymbolId(sym_idx as u32);

        let mut by_caller: IndexMap<SymbolId, Vec<Span>> = IndexMap::new();
        for edge in &res.checked.calls {
            if edge.callee == target_id {
                by_caller
                    .entry(edge.caller)
                    .or_default()
                    .push(edge.call_span);
            }
        }

        let out: Vec<Value> = by_caller
            .into_iter()
            .map(|(caller_id, spans)| {
                let caller = res.checked.symbol(caller_id);
                let ranges: Vec<Value> = spans
                    .into_iter()
                    .map(|s| span_to_lsp_range(file, s))
                    .collect();
                json!({
                    "from": make_call_hierarchy_item(uri, file, caller),
                    "fromRanges": ranges
                })
            })
            .collect();
        json!(out)
    }

    pub fn outgoing_calls(&self, item: &Value) -> Value {
        let Some(uri) = item["uri"].as_str() else {
            return json!([]);
        };
        let Some(sym_idx) = item["data"]["symbolId"].as_u64() else {
            return json!([]);
        };
        let Some((_, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        if (sym_idx as usize) >= res.checked.symbols.len() {
            return json!([]);
        }
        let file = res.sources.get(res.file);
        let caller_id = SymbolId(sym_idx as u32);

        let mut by_callee: IndexMap<SymbolId, Vec<Span>> = IndexMap::new();
        for edge in &res.checked.calls {
            if edge.caller == caller_id {
                by_callee
                    .entry(edge.callee)
                    .or_default()
                    .push(edge.call_span);
            }
        }

        let out: Vec<Value> = by_callee
            .into_iter()
            .map(|(callee_id, spans)| {
                let callee = res.checked.symbol(callee_id);
                let ranges: Vec<Value> = spans
                    .into_iter()
                    .map(|s| span_to_lsp_range(file, s))
                    .collect();
                json!({
                    "to": make_call_hierarchy_item(uri, file, callee),
                    "fromRanges": ranges
                })
            })
            .collect();
        json!(out)
    }

    // ---------- Document Symbols, Workspace Symbols, Inlay Hints, Completions ----------

    pub fn document_symbols(&self, uri: &str) -> Value {
        let Some((_, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        let file = res.sources.get(res.file);
        let mut top = Vec::new();
        for sym in &res.checked.symbols {
            if sym.container.is_some() || sym.name.is_empty() || sym.name == "<error>" {
                continue;
            }
            let Some(lsp_kind) = top_symbol_kind(sym.kind) else {
                continue;
            };
            let children: Vec<Value> = res
                .checked
                .symbols
                .iter()
                .filter(|c| {
                    c.container.as_deref() == Some(sym.name.as_str())
                        && !c.name.is_empty()
                        && c.name != "<error>"
                })
                .map(|c| {
                    let ckind = match c.kind {
                        SymbolKind::Field => 8,
                        _ => 13,
                    };
                    let outer = c.full_span.merge(c.def_span);
                    json!({
                        "name": c.name,
                        "detail": c.ty.to_string(),
                        "kind": ckind,
                        "range": span_to_lsp_range(file, outer),
                        "selectionRange": span_to_lsp_range(file, c.def_span),
                    })
                })
                .collect();
            let outer = sym.full_span.merge(sym.def_span);
            top.push(json!({
                "name": sym.name,
                "detail": sym.ty.to_string(),
                "kind": lsp_kind,
                "range": span_to_lsp_range(file, outer),
                "selectionRange": span_to_lsp_range(file, sym.def_span),
                "children": children,
            }));
        }
        json!(top)
    }

    pub fn workspace_symbols(&self, query: &str) -> Value {
        let q = query.to_lowercase();
        let mut results = Vec::new();
        for (uri, (_, res)) in &self.docs {
            let file = res.sources.get(res.file);
            for sym in &res.checked.symbols {
                if sym.container.is_some() {
                    continue;
                }
                let Some(lsp_kind) = top_symbol_kind(sym.kind) else {
                    continue;
                };
                if !q.is_empty() && !sym.name.to_lowercase().contains(&q) {
                    continue;
                }
                results.push(json!({
                    "name": sym.name,
                    "kind": lsp_kind,
                    "location": {
                        "uri": uri,
                        "range": span_to_lsp_range(file, sym.def_span)
                    }
                }));
            }
        }
        json!(results)
    }

    pub fn inlay_hints(&self, uri: &str) -> Value {
        let Some((_, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        let file = res.sources.get(res.file);
        let hints: Vec<Value> = res
            .checked
            .inlay_hints
            .iter()
            .map(|h| {
                let pos = offset_to_lsp_pos(file, h.offset);
                json!({
                    "position": pos,
                    "label": h.label,
                    "kind": 1,
                    "paddingLeft": false,
                    "paddingRight": false
                })
            })
            .collect();
        json!(hints)
    }

    pub fn completions(&self, uri: &str, line_0: usize, col_0: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return json!([]);
        };
        let off = floor_char_boundary(src, lsp_pos_to_offset(src, line_0, col_0) as usize);
        let prefix = &src[..off];

        // Determine enclosing function for scoped local variable & member completions
        let enclosing_fn = enclosing_function_at(res, off);

        // 1. Inside unit brackets `[...` (only after number, `in`, `float`, or `complex`)
        let last_open = prefix.rfind('[');
        let last_close = prefix.rfind(']');
        if let Some(open_pos) = last_open {
            if last_close.is_none() || last_open > last_close {
                let before_bracket = prefix[..open_pos].trim_end();
                let is_unit_context = before_bracket
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_digit())
                    || before_bracket.ends_with(" in")
                    || before_bracket == "in"
                    || before_bracket.ends_with("float")
                    || before_bracket.ends_with("complex");
                if is_unit_context {
                    let units = [
                        ("m", "SI meter (Length)"),
                        ("km", "kilometer (1000 m)"),
                        ("cm", "centimeter (0.01 m)"),
                        ("mm", "millimeter (0.001 m)"),
                        ("s", "SI second (Time)"),
                        ("ms", "millisecond (0.001 s)"),
                        ("min", "minute (60 s)"),
                        ("h", "hour (3600 s)"),
                        ("kg", "SI kilogram (Mass)"),
                        ("g", "gram (0.001 kg)"),
                        ("N", "SI newton [kg*m/s^2]"),
                        ("kN", "kilonewton (1000 N)"),
                        ("Pa", "SI pascal [N/m^2]"),
                        ("kPa", "kilopascal (1000 Pa)"),
                        ("MPa", "megapascal (1e6 Pa)"),
                        ("GPa", "gigapascal (1e9 Pa)"),
                        ("J", "SI joule [N*m]"),
                        ("kJ", "kilojoule (1000 J)"),
                        ("W", "SI watt [J/s]"),
                        ("Hz", "SI hertz [1/s]"),
                        ("V", "SI volt [W/A]"),
                        ("A", "SI ampere"),
                        ("Ω", "SI ohm [V/A]"),
                        ("F", "SI farad"),
                        ("H", "SI henry"),
                        ("K", "SI kelvin (Temperature)"),
                        ("degC", "degree Celsius (affine -> K)"),
                        ("rad", "radian (Angle)"),
                        ("deg", "degree (Angle)"),
                        ("m/s", "velocity [m/s]"),
                        ("m/s^2", "acceleration [m/s^2]"),
                        ("km/h", "velocity [km/h]"),
                        ("N/m", "stiffness [N/m]"),
                    ];
                    return json!(units
                        .iter()
                        .map(|(l, d)| json!({ "label": l, "detail": d, "kind": 11 }))
                        .collect::<Vec<_>>());
                }
            }
        }

        // 2. Member access after `<expr>.` (`fig.`, `plot.`, `sol.t.`, `sol.y[0].`, `use std.`)
        if let Some(dot_pos) = prefix.rfind('.') {
            let after_dot = &prefix[dot_pos + 1..];
            if after_dot.chars().all(|c| c.is_alphanumeric() || c == '_') {
                let before_dot = prefix[..dot_pos].trim_end();
                if let Some(ty) = resolve_receiver_type(res, enclosing_fn, off, before_dot) {
                    let items: Vec<Value> = sciscript_ty::builtins::type_members(&ty, &res.checked)
                        .iter()
                        .map(member_to_completion)
                        .collect();
                    if !items.is_empty() {
                        return json!(items);
                    }
                }
            }
        }

        // 3. General in-scope symbols + canonical compiler builtins + stdlib modules & constants
        let mut items = Vec::new();
        let mut seen = BTreeSet::new();
        for sym in &res.checked.symbols {
            if sym.kind == SymbolKind::Field || sym.name.is_empty() || sym.name == "<error>" {
                continue;
            }
            let in_scope = match &sym.container {
                None => true,
                Some(c) => {
                    enclosing_fn == Some(c.as_str()) && (sym.def_span.start as usize) <= off
                }
            };
            if !in_scope {
                continue;
            }
            if seen.insert(sym.name.clone()) {
                let kind = match sym.kind {
                    SymbolKind::Function => 3,
                    SymbolKind::Struct => 22,
                    SymbolKind::Enum => 13,
                    SymbolKind::Const | SymbolKind::Unit => 21,
                    _ => 6,
                };
                let mut item = json!({
                    "label": sym.name,
                    "detail": sym.ty.to_string(),
                    "kind": kind
                });
                if let Some(d) = &sym.doc {
                    item["documentation"] = json!({ "kind": "markdown", "value": d });
                }
                items.push(item);
            }
        }
        for b in sciscript_ty::builtins::global_builtins() {
            if seen.insert(b.name.to_string()) {
                items.push(json!({
                    "label": b.name,
                    "detail": b.format_signature(),
                    "documentation": { "kind": "markdown", "value": b.doc },
                    "kind": 3
                }));
            }
        }
        for c in sciscript_ty::builtins::BUILTIN_CONSTS {
            if seen.insert(c.name.to_string()) {
                items.push(json!({
                    "label": c.name,
                    "detail": c.ty,
                    "documentation": { "kind": "markdown", "value": c.doc },
                    "kind": 21
                }));
            }
        }
        for m in sciscript_ty::builtins::std_modules() {
            if seen.insert(m.name.to_string()) {
                items.push(json!({
                    "label": m.name,
                    "detail": format!("module {}", m.path),
                    "documentation": { "kind": "markdown", "value": m.doc },
                    "kind": 9
                }));
            }
        }
        json!(items)
    }
}

// ---------- Helpers ----------

fn top_symbol_kind(kind: SymbolKind) -> Option<u32> {
    Some(match kind {
        SymbolKind::Function => 12,
        SymbolKind::Struct => 23,
        SymbolKind::Enum => 10,
        SymbolKind::Const | SymbolKind::Unit => 14,
        SymbolKind::TypeAlias => 26,
        _ => return None,
    })
}

fn make_call_hierarchy_item(uri: &str, file: &SourceFile, sym: &SymbolDef) -> Value {
    json!({
        "name": sym.name,
        "kind": 12, // Function
        "detail": sym.ty.to_string(),
        "uri": uri,
        "range": span_to_lsp_range(file, sym.full_span),
        "selectionRange": span_to_lsp_range(file, sym.def_span),
        "data": { "symbolId": sym.id.0 }
    })
}

fn enclosing_function_at(res: &CheckResult, off: usize) -> Option<&str> {
    res.checked
        .symbols
        .iter()
        .filter(|s| {
            s.kind == SymbolKind::Function
                && s.container.is_none()
                && (s.full_span.start as usize) <= off
                && off <= (s.full_span.end as usize)
        })
        .min_by_key(|s| s.full_span.len())
        .map(|s| s.name.as_str())
        .or_else(|| {
            res.checked
                .symbols
                .iter()
                .filter(|s| {
                    s.kind == SymbolKind::Function
                        && s.container.is_none()
                        && (s.def_span.start as usize) <= off
                })
                .max_by_key(|s| s.def_span.start)
                .map(|s| s.name.as_str())
        })
}

fn resolve_receiver_type(
    res: &CheckResult,
    enclosing_fn: Option<&str>,
    off: usize,
    before_dot: &str,
) -> Option<Ty> {
    // 1. Call or index expression directly preceding `.` (e.g. `plot.figure().`, `sol.y[0].`, `fig.axes().`)
    if before_dot.ends_with(')') || before_dot.ends_with(']') {
        let end_off = before_dot.len() as u32;
        if let Some((_, ty)) = res
            .checked
            .expr_types
            .iter()
            .filter(|&(&(_, e), ty)| e == end_off && *ty != Ty::Error)
            .min_by_key(|&(&(s, e), _)| e.saturating_sub(s))
        {
            return Some(ty.clone());
        }
    }

    // 2. Identifier or dotted field chain (`fig`, `plot`, `sol.t`, `a.b`)
    let chain_start = before_dot
        .char_indices()
        .rev()
        .find(|&(_, c)| !(c.is_alphanumeric() || c == '_' || c == '.'))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    let chain = &before_dot[chain_start..];
    let segments: Vec<&str> = chain.split('.').filter(|s| !s.is_empty()).collect();
    if segments.is_empty() {
        return None;
    }

    let root_name = segments[0];
    // Resolve in-scope user symbols first so locals always take precedence over module names
    let mut cur_ty = enclosing_fn
        .and_then(|fn_name| {
            res.checked
                .symbols
                .iter()
                .rev()
                .find(|s| {
                    s.name == root_name
                        && s.container.as_deref() == Some(fn_name)
                        && (s.def_span.start as usize) <= off
                })
                .map(|s| s.ty.clone())
        })
        .or_else(|| {
            res.checked
                .symbols
                .iter()
                .find(|s| s.name == root_name && s.container.is_none())
                .map(|s| s.ty.clone())
        });

    if cur_ty.is_none() && segments.len() == 1 {
        if root_name == "std"
            || root_name == "c"
            || sciscript_ty::builtins::lookup_module(root_name).is_some()
        {
            return Some(Ty::Handle(format!("mod:{root_name}")));
        }
    }

    for &seg in &segments[1..] {
        cur_ty = match cur_ty {
            Some(Ty::Struct(sname)) => res
                .checked
                .structs
                .get(&sname)
                .and_then(|info| info.fields.get(seg).cloned()),
            Some(Ty::Handle(h)) if h == "OdeSolution" => match seg {
                "t" => Some(Ty::Vec(
                    Box::new(Ty::float_dimless()),
                    sciscript_ty::ShapeDim::Dynamic,
                )),
                "y" => Some(Ty::Vec(
                    Box::new(Ty::Vec(
                        Box::new(Ty::float_dimless()),
                        sciscript_ty::ShapeDim::Dynamic,
                    )),
                    sciscript_ty::ShapeDim::Dynamic,
                )),
                _ => None,
            },
            Some(Ty::Mat(e, r, c)) if seg == "T" || seg == "H" => Some(Ty::Mat(e, c, r)),
            Some(Ty::Complex(d)) if seg == "re" || seg == "im" => Some(Ty::Float(d)),
            _ => None,
        };
    }

    cur_ty
}

fn member_to_completion(m: &sciscript_ty::builtins::MemberInfo) -> Value {
    let kind = match m.kind {
        sciscript_ty::builtins::MemberKind::Function => 3,
        sciscript_ty::builtins::MemberKind::Method => 2,
        sciscript_ty::builtins::MemberKind::Field => 5,
        sciscript_ty::builtins::MemberKind::Constant => 21,
        sciscript_ty::builtins::MemberKind::Module => 9,
    };
    let mut item = json!({
        "label": m.name,
        "detail": m.detail,
        "kind": kind
    });
    if let Some(d) = &m.doc {
        item["documentation"] = json!({ "kind": "markdown", "value": d });
    }
    item
}

fn format_builtin_hover(name: &str) -> String {
    sciscript_ty::builtins::format_builtin_hover(name)
}

fn format_symbol_hover(checked: &sciscript_ty::CheckedProgram, sym: &SymbolDef) -> String {
    match sym.kind {
        SymbolKind::Function => {
            if let Some(finfo) = checked.functions.get(&sym.name) {
                let params: Vec<String> = finfo
                    .params
                    .iter()
                    .map(|(n, t)| format!("{n}: {t}"))
                    .collect();
                if finfo.ret == Ty::Unit {
                    format!("fn {}({})", finfo.name, params.join(", "))
                } else {
                    format!("fn {}({}) -> {}", finfo.name, params.join(", "), finfo.ret)
                }
            } else {
                format!("fn {}: {}", sym.name, sym.ty)
            }
        }
        SymbolKind::Struct => format!("struct {}", sym.name),
        SymbolKind::Enum => format!("enum {}", sym.name),
        SymbolKind::Parameter => format!("param {}: {}", sym.name, sym.ty),
        SymbolKind::Field => {
            if let Some(c) = &sym.container {
                format!("(field) {c}.{}: {}", sym.name, sym.ty)
            } else {
                format!("(field) {}: {}", sym.name, sym.ty)
            }
        }
        SymbolKind::Variable => {
            let kw = if sym.mutable { "var" } else { "let" };
            format!("{kw} {}: {}", sym.name, sym.ty)
        }
        SymbolKind::Const => format!("const {}: {}", sym.name, sym.ty),
        SymbolKind::Unit => format!("unit {}: {}", sym.name, sym.ty),
        SymbolKind::TypeAlias => format!("type {} = {}", sym.name, sym.ty),
    }
}

fn is_valid_ident(s: &str) -> bool {
    const RESERVED: &[&str] = &[
        "as", "assert", "break", "const", "continue", "dim", "else", "enum", "false", "fn", "for",
        "if", "impl", "in", "let", "match", "mod", "mut", "pub", "return", "struct", "trait",
        "true", "type", "unit", "use", "var", "where", "while",
    ];
    if s.is_empty() || RESERVED.contains(&s) {
        return false;
    }
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    if !(first == '_' || first.is_alphabetic()) {
        return false;
    }
    chars.all(|c| c == '_' || c.is_alphanumeric())
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let stripped = uri.strip_prefix("file://")?;
    Some(PathBuf::from(stripped.replace("%20", " ")))
}

fn path_to_uri(path: &Path) -> String {
    format!("file://{}", path.display().to_string().replace(' ', "%20"))
}

fn extract_doc_pos(params: &Value) -> Option<(&str, usize, usize)> {
    let uri = params["textDocument"]["uri"].as_str()?;
    let line = params["position"]["line"].as_u64()? as usize;
    let col = params["position"]["character"].as_u64()? as usize;
    Some((uri, line, col))
}

fn lsp_pos_to_offset(src: &str, line_0: usize, utf16_col: usize) -> u32 {
    let mut offset = 0usize;
    for (idx, line_str) in src.split_inclusive('\n').enumerate() {
        if idx == line_0 {
            let mut units = 0usize;
            for ch in line_str.chars() {
                if ch == '\n' || ch == '\r' || units >= utf16_col {
                    break;
                }
                units += ch.len_utf16();
                offset += ch.len_utf8();
            }
            return offset as u32;
        }
        offset += line_str.len();
    }
    src.len() as u32
}

fn offset_to_lsp_pos(file: &SourceFile, offset: u32) -> Value {
    let off = (offset as usize).min(file.src.len());
    let lc = file.line_col(off as u32);
    let line_str = file.line_text(lc.line);
    let utf16_col: usize = line_str
        .chars()
        .take(lc.col.saturating_sub(1))
        .map(|c| c.len_utf16())
        .sum();
    json!({ "line": lc.line.saturating_sub(1), "character": utf16_col })
}

fn span_to_lsp_range(file: &SourceFile, span: Span) -> Value {
    let start_off = floor_char_boundary(&file.src, span.start as usize);
    let end_off = if (span.end as usize) > start_off {
        floor_char_boundary(&file.src, span.end as usize)
    } else if let Some(ch) = file.src[start_off..].chars().next() {
        start_off + ch.len_utf8()
    } else {
        start_off
    };
    let start = offset_to_lsp_pos(file, start_off as u32);
    let end = offset_to_lsp_pos(file, end_off as u32);
    json!({ "start": start, "end": end })
}

fn read_rpc_message(reader: &mut impl BufRead) -> io::Result<Option<Value>> {
    let mut content_len: usize = 0;
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            content_len = rest.trim().parse().unwrap_or(0);
        }
    }
    if content_len == 0 {
        return Ok(None);
    }
    let mut buf = vec![0u8; content_len];
    reader.read_exact(&mut buf)?;
    let val = serde_json::from_slice(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(val))
}

fn write_rpc_message(writer: &mut impl Write, val: &Value) -> io::Result<()> {
    let body = serde_json::to_vec(val).unwrap();
    write!(writer, "Content-Length: {}\r\n\r\n", body.len())?;
    writer.write_all(&body)?;
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsp_signature_help_active_param() {
        let mut srv = LspServer::default();
        let src = "fn drag(rho: float[kg/m^3], v: float[m/s], cd: float) -> float {\n    0.5 * rho * v^2 * cd\n}\nfn main() {\n    let x = drag(1.225 [kg/m^3], 30.0 [m/s])\n}\n";
        srv.update_doc("file:///sig.sci".into(), src.into());
        // Cursor right after comma in `drag(1.225 [kg/m^3], |30.0` (line 4, col 33)
        let help = srv.signature_help("file:///sig.sci", 4, 33);
        assert_eq!(help["activeParameter"], 1);
        assert!(help["signatures"][0]["label"].as_str().unwrap().contains("rho: float"));
    }

    #[test]
    fn lsp_code_action_let_to_var_and_insert_type() {
        let mut srv = LspServer::default();
        let src = "fn main() {\n    let x = 1.0 [m]\n    x = 2.0 [m]\n}\n";
        srv.update_doc("file:///qa.sci".into(), src.into());

        // On line 2 (E0206 error): offers "Change `let x` to `var x`"
        let actions = srv.code_actions("file:///qa.sci", 2, 2);
        let arr = actions.as_array().unwrap();
        assert!(
            arr.iter()
                .any(|a| a["title"].as_str().unwrap().contains("Change `let x` to `var x`")),
            "got actions: {actions}"
        );

        // On line 1: offers "Insert explicit type annotation `: float[m]`"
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

        // Document highlights on `a` (line 6, col 8): def (Write=3), LHS write (Write=3), arg read (Read=2)
        let hl = srv.document_highlights("file:///all.sci", 6, 8);
        let harr = hl.as_array().unwrap();
        assert_eq!(harr.len(), 3, "expected 3 highlights for `a`, got {hl}");
        assert!(harr.iter().any(|h| h["kind"] == 2));
        assert!(harr.iter().any(|h| h["kind"] == 3));

        // CodeLens: `▶ Run Test` on `test_helper` + `▶ Run` on `main`
        let lenses = srv.code_lenses("file:///all.sci");
        let titles: Vec<&str> = lenses
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["command"]["title"].as_str().unwrap())
            .collect();
        assert_eq!(titles, vec!["▶ Run Test", "▶ Run"]);

        // Semantic tokens non-empty and multiple of 5
        let st = srv.semantic_tokens("file:///all.sci");
        let data = st["data"].as_array().unwrap();
        assert!(!data.is_empty() && data.len() % 5 == 0);

        // Call hierarchy: `helper` has incoming calls from `test_helper` and `main`
        let prep = srv.prepare_call_hierarchy("file:///all.sci", 0, 3);
        let item = &prep.as_array().unwrap()[0];
        let incoming = srv.incoming_calls(item);
        assert_eq!(incoming.as_array().unwrap().len(), 2);

        // `main` has outgoing call to `helper`
        let main_prep = srv.prepare_call_hierarchy("file:///all.sci", 5, 3);
        let outgoing = srv.outgoing_calls(&main_prep.as_array().unwrap()[0]);
        assert_eq!(outgoing.as_array().unwrap().len(), 1);
        assert_eq!(outgoing[0]["to"]["name"], "helper");

        // Workspace symbols search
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

        // Hover `cos` (line 2, col 13) -> fn cos(x: float) -> float + exact range on `cos`
        let h_cos = srv.hover("file:///h.sci", 2, 13);
        assert!(h_cos["contents"]["value"].as_str().unwrap().contains("fn cos(x: float) -> float"));
        assert_eq!(h_cos["range"]["start"]["character"], 12);
        assert_eq!(h_cos["range"]["end"]["character"], 15);

        // Hover `abs` (line 3, col 13) -> fn abs(x: T) -> T
        let h_abs = srv.hover("file:///h.sci", 3, 13);
        assert!(h_abs["contents"]["value"].as_str().unwrap().contains("fn abs(x: T) -> T"));

        // Hover `print` (line 4, col 6) -> fn print(args...)
        let h_print = srv.hover("file:///h.sci", 4, 6);
        assert!(h_print["contents"]["value"].as_str().unwrap().contains("fn print(args...)"));

        // Hover plain word `"hello"` inside string (line 4, col 13) -> Null (no word highlight!)
        assert_eq!(srv.hover("file:///h.sci", 4, 13), Value::Null);

        // Hover interpolated variable `a` inside string (line 4, col 25) -> `let a: float`!
        let h_interp = srv.hover("file:///h.sci", 4, 25);
        assert!(h_interp["contents"]["value"].as_str().unwrap().contains("let a: float"));

        // Hover user function definition `main` (line 0, col 4) -> `fn main()`
        let h_main = srv.hover("file:///h.sci", 0, 4);
        assert_eq!(h_main["contents"]["value"], "```sciscript\nfn main()\n```");

        // Hover user function with docstring -> includes Markdown docstring!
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

        // Exercise references, hover, signature_help, completions near multi-byte chars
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

        // Find references on `fn f` (line 0, col 3): MUST only match `fn f` and `f(x)` in a.sci
        let f_refs = srv.references("file:///a.sci", 0, 3, true);
        let f_arr = f_refs.as_array().unwrap();
        assert_eq!(f_arr.len(), 2, "expected only fn f decl + f(x) call, got {f_refs}");
        assert!(f_arr.iter().all(|loc| loc["uri"] == "file:///a.sci"));
        let f_lines: Vec<u64> = f_arr.iter().map(|loc| loc["range"]["start"]["line"].as_u64().unwrap()).collect();
        assert_eq!(f_lines, vec![0, 9]);

        // Find references on `let f = 42.0` in helper (line 4, col 8): only lines 4 and 5
        let local_f_refs = srv.references("file:///a.sci", 4, 8, true);
        let local_f_lines: Vec<u64> = local_f_refs
            .as_array()
            .unwrap()
            .iter()
            .map(|loc| loc["range"]["start"]["line"].as_u64().unwrap())
            .collect();
        assert_eq!(local_f_lines, vec![4, 5]);

        // Find references on param `x` of `fn f` (line 0, col 5): only lines 0 and 1, NOT main's `x`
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

        // `use std.plot` shows module docs
        let h_use = hover_md(1, "plot");
        assert!(h_use.contains("module std.plot"), "got {h_use}");
        assert!(h_use.contains("ruviz"), "got {h_use}");

        // `ode` vs `solve`
        assert!(hover_md(9, "ode.").contains("module std.ode"));
        let h_solve = hover_md(9, "solve");
        assert!(h_solve.contains("fn ode.solve("), "got {h_solve}");
        assert!(h_solve.contains("RK45"), "got {h_solve}");

        // `sol.t.len()` and `sol.y`
        assert!(hover_md(10, ".t.").contains("OdeSolution.t"));
        let h_len = hover_md(10, "len");
        assert!(h_len.contains("fn Vec.len() -> int"), "got {h_len}");
        assert!(h_len.contains("number of elements"), "got {h_len}");
        assert!(hover_md(11, ".y[").contains("OdeSolution.y"));

        // `plot.figure` and all `Figure` / `Axes` methods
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

        // `signal.fft_mag`, `consts.G`, interpolated `stats.mean`/`stats.std`/`PI`/`max`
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

        // 1. `fig.` mid-function right before another statement!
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
        // Every completion carries both signature detail and markdown docs
        assert!(fig_items
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["detail"].as_str().is_some()
                && c["documentation"]["value"].as_str().is_some()));

        // 2. Partial method typing (`fig.sa`), chained call (`plot.figure().`, `fig.axes().`),
        //    and non-`fig` variable name (`my_chart.`)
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

        // 3. Stdlib module member completions (`use std.`, `plot.`, `stats.`, `signal.`, `ode.`)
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
        assert_eq!(labels(&srv, "file:///mods.sci", 2, 9), vec!["figure"]);
        let stats_labels = labels(&srv, "file:///mods.sci", 3, 10);
        assert!(stats_labels.contains(&"mean".to_string()) && stats_labels.contains(&"std".to_string()));
        assert_eq!(labels(&srv, "file:///mods.sci", 4, 11), vec!["fft_mag"]);
        assert_eq!(labels(&srv, "file:///mods.sci", 5, 8), vec!["solve"]);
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

        // Inside `my_plot.line(x, |x, "lbl")` -> activeParameter = 1
        let sig_line = srv.signature_help("file:///msig.sci", 4, 20);
        assert_eq!(sig_line["activeParameter"], 1);
        assert!(sig_line["signatures"][0]["label"]
            .as_str()
            .unwrap()
            .contains("Figure.line("));

        // Inside `my_plot.size(1200, |720)` -> activeParameter = 1, hover on `size` has docs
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

        // Hover on `my_plot.show()` -> docs for Figure.show(block?: bool)
        let h_show = srv.hover("file:///msig.sci", 6, 13);
        assert!(h_show["contents"]["value"]
            .as_str()
            .unwrap()
            .contains("Figure.show(block?: bool)"));

        // Inside `my_plot.save(|"out.png")` -> activeParameter = 0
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
}
