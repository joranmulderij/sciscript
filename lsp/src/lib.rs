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
use sciscript_ast::ItemKind;
use sciscript_diag::Severity;
use sciscript_driver::{
    check_source_with_packages_and_resolver, stdlib_packages, CheckResult,
};
use sciscript_span::{FileId, SourceFile, Span};
use sciscript_ty::{SymbolDef, SymbolId, SymbolKind, Ty};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};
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
    run_server_io(&mut reader, &mut writer)
}

pub fn run_server_io<R: BufRead, W: Write>(reader: &mut R, writer: &mut W) -> io::Result<()> {
    let mut server = LspServer::default();
    while let Some(msg) = read_rpc_message(reader)? {
        let is_exit = msg.get("method").and_then(|m| m.as_str()) == Some("exit");
        if let Some(responses) = server.handle_message(msg) {
            for resp in responses {
                write_rpc_message(writer, &resp)?;
            }
        }
        if is_exit {
            break;
        }
    }
    Ok(())
}

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
struct CanonicalSymbolKey {
    def_uri: String,
    def_span: (u32, u32),
    kind: SymbolKind,
}

#[derive(Default)]
pub struct LspServer {
    docs: IndexMap<String, (String, CheckResult)>,
    open_uris: BTreeSet<String>,
    workspace_roots: Vec<PathBuf>,
}

impl LspServer {
    pub fn handle_message(&mut self, msg: Value) -> Option<Vec<Value>> {
        let method = msg.get("method").and_then(|m| m.as_str())?;
        let id = msg.get("id").cloned();

        match method {
            "initialize" => {
                let mut roots: Vec<PathBuf> = Vec::new();
                if let Some(folders) = msg["params"]["workspaceFolders"].as_array() {
                    for f in folders {
                        if let Some(u) = f["uri"].as_str() {
                            if let Some(p) = uri_to_path(u) {
                                roots.push(p);
                            }
                        }
                    }
                }
                if roots.is_empty() {
                    if let Some(root_uri) = msg["params"]["rootUri"].as_str() {
                        if let Some(path) = uri_to_path(root_uri) {
                            roots.push(path);
                        }
                    } else if let Some(root_path) = msg["params"]["rootPath"].as_str() {
                        if !root_path.is_empty() {
                            roots.push(PathBuf::from(root_path));
                        }
                    }
                }
                for path in roots {
                    if !self.workspace_roots.contains(&path) {
                        self.workspace_roots.push(path.clone());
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
                            "completionProvider": { "triggerCharacters": [".", "[", "{"] }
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
                self.open_uris.insert(uri.clone());
                let mut out = vec![self.update_doc(uri.clone(), text)];
                out.extend(self.refresh_open_dependents(&uri));
                Some(out)
            }
            "textDocument/didChange" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?.to_string();
                let text = msg["params"]["contentChanges"]
                    .as_array()?
                    .last()?["text"]
                    .as_str()?
                    .to_string();
                self.open_uris.insert(uri.clone());
                let mut out = vec![self.update_doc(uri.clone(), text)];
                out.extend(self.refresh_open_dependents(&uri));
                Some(out)
            }
            "textDocument/didSave" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?.to_string();
                if let Some(text) = msg["params"].get("text").and_then(|t| t.as_str()) {
                    let mut out = vec![self.update_doc(uri.clone(), text.to_string())];
                    out.extend(self.refresh_open_dependents(&uri));
                    Some(out)
                } else if let Some((existing, _)) = self.docs.get(&uri) {
                    let t = existing.clone();
                    let mut out = vec![self.update_doc(uri.clone(), t)];
                    out.extend(self.refresh_open_dependents(&uri));
                    Some(out)
                } else {
                    None
                }
            }
            "textDocument/didClose" => {
                let uri = msg["params"]["textDocument"]["uri"].as_str()?.to_string();
                self.open_uris.remove(&uri);
                // If the closed file exists on disk, reload its on-disk content so discarded unsaved
                // edits do not keep affecting open dependent files.
                let mut out = Vec::new();
                if let Some(path) = uri_to_path(&uri) {
                    if let Ok(disk_text) = std::fs::read_to_string(&path) {
                        let res = self.check_doc(&uri, &disk_text);
                        self.docs.insert(uri.clone(), (disk_text, res));
                        out.extend(self.refresh_open_dependents(&uri));
                    }
                }
                out.push(json!({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": { "uri": uri, "diagnostics": [] }
                }));
                Some(out)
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

    fn check_doc(&self, uri: &str, text: &str) -> CheckResult {
        check_source_with_packages_and_resolver(
            uri,
            text,
            stdlib_packages(),
            &self.workspace_roots,
            |path| {
                let direct_uri = path_to_uri(path);
                if let Some((buf, _)) = self.docs.get(&direct_uri) {
                    return Some(buf.clone());
                }
                if let Ok(canon) = path.canonicalize() {
                    let canon_uri = path_to_uri(&canon);
                    if let Some((buf, _)) = self.docs.get(&canon_uri) {
                        return Some(buf.clone());
                    }
                    for (doc_uri, (buf, _)) in &self.docs {
                        if let Some(doc_path) = uri_to_path(doc_uri) {
                            if doc_path.canonicalize().ok().as_ref() == Some(&canon) {
                                return Some(buf.clone());
                            }
                        }
                    }
                }
                None
            },
        )
    }

    fn source_file_for_path(&self, path: &Path) -> Option<(String, SourceFile)> {
        let direct_uri = path_to_uri(path);
        if let Some((_, res)) = self.docs.get(&direct_uri) {
            return Some((direct_uri, res.sources.get(res.file).clone()));
        }
        let canon = path.canonicalize().ok();
        if let Some(ref c) = canon {
            let canon_uri = path_to_uri(c);
            if let Some((_, res)) = self.docs.get(&canon_uri) {
                return Some((canon_uri, res.sources.get(res.file).clone()));
            }
            for (doc_uri, (_, res)) in &self.docs {
                if let Some(doc_path) = uri_to_path(doc_uri) {
                    if doc_path.canonicalize().ok().as_ref() == Some(c) {
                        return Some((doc_uri.clone(), res.sources.get(res.file).clone()));
                    }
                }
            }
        }
        let target_path = canon.as_deref().unwrap_or(path);
        let text = std::fs::read_to_string(target_path).ok()?;
        let target_uri = path_to_uri(target_path);
        let file = SourceFile::new(FileId(0), target_uri.clone(), text);
        Some((target_uri, file))
    }

    fn refresh_open_dependents(&mut self, changed_uri: &str) -> Vec<Value> {
        let changed_path = uri_to_path(changed_uri);
        let changed_canon = changed_path
            .as_ref()
            .and_then(|p| p.canonicalize().ok())
            .or_else(|| changed_path.clone());
        let stem = changed_path
            .as_ref()
            .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()));
        let parent_name = changed_path.as_ref().and_then(|p| {
            p.parent()
                .and_then(|d| d.file_name())
                .map(|s| s.to_string_lossy().into_owned())
        });

        let to_refresh: Vec<(String, String, bool)> = self
            .docs
            .iter()
            .filter(|(u, _)| u.as_str() != changed_uri)
            .filter_map(|(u, (text, res))| {
                let dep_via_graph = changed_canon.as_ref().is_some_and(|cc| {
                    res.package_files
                        .iter()
                        .any(|pf| pf.canonicalize().unwrap_or_else(|_| pf.clone()) == *cc)
                });
                let dep_via_text = text.contains("use ")
                    && (stem.as_deref().is_some_and(|s| text.contains(s))
                        || parent_name.as_deref().is_some_and(|d| text.contains(d)));
                if dep_via_graph || dep_via_text {
                    Some((u.clone(), text.clone(), self.open_uris.contains(u)))
                } else {
                    None
                }
            })
            .collect();

        let mut notifications = Vec::new();
        for (u, t, is_open) in to_refresh {
            let notif = self.update_doc(u, t);
            if is_open {
                notifications.push(notif);
            }
        }
        notifications
    }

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
                        let res = self.check_doc(&uri, &text);
                        self.docs.insert(uri, (text, res));
                    }
                }
            }
        }
    }

    pub fn update_doc(&mut self, uri: String, text: String) -> Value {
        let res = self.check_doc(&uri, &text);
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

        // 1. User-defined & package-defined symbols (variables, params, functions, methods, structs, enums, variants, fields, modules, units)
        if let Some(sym_id) = res.checked.symbol_at(off) {
            let sym = res.checked.symbol(sym_id);
            let hover_span = if sym.origin.is_none()
                && !sym.def_span.is_empty()
                && sym.def_span.start <= off
                && off <= sym.def_span.end
            {
                sym.def_span
            } else {
                res.checked
                    .references_of(sym_id)
                    .into_iter()
                    .filter(|s| s.start <= off && off <= s.end)
                    .min_by_key(|s| s.len())
                    .unwrap_or(sym.def_span)
            };
            let value = if sym.kind == SymbolKind::Module {
                format_builtin_hover(&format!("mod:{}", sym.name), &res.checked)
            } else {
                let sig = format_symbol_hover(&res.checked, sym);
                match &sym.doc {
                    Some(doc) if !doc.is_empty() => format!("```sciscript\n{sig}\n```\n\n{doc}"),
                    _ => format!("```sciscript\n{sig}\n```"),
                }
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
            let md = format_builtin_hover(bname, &res.checked);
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
                    "value": format_builtin_hover(h, &res.checked)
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
            if let Some(origin) = &sym.origin {
                let Some(file_path) = &origin.file_path else {
                    return Value::Null;
                };
                let Some((target_uri, target_file)) = self.source_file_for_path(file_path) else {
                    return Value::Null;
                };
                let range = if !origin.def_span.is_empty() {
                    span_to_lsp_range(&target_file, origin.def_span)
                } else {
                    json!({
                        "start": { "line": 0, "character": 0 },
                        "end": { "line": 0, "character": 0 }
                    })
                };
                return json!({
                    "uri": target_uri,
                    "range": range
                });
            }
            if !sym.def_span.is_empty() {
                let file = res.sources.get(res.file);
                return json!({
                    "uri": uri,
                    "range": span_to_lsp_range(file, sym.def_span)
                });
            }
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

        let is_local_only = matches!(sym.kind, SymbolKind::Variable | SymbolKind::Parameter);
        let target_key = if is_local_only {
            None
        } else {
            canonical_symbol_key(uri, sym)
        };

        let mut locs = Vec::new();
        let mut seen: BTreeSet<(String, u32, u32)> = BTreeSet::new();

        if let Some(ref key) = target_key {
            let mut found_decl = false;
            for (doc_uri, (_, doc_res)) in &self.docs {
                let doc_file = doc_res.sources.get(doc_res.file);
                let doc_canon = canonical_uri(doc_uri);
                for dsym in &doc_res.checked.symbols {
                    if canonical_symbol_key(doc_uri, dsym).as_ref() != Some(key) {
                        continue;
                    }
                    if include_decl && dsym.origin.is_none() && !dsym.def_span.is_empty() {
                        found_decl = true;
                        if seen.insert((doc_canon.clone(), dsym.def_span.start, dsym.def_span.end))
                        {
                            locs.push(json!({
                                "uri": doc_uri,
                                "range": span_to_lsp_range(doc_file, dsym.def_span)
                            }));
                        }
                    }
                    for r in doc_res.checked.references_of(dsym.id) {
                        if !r.is_empty() && seen.insert((doc_canon.clone(), r.start, r.end)) {
                            locs.push(json!({
                                "uri": doc_uri,
                                "range": span_to_lsp_range(doc_file, r)
                            }));
                        }
                    }
                }
            }
            // If the defining file isn't open/indexed in `self.docs` yet, still include its declaration!
            if include_decl && !found_decl && key.def_span.0 < key.def_span.1 {
                if let Some(origin) = &sym.origin {
                    if let Some(file_path) = &origin.file_path {
                        if let Some((target_uri, target_file)) = self.source_file_for_path(file_path)
                        {
                            let target_canon = canonical_uri(&target_uri);
                            if seen.insert((
                                target_canon,
                                origin.def_span.start,
                                origin.def_span.end,
                            )) {
                                locs.push(json!({
                                    "uri": target_uri,
                                    "range": span_to_lsp_range(&target_file, origin.def_span)
                                }));
                            }
                        }
                    }
                }
            }
        } else {
            let mut spans: BTreeSet<(u32, u32)> = BTreeSet::new();
            if include_decl && sym.origin.is_none() && !sym.def_span.is_empty() {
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
        if sym.kind == SymbolKind::Module {
            return Value::Null;
        }
        if sym
            .origin
            .as_ref()
            .is_some_and(|o| o.file_path.is_none())
        {
            return Value::Null;
        }
        let file = res.sources.get(res.file);
        let target_span = if sym.origin.is_none()
            && !sym.def_span.is_empty()
            && sym.def_span.start <= off
            && off <= sym.def_span.end
        {
            sym.def_span
        } else {
            res.checked
                .references_of(sym_id)
                .into_iter()
                .filter(|s| s.start <= off && off <= s.end)
                .min_by_key(|s| s.len())
                .unwrap_or(Span::DUMMY)
        };
        if target_span.is_empty() || file.slice(target_span) != sym.name {
            return Value::Null;
        }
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
        if sym.kind == SymbolKind::Module {
            return Err("renaming modules is not supported".into());
        }
        if sym
            .origin
            .as_ref()
            .is_some_and(|o| o.file_path.is_none())
        {
            return Err("cannot rename standard-library symbol".into());
        }
        let cursor_span = if sym.origin.is_none()
            && !sym.def_span.is_empty()
            && sym.def_span.start <= off
            && off <= sym.def_span.end
        {
            sym.def_span
        } else {
            res.checked
                .references_of(sym_id)
                .into_iter()
                .filter(|s| s.start <= off && off <= s.end)
                .min_by_key(|s| s.len())
                .unwrap_or(Span::DUMMY)
        };
        if cursor_span.is_empty() || file.slice(cursor_span) != sym.name {
            return Err("cannot rename `Self` or an aliased reference directly".into());
        }

        let is_local_only = matches!(sym.kind, SymbolKind::Variable | SymbolKind::Parameter);
        let target_key = if is_local_only {
            None
        } else {
            canonical_symbol_key(uri, sym)
        };

        let mut per_uri_edits: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        let mut seen: BTreeSet<(String, u32, u32)> = BTreeSet::new();

        if let Some(ref key) = target_key {
            let mut found_decl = false;
            for (doc_uri, (_, doc_res)) in &self.docs {
                let doc_file = doc_res.sources.get(doc_res.file);
                let doc_canon = canonical_uri(doc_uri);
                for dsym in &doc_res.checked.symbols {
                    if canonical_symbol_key(doc_uri, dsym).as_ref() != Some(key) {
                        continue;
                    }
                    if dsym.origin.is_none()
                        && !dsym.def_span.is_empty()
                        && doc_file.slice(dsym.def_span) == sym.name
                    {
                        found_decl = true;
                        if seen.insert((doc_canon.clone(), dsym.def_span.start, dsym.def_span.end))
                        {
                            per_uri_edits
                                .entry(doc_uri.clone())
                                .or_default()
                                .push(json!({
                                    "range": span_to_lsp_range(doc_file, dsym.def_span),
                                    "newText": new_name
                                }));
                        }
                    }
                    for r in doc_res.checked.references_of(dsym.id) {
                        if !r.is_empty()
                            && doc_file.slice(r) == sym.name
                            && seen.insert((doc_canon.clone(), r.start, r.end))
                        {
                            per_uri_edits
                                .entry(doc_uri.clone())
                                .or_default()
                                .push(json!({
                                    "range": span_to_lsp_range(doc_file, r),
                                    "newText": new_name
                                }));
                        }
                    }
                }
            }
            if !found_decl && key.def_span.0 < key.def_span.1 {
                if let Some(origin) = &sym.origin {
                    if let Some(file_path) = &origin.file_path {
                        if let Some((target_uri, target_file)) = self.source_file_for_path(file_path)
                        {
                            let target_canon = canonical_uri(&target_uri);
                            if target_file.slice(origin.def_span) == sym.name
                                && seen.insert((
                                    target_canon,
                                    origin.def_span.start,
                                    origin.def_span.end,
                                ))
                            {
                                per_uri_edits.entry(target_uri).or_default().push(json!({
                                    "range": span_to_lsp_range(&target_file, origin.def_span),
                                    "newText": new_name
                                }));
                            }
                        }
                    }
                }
            }
        } else {
            let mut spans: BTreeSet<(u32, u32)> = BTreeSet::new();
            if sym.origin.is_none()
                && !sym.def_span.is_empty()
                && file.slice(sym.def_span) == sym.name
            {
                spans.insert((sym.def_span.start, sym.def_span.end));
            }
            for r in res.checked.references_of(sym_id) {
                if !r.is_empty() && file.slice(r) == sym.name {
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
            if !edits.is_empty() {
                per_uri_edits.insert(uri.to_string(), edits);
            }
        }

        let mut changes = serde_json::Map::new();
        for (edit_uri, edits) in per_uri_edits {
            changes.insert(edit_uri, json!(edits));
        }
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

        let arg_tail = &prefix[paren_idx + 1..];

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
            let active = resolve_active_param(arg_tail, active_param, &params_str);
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
                "activeParameter": active
            });
        }

        // Builtin & package module signatures (queried dynamically from CheckedProgram + core intrinsics)
        if let Some(sig) = sciscript_ty::builtins::resolve_callable_sig(callee, &res.checked) {
            let active = resolve_active_param(arg_tail, active_param, &sig.params);
            let params_json: Vec<Value> = sig.params.iter().map(|p| json!({ "label": p })).collect();
            return json!({
                "signatures": [{
                    "label": sig.label,
                    "documentation": { "kind": "markdown", "value": sig.doc },
                    "parameters": params_json
                }],
                "activeSignature": 0,
                "activeParameter": active
            });
        }

        // Method / static method / enum variant constructor signature help via receiver type resolution
        if let Some(dot_idx) = before.rfind('.') {
            let method_name = &before[dot_idx + 1..];
            if !method_name.is_empty()
                && method_name.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                let recv_prefix = before[..dot_idx].trim_end();
                let enclosing_fn = enclosing_function_at(res, off);
                if let Some(recv_ty) =
                    resolve_receiver_type(res, enclosing_fn.as_deref(), off, recv_prefix)
                {
                    if let Some(sig) = sciscript_ty::builtins::resolve_method_sig(
                        &recv_ty,
                        method_name,
                        &res.checked,
                    ) {
                        let active = resolve_active_param(arg_tail, active_param, &sig.params);
                        let params_json: Vec<Value> =
                            sig.params.iter().map(|p| json!({ "label": p })).collect();
                        return json!({
                            "signatures": [{
                                "label": sig.label,
                                "documentation": { "kind": "markdown", "value": sig.doc },
                                "parameters": params_json
                            }],
                            "activeSignature": 0,
                            "activeParameter": active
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
                    if sym.origin.is_none() && !sym.full_span.is_empty() {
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
            }

            // E0204: `float` where `int` is expected -> Quick Fix: cast to `int`
            if d.code == Some("E0204") && d.message.contains("expected `int`, found `float`") {
                let snippet = file.slice(lbl.span);
                actions.push(json!({
                    "title": format!("Cast `{snippet}` to `int`"),
                    "kind": "quickfix",
                    "edit": {
                        "changes": {
                            uri: [{
                                "range": span_to_lsp_range(file, lbl.span),
                                "newText": format!("({snippet}) as int")
                            }]
                        }
                    }
                }));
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

        let mut by_span: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        if sym.origin.is_none() && !sym.def_span.is_empty() {
            by_span.insert((sym.def_span.start, sym.def_span.end), 3); // Write (definition)
        }
        for r in &res.checked.refs {
            if r.symbol == sym_id && !r.span.is_empty() {
                let kind = if r.is_write { 3 } else { 2 };
                by_span
                    .entry((r.span.start, r.span.end))
                    .and_modify(|k| {
                        if kind == 3 {
                            *k = 3;
                        }
                    })
                    .or_insert(kind);
            }
        }
        let highlights: Vec<Value> = by_span
            .into_iter()
            .map(|((s, e), kind)| {
                json!({
                    "range": span_to_lsp_range(file, Span::new(res.file, s, e)),
                    "kind": kind
                })
            })
            .collect();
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
            if sym.origin.is_some() || sym.kind != SymbolKind::Function || sym.def_span.is_empty() {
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
                SymbolKind::Function | SymbolKind::Method => 0,
                SymbolKind::Struct => 1,
                SymbolKind::Enum => 2,
                SymbolKind::Parameter => 3,
                SymbolKind::Variable => 4,
                SymbolKind::Field => 5,
                SymbolKind::TypeAlias | SymbolKind::Module => 6,
                SymbolKind::Unit => 7,
                SymbolKind::Const | SymbolKind::EnumVariant => 8,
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
            if sym.origin.is_none() {
                push_span(sym.def_span, sym.kind, true, sym.mutable);
            }
        }
        for r in &res.checked.refs {
            let sym = res.checked.symbol(r.symbol);
            push_span(r.span, sym.kind, false, sym.mutable || r.is_write);
        }

        // Sort by (line, start_col, length) and filter out overlapping tokens
        raw.sort_by_key(|&(l, c, len, _, _)| (l, c, len));
        let mut non_overlapping: Vec<(usize, usize, usize, u32, u32)> = Vec::with_capacity(raw.len());
        let mut last_line = usize::MAX;
        let mut last_end = 0usize;
        for tok in raw {
            if tok.0 == last_line && tok.1 < last_end {
                continue;
            }
            last_line = tok.0;
            last_end = tok.1 + tok.2;
            non_overlapping.push(tok);
        }

        // LSP delta encoding
        let mut data: Vec<u32> = Vec::with_capacity(non_overlapping.len() * 5);
        let (mut prev_line, mut prev_col) = (0usize, 0usize);
        for (line, col, len, ty, mods) in non_overlapping {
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

    fn call_hierarchy_item_for_symbol(&self, doc_uri: &str, doc_file: &SourceFile, sym: &SymbolDef) -> Option<Value> {
        if let Some(origin) = &sym.origin {
            let file_path = origin.file_path.as_ref()?;
            let (target_uri, target_file) = self.source_file_for_path(file_path)?;
            if let Some((_, target_res)) = self.docs.get(&target_uri) {
                if let Some(target_sym) = target_res.checked.symbols.iter().find(|s| {
                    s.origin.is_none()
                        && s.kind == sym.kind
                        && s.def_span.start == origin.def_span.start
                        && s.def_span.end == origin.def_span.end
                }) {
                    return Some(make_call_hierarchy_item(
                        &target_uri,
                        target_res.sources.get(target_res.file),
                        target_sym,
                    ));
                }
            }
            if !origin.def_span.is_empty() {
                let kind = if sym.kind == SymbolKind::Method { 6 } else { 12 };
                return Some(json!({
                    "name": sym.name,
                    "kind": kind,
                    "detail": sym.ty.to_string(),
                    "uri": target_uri,
                    "range": span_to_lsp_range(&target_file, origin.def_span),
                    "selectionRange": span_to_lsp_range(&target_file, origin.def_span),
                    "data": { "symbolId": sym.id.0 }
                }));
            }
            return None;
        }
        if sym.def_span.is_empty() {
            return None;
        }
        Some(make_call_hierarchy_item(doc_uri, doc_file, sym))
    }

    pub fn prepare_call_hierarchy(&self, uri: &str, line_0: usize, col_0: usize) -> Value {
        let Some((src, res)) = self.docs.get(uri) else {
            return Value::Null;
        };
        let off = lsp_pos_to_offset(src, line_0, col_0);
        let Some(sym_id) = res.checked.symbol_at(off) else {
            return Value::Null;
        };
        let sym = res.checked.symbol(sym_id);
        if !matches!(sym.kind, SymbolKind::Function | SymbolKind::Method) {
            return Value::Null;
        }
        let file = res.sources.get(res.file);
        match self.call_hierarchy_item_for_symbol(uri, file, sym) {
            Some(item) => json!([item]),
            None => Value::Null,
        }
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
        let target_id = SymbolId(sym_idx as u32);
        let target_sym = res.checked.symbol(target_id);
        let target_key = canonical_symbol_key(uri, target_sym);

        let mut out = Vec::new();
        for (doc_uri, (_, doc_res)) in &self.docs {
            let doc_file = doc_res.sources.get(doc_res.file);
            let mut by_caller: IndexMap<SymbolId, Vec<Span>> = IndexMap::new();
            for edge in &doc_res.checked.calls {
                let matches = if doc_uri == uri && edge.callee == target_id {
                    true
                } else if let Some(ref tk) = target_key {
                    let callee_sym = doc_res.checked.symbol(edge.callee);
                    canonical_symbol_key(doc_uri, callee_sym).as_ref() == Some(tk)
                } else {
                    false
                };
                if matches {
                    by_caller
                        .entry(edge.caller)
                        .or_default()
                        .push(edge.call_span);
                }
            }
            for (caller_id, spans) in by_caller {
                let caller = doc_res.checked.symbol(caller_id);
                let ranges: Vec<Value> = spans
                    .into_iter()
                    .map(|s| span_to_lsp_range(doc_file, s))
                    .collect();
                out.push(json!({
                    "from": make_call_hierarchy_item(doc_uri, doc_file, caller),
                    "fromRanges": ranges
                }));
            }
        }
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
            .filter_map(|(callee_id, spans)| {
                let callee = res.checked.symbol(callee_id);
                let to_item = self.call_hierarchy_item_for_symbol(uri, file, callee)?;
                let ranges: Vec<Value> = spans
                    .into_iter()
                    .map(|s| span_to_lsp_range(file, s))
                    .collect();
                Some(json!({
                    "to": to_item,
                    "fromRanges": ranges
                }))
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
        let mut defined_containers: HashSet<&str> = HashSet::new();

        for sym in &res.checked.symbols {
            if sym.origin.is_some()
                || sym.container.is_some()
                || sym.name.is_empty()
                || sym.name == "<error>"
                || sym.def_span.is_empty()
            {
                continue;
            }
            let Some(lsp_kind) = top_symbol_kind(sym.kind) else {
                continue;
            };
            defined_containers.insert(sym.name.as_str());
            let children: Vec<Value> = res
                .checked
                .symbols
                .iter()
                .filter(|c| {
                    c.origin.is_none()
                        && c.container.as_deref() == Some(sym.name.as_str())
                        && !c.name.is_empty()
                        && c.name != "<error>"
                        && !c.def_span.is_empty()
                })
                .map(|c| {
                    let ckind = match c.kind {
                        SymbolKind::Field => 8,
                        SymbolKind::Method => 6,
                        SymbolKind::EnumVariant => 22,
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

        // Also surface local `impl` methods on types imported from other modules
        for sym in &res.checked.symbols {
            if sym.origin.is_some()
                || sym.kind != SymbolKind::Method
                || sym.name.is_empty()
                || sym.name == "<error>"
                || sym.def_span.is_empty()
            {
                continue;
            }
            if let Some(container) = &sym.container {
                if !defined_containers.contains(container.as_str()) {
                    let outer = sym.full_span.merge(sym.def_span);
                    top.push(json!({
                        "name": format!("{container}.{}", sym.name),
                        "detail": sym.ty.to_string(),
                        "kind": 6,
                        "range": span_to_lsp_range(file, outer),
                        "selectionRange": span_to_lsp_range(file, sym.def_span),
                        "children": [],
                    }));
                }
            }
        }
        json!(top)
    }

    pub fn workspace_symbols(&self, query: &str) -> Value {
        let q = query.to_lowercase();
        let mut results = Vec::new();
        for (uri, (_, res)) in &self.docs {
            let file = res.sources.get(res.file);
            for sym in &res.checked.symbols {
                if sym.origin.is_some() || sym.def_span.is_empty() {
                    continue;
                }
                let (lsp_kind, container_name) = if sym.kind == SymbolKind::Method {
                    (6u32, sym.container.as_deref())
                } else if sym.container.is_none() {
                    let Some(k) = top_symbol_kind(sym.kind) else {
                        continue;
                    };
                    (k, None)
                } else {
                    continue;
                };
                if !q.is_empty() && !sym.name.to_lowercase().contains(&q) {
                    continue;
                }
                let mut entry = json!({
                    "name": sym.name,
                    "kind": lsp_kind,
                    "location": {
                        "uri": uri,
                        "range": span_to_lsp_range(file, sym.def_span)
                    }
                });
                if let Some(cname) = container_name {
                    entry["containerName"] = json!(cname);
                }
                results.push(entry);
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

        // Do not emit code or import completions inside line/block comments
        if is_in_comment(prefix) {
            return json!([]);
        }

        // 0. Import statement completions (`use |`, `use std.|`, `use pkg.|`, `use pkg.{|`, ...)
        if let Some(import_items) = self.import_completions(uri, prefix, res) {
            return json!(import_items);
        }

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

        // 2. Member access after `<expr>.` (`fig.`, `plot.`, `sol.t.`, `sol.y[0].`, `ElementBehavior.`, `self.`, `use std.`)
        if let Some(dot_pos) = prefix.rfind('.') {
            let after_dot = &prefix[dot_pos + 1..];
            if after_dot.chars().all(|c| c.is_alphanumeric() || c == '_') {
                let before_dot = prefix[..dot_pos].trim_end();
                if let Some(ty) =
                    resolve_receiver_type(res, enclosing_fn.as_deref(), off, before_dot)
                {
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

        // 2b. Struct literal field completions inside `StructName { ... }`
        if let Some(struct_name) = enclosing_struct_literal(prefix, &res.checked) {
            if let Some(sinfo) = res.checked.structs.get(&struct_name) {
                let items: Vec<Value> = sinfo
                    .fields
                    .iter()
                    .map(|(fname, fty)| {
                        let mut item = json!({
                            "label": fname,
                            "detail": fty.to_string(),
                            "kind": 5
                        });
                        if let Some(&fsym) = sinfo.field_symbols.get(fname) {
                            if let Some(d) = &res.checked.symbol(fsym).doc {
                                item["documentation"] =
                                    json!({ "kind": "markdown", "value": d });
                            }
                        }
                        item
                    })
                    .collect();
                if !items.is_empty() {
                    return json!(items);
                }
            }
        }

        // 3. General in-scope symbols + imported symbols + canonical compiler builtins + stdlib modules & constants
        let mut items = Vec::new();
        let mut seen = BTreeSet::new();
        let referenced_syms: HashSet<SymbolId> =
            res.checked.refs.iter().map(|r| r.symbol).collect();
        for sym in &res.checked.symbols {
            if matches!(
                sym.kind,
                SymbolKind::Field
                    | SymbolKind::Method
                    | SymbolKind::EnumVariant
                    | SymbolKind::Module
            ) || sym.name.is_empty()
                || sym.name == "<error>"
            {
                continue;
            }
            let in_scope = if sym.origin.is_some() {
                sym.container.is_none() && referenced_syms.contains(&sym.id)
            } else {
                match &sym.container {
                    None => true,
                    Some(c) => {
                        enclosing_fn.as_deref() == Some(c.as_str())
                            && (sym.def_span.start as usize) <= off
                    }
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
        for (fname, f) in &res.checked.extern_fns {
            if seen.insert(fname.clone()) {
                let mut item = json!({
                    "label": fname,
                    "detail": f.format_signature(fname),
                    "kind": 3
                });
                if let Some(d) = &f.doc {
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
        for m in sciscript_ty::builtins::all_modules(&res.checked) {
            if seen.insert(m.name.clone()) {
                items.push(member_to_completion(&m));
            }
        }
        json!(items)
    }

    // ---------- Import (`use`) Autocomplete ----------

    fn import_search_roots(&self, uri: &str) -> Vec<PathBuf> {
        let mut roots: Vec<PathBuf> = Vec::new();
        let mut seen: HashSet<PathBuf> = HashSet::new();
        let mut push_root = |p: PathBuf| {
            let key = p.canonicalize().unwrap_or_else(|_| p.clone());
            if seen.insert(key) {
                roots.push(p);
            }
        };
        if let Some(sf) = uri_to_path(uri) {
            if let Some(parent) = sf.parent() {
                if !parent.as_os_str().is_empty() {
                    push_root(parent.to_path_buf());
                }
            }
        }
        for r in &self.workspace_roots {
            push_root(r.clone());
        }
        roots
    }

    fn import_completions(&self, uri: &str, prefix: &str, res: &CheckResult) -> Option<Vec<Value>> {
        let use_body = extract_use_clause(prefix)?;

        // Closed brace list (`use foo.{A}`) -> nothing more to complete
        if use_body.contains('}') {
            return Some(Vec::new());
        }

        // Braced import list: `use a.b.{...` (single-line or multi-line)
        if let Some(brace_pos) = use_body.find('{') {
            let before_brace = use_body[..brace_pos].trim().trim_end_matches('.').trim();
            if before_brace.is_empty() {
                return Some(Vec::new());
            }
            let mod_segs: Vec<&str> = before_brace
                .split('.')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let inside = &use_body[brace_pos + 1..];
            let last_sep = inside.rfind([',', '\n']).map(|p| p + 1).unwrap_or(0);
            let cur_typing = inside[last_sep..].trim();
            if !cur_typing.chars().all(|c| c.is_alphanumeric() || c == '_') {
                return Some(Vec::new());
            }
            let already: HashSet<&str> = inside[..last_sep]
                .split([',', '\n'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();

            let mut items = Vec::new();
            let mut seen: BTreeSet<String> = BTreeSet::new();
            let exports = self.resolve_module_exports_for_import(uri, &mod_segs, res);
            if !exports.is_empty() && !already.contains("self") {
                seen.insert("self".to_string());
                items.push(json!({
                    "label": "self",
                    "detail": "Import module itself into scope",
                    "kind": 14
                }));
            }
            for item in exports {
                if let Some(lbl) = item["label"].as_str() {
                    if !already.contains(lbl) && seen.insert(lbl.to_string()) {
                        items.push(item);
                    }
                }
            }
            return Some(items);
        }

        // After `use foo as ...` -> user is naming an alias, do not suggest items
        if use_body.contains(" as ") || use_body.ends_with(" as") {
            return Some(Vec::new());
        }

        // Trailing whitespace after a module path (`use model `) -> suggest `as` keyword
        if use_body.chars().any(|c| c.is_whitespace()) {
            let trimmed = use_body.trim();
            if !trimmed.is_empty()
                && !trimmed.ends_with('.')
                && trimmed
                    .chars()
                    .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
            {
                return Some(vec![json!({
                    "label": "as",
                    "detail": "Alias the imported module or item",
                    "kind": 14
                })]);
            }
            return Some(Vec::new());
        }

        // Dotted import path: `use std.|`, `use packages.|`, `use model.|`, `use std.plot.|`
        if let Some(last_dot) = use_body.rfind('.') {
            let parent_part = &use_body[..last_dot];
            let typing = &use_body[last_dot + 1..];
            if !typing.chars().all(|c| c.is_alphanumeric() || c == '_') {
                return Some(Vec::new());
            }
            let parent_segs: Vec<&str> = parent_part
                .split('.')
                .filter(|s| !s.is_empty())
                .collect();
            if parent_segs.is_empty() {
                return Some(Vec::new());
            }
            if parent_segs == ["std"] {
                return Some(
                    sciscript_ty::builtins::module_members("std", &res.checked)
                        .iter()
                        .map(member_to_completion)
                        .collect(),
                );
            }
            if parent_segs.first() == Some(&"std") {
                if parent_segs.len() == 2 {
                    return Some(
                        sciscript_ty::builtins::module_members(parent_segs[1], &res.checked)
                            .iter()
                            .map(member_to_completion)
                            .collect(),
                    );
                }
                return Some(Vec::new());
            }

            let mut items = Vec::new();
            let mut seen = BTreeSet::new();
            // 1. Exported items if `parent_segs` resolves to a `.sci` package
            for item in self.resolve_module_exports_for_import(uri, &parent_segs, res) {
                if let Some(lbl) = item["label"].as_str() {
                    if seen.insert(lbl.to_string()) {
                        items.push(item);
                    }
                }
            }
            // 2. Child `.sci` modules / subdirectories inside `<root>/<parent_segs>/`
            for item in self.discover_child_modules_for_import(uri, &parent_segs) {
                if let Some(lbl) = item["label"].as_str() {
                    if seen.insert(lbl.to_string()) {
                        items.push(item);
                    }
                }
            }
            return Some(items);
        }

        // Top-level after `use ` (`use |` or `use pa|`)
        if !use_body.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return Some(Vec::new());
        }
        let mut items = Vec::new();
        let mut seen = BTreeSet::new();
        seen.insert("std".to_string());
        items.push(json!({
            "label": "std",
            "detail": "SciScript standard library",
            "documentation": {
                "kind": "markdown",
                "value": "Built-in standard library (`std.ode`, `std.plot`, `std.linalg`, `std.signal`, `std.stats`, `std.rng`, `std.consts`, `std.ad`, `std.parallel`)."
            },
            "kind": 9
        }));
        for item in self.discover_child_modules_for_import(uri, &[]) {
            if let Some(lbl) = item["label"].as_str() {
                if seen.insert(lbl.to_string()) {
                    items.push(item);
                }
            }
        }
        Some(items)
    }

    fn discover_child_modules_for_import(&self, uri: &str, parent_segs: &[&str]) -> Vec<Value> {
        if !parent_segs.iter().all(|s| is_safe_import_seg(s)) {
            return Vec::new();
        }
        let current_canon = uri_to_path(uri).map(|p| p.canonicalize().unwrap_or(p));
        let roots = self.import_search_roots(uri);
        let mut found: BTreeMap<String, Value> = BTreeMap::new();

        let prefix_label = if parent_segs.is_empty() {
            String::new()
        } else {
            format!("{}.", parent_segs.join("."))
        };

        // 1. Filesystem scan of each search root
        for root in &roots {
            let mut dir = root.clone();
            for seg in parent_segs {
                dir.push(seg);
            }
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("sci") {
                    let p_canon = p.canonicalize().unwrap_or_else(|_| p.clone());
                    if current_canon.as_ref() == Some(&p_canon) {
                        continue;
                    }
                    let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    if stem == "mod" || !is_valid_ident(stem) {
                        continue;
                    }
                    found.entry(stem.to_string()).or_insert_with(|| {
                        let doc = read_module_header_doc(&p);
                        let mut item = json!({
                            "label": stem,
                            "detail": format!("module {prefix_label}{stem}"),
                            "kind": 9
                        });
                        if let Some(d) = doc {
                            item["documentation"] = json!({ "kind": "markdown", "value": d });
                        }
                        item
                    });
                } else if p.is_dir() {
                    let Some(dname) = p.file_name().and_then(|n| n.to_str()) else {
                        continue;
                    };
                    if dname.starts_with('.')
                        || matches!(dname, "target" | "node_modules" | "dist" | "__pycache__")
                        || !is_valid_ident(dname)
                    {
                        continue;
                    }
                    let named_pkg = p.join(format!("{dname}.sci"));
                    let mod_pkg = p.join("mod.sci");
                    let pkg_file = if named_pkg.is_file() {
                        Some(named_pkg)
                    } else if mod_pkg.is_file() {
                        Some(mod_pkg)
                    } else {
                        None
                    };
                    if pkg_file.is_none() && !dir_contains_sci(&p, 4) {
                        continue;
                    }
                    found.entry(dname.to_string()).or_insert_with(|| {
                        let detail = if pkg_file.is_some() {
                            format!("module {prefix_label}{dname}")
                        } else {
                            format!("directory {prefix_label}{dname}")
                        };
                        let mut item = json!({
                            "label": dname,
                            "detail": detail,
                            "kind": 9
                        });
                        if let Some(pf) = pkg_file {
                            if let Some(d) = read_module_header_doc(&pf) {
                                item["documentation"] = json!({ "kind": "markdown", "value": d });
                            }
                        }
                        item
                    });
                }
            }
        }

        // 2. In-memory open/virtual documents in `self.docs` under the same search roots
        for (doc_uri, (doc_text, _)) in &self.docs {
            if doc_uri == uri {
                continue;
            }
            let Some(doc_path) = uri_to_path(doc_uri) else {
                continue;
            };
            let doc_canon = doc_path.canonicalize().unwrap_or_else(|_| doc_path.clone());
            if current_canon.as_ref() == Some(&doc_canon) {
                continue;
            }
            for root in &roots {
                let mut base = root.clone();
                for seg in parent_segs {
                    base.push(seg);
                }
                let rel = doc_path.strip_prefix(&base).ok().or_else(|| {
                    let base_canon = base.canonicalize().ok()?;
                    doc_canon.strip_prefix(&base_canon).ok()
                });
                let Some(rel) = rel else {
                    continue;
                };
                let mut comps = rel.components();
                let Some(first) = comps.next() else {
                    continue;
                };
                let first_str = first.as_os_str().to_string_lossy();
                if comps.next().is_none() {
                    if let Some(stem) = first_str.strip_suffix(".sci") {
                        if stem != "mod" && is_valid_ident(stem) {
                            found.entry(stem.to_string()).or_insert_with(|| {
                                let mut item = json!({
                                    "label": stem,
                                    "detail": format!("module {prefix_label}{stem}"),
                                    "kind": 9
                                });
                                if let Some(d) = extract_header_doc(doc_text) {
                                    item["documentation"] =
                                        json!({ "kind": "markdown", "value": d });
                                }
                                item
                            });
                        }
                    }
                } else if is_valid_ident(&first_str) {
                    found.entry(first_str.to_string()).or_insert_with(|| {
                        json!({
                            "label": first_str.as_ref(),
                            "detail": format!("module {prefix_label}{first_str}"),
                            "kind": 9
                        })
                    });
                }
            }
        }

        found.into_values().collect()
    }

    fn resolve_module_exports_for_import(
        &self,
        uri: &str,
        segs: &[&str],
        res: &CheckResult,
    ) -> Vec<Value> {
        if segs.is_empty() {
            return Vec::new();
        }
        // 1. Standard library module (`std.<mod>`)
        if segs.len() == 2 && segs[0] == "std" {
            return sciscript_ty::builtins::module_members(segs[1], &res.checked)
                .iter()
                .map(member_to_completion)
                .collect();
        }

        // 2. Already loaded in `res.checked.modules`
        if let Some(m) = res.checked.modules.values().find(|m| {
            m.path.len() == segs.len() && m.path.iter().zip(segs).all(|(a, b)| a == b)
        }) {
            return sciscript_ty::builtins::module_members(&m.name, &res.checked)
                .iter()
                .map(member_to_completion)
                .collect();
        }
        if segs.len() == 1 {
            if let Some(m) = res.checked.modules.values().find(|m| {
                m.name == segs[0] && m.path.first().map(String::as_str) != Some("std")
            }) {
                return sciscript_ty::builtins::module_members(&m.name, &res.checked)
                    .iter()
                    .map(member_to_completion)
                    .collect();
            }
        }

        // 3. Locate package `.sci` file directly from in-memory `self.docs` or disk
        if let Some((pkg_path, src)) = self.find_import_package_source(uri, segs) {
            let mod_name = segs.last().copied().unwrap_or("");
            // If we already have a checked doc for this package, we still use AST extraction
            // because it cleanly filters `item.is_pub` items even when the package is edited live!
            let _ = pkg_path;
            return extract_exports_from_source(mod_name, &src);
        }

        Vec::new()
    }

    fn find_import_package_source(&self, uri: &str, segs: &[&str]) -> Option<(PathBuf, String)> {
        if segs.is_empty() || !segs.iter().all(|s| is_safe_import_seg(s)) {
            return None;
        }
        let last = segs.last().copied()?;
        let roots = self.import_search_roots(uri);

        let read_candidate = |p: &Path| -> Option<String> {
            let direct_uri = path_to_uri(p);
            if let Some((buf, _)) = self.docs.get(&direct_uri) {
                return Some(buf.clone());
            }
            if let Ok(canon) = p.canonicalize() {
                let canon_uri = path_to_uri(&canon);
                if let Some((buf, _)) = self.docs.get(&canon_uri) {
                    return Some(buf.clone());
                }
                for (doc_uri, (buf, _)) in &self.docs {
                    if let Some(doc_path) = uri_to_path(doc_uri) {
                        if doc_path.canonicalize().ok().as_ref() == Some(&canon) {
                            return Some(buf.clone());
                        }
                    }
                }
            }
            std::fs::read_to_string(p).ok()
        };

        for root in &roots {
            let mut rel = PathBuf::new();
            for s in segs {
                rel.push(s);
            }
            let candidates = [
                root.join(&rel).with_extension("sci"),
                root.join(&rel).join(format!("{last}.sci")),
                root.join(&rel).join("mod.sci"),
            ];
            for cand in candidates {
                if let Some(src) = read_candidate(&cand) {
                    return Some((cand, src));
                }
            }
        }
        None
    }
}

// ---------- Helpers ----------

fn is_safe_import_seg(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && !seg.contains('/')
        && !seg.contains('\\')
}

fn dir_contains_sci(dir: &Path, depth: usize) -> bool {
    if depth == 0 {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("sci") {
            return true;
        }
        if p.is_dir() {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !name.starts_with('.')
                && !matches!(name, "target" | "node_modules" | "dist" | "__pycache__")
                && dir_contains_sci(&p, depth - 1)
            {
                return true;
            }
        }
    }
    false
}

fn extract_header_doc(src: &str) -> Option<String> {
    let doc = src
        .lines()
        .take_while(|l| {
            let t = l.trim();
            t.starts_with("//") && !t.starts_with("///")
        })
        .map(|l| l.trim().trim_start_matches("//").trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if doc.is_empty() {
        None
    } else {
        Some(doc)
    }
}

fn read_module_header_doc(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    extract_header_doc(&text)
}

fn extract_exports_from_source(mod_name: &str, src: &str) -> Vec<Value> {
    let (prog, _) = sciscript_parser::parse(FileId(0), src);
    let mut items = Vec::new();
    let mut seen = BTreeSet::new();
    for item in &prog.items {
        if !item.is_pub {
            continue;
        }
        let entry: Option<(String, String, u32)> = match &item.kind {
            ItemKind::Struct(s) => Some((s.name.clone(), format!("struct {mod_name}.{}", s.name), 22)),
            ItemKind::Enum(e) => Some((e.name.clone(), format!("enum {mod_name}.{}", e.name), 13)),
            ItemKind::ExternType(et) => Some((
                et.name.clone(),
                format!("extern type {mod_name}.{}", et.name),
                22,
            )),
            ItemKind::TypeAlias(a) => {
                Some((a.name.clone(), format!("type {mod_name}.{}", a.name), 22))
            }
            ItemKind::Fn(f) if !item.attrs.iter().any(|a| a.name == "test") => {
                let params: Vec<&str> = f.params.iter().map(|p| p.name.as_str()).collect();
                Some((
                    f.name.clone(),
                    format!("fn {mod_name}.{}({})", f.name, params.join(", ")),
                    3,
                ))
            }
            ItemKind::ExternFn(ef) => {
                let params: Vec<&str> = ef.params.iter().map(|p| p.name.as_str()).collect();
                Some((
                    ef.name.clone(),
                    format!("fn {mod_name}.{}({})", ef.name, params.join(", ")),
                    3,
                ))
            }
            ItemKind::Const(c) => Some((c.name.clone(), format!("const {mod_name}.{}", c.name), 21)),
            _ => None,
        };
        if let Some((name, detail, kind)) = entry {
            if !name.is_empty() && name != "<error>" && seen.insert(name.clone()) {
                let mut obj = json!({
                    "label": name,
                    "detail": detail,
                    "kind": kind
                });
                if let Some(doc) = &item.doc {
                    obj["documentation"] = json!({ "kind": "markdown", "value": doc });
                }
                items.push(obj);
            }
        }
    }
    items
}

fn is_in_comment(prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    let mut i = 0;
    let mut in_str: Option<u8> = None;
    let mut comment_depth = 0usize;
    let mut in_line_comment = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }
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
            in_line_comment = true;
            i += 2;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            comment_depth = 1;
            i += 2;
            continue;
        }
        i += 1;
    }
    comment_depth > 0 || in_line_comment
}

fn is_in_comment_or_string(prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    let mut i = 0;
    let mut in_str: Option<u8> = None;
    let mut comment_depth = 0usize;
    let mut in_line_comment = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }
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
            in_line_comment = true;
            i += 2;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            comment_depth = 1;
            i += 2;
            continue;
        }
        i += 1;
    }
    in_str.is_some() || comment_depth > 0 || in_line_comment
}

fn extract_use_clause(prefix: &str) -> Option<&str> {
    if is_in_comment_or_string(prefix) {
        return None;
    }
    // 1. Single-line `use ...`
    let line_start = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let cur_line = &prefix[line_start..];
    let trimmed = cur_line.trim_start();
    if let Some(rest) = trimmed.strip_prefix("use") {
        if rest.starts_with([' ', '\t']) {
            return Some(rest.trim_start_matches([' ', '\t']));
        }
    }
    // 2. Multi-line braced `use a.b.{\n ...`
    let last_open = prefix.rfind('{')?;
    if prefix[last_open..].contains('}') {
        return None;
    }
    let open_line_start = prefix[..last_open].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let open_slice = prefix[open_line_start..].trim_start();
    if let Some(rest) = open_slice.strip_prefix("use") {
        if rest.starts_with([' ', '\t']) {
            return Some(rest.trim_start_matches([' ', '\t']));
        }
    }
    None
}

fn canonical_symbol_key(doc_uri: &str, sym: &SymbolDef) -> Option<CanonicalSymbolKey> {
    if let Some(origin) = &sym.origin {
        let path = origin.file_path.as_ref()?;
        Some(CanonicalSymbolKey {
            def_uri: canonical_path_uri(path),
            def_span: (origin.def_span.start, origin.def_span.end),
            kind: sym.kind,
        })
    } else if !sym.def_span.is_empty() {
        Some(CanonicalSymbolKey {
            def_uri: canonical_uri(doc_uri),
            def_span: (sym.def_span.start, sym.def_span.end),
            kind: sym.kind,
        })
    } else {
        None
    }
}

fn canonical_uri(uri: &str) -> String {
    if let Some(path) = uri_to_path(uri) {
        canonical_path_uri(&path)
    } else {
        uri.to_string()
    }
}

fn canonical_path_uri(path: &Path) -> String {
    path_to_uri(&path.canonicalize().unwrap_or_else(|_| path.to_path_buf()))
}

fn resolve_active_param(arg_tail: &str, comma_idx: usize, params: &[String]) -> usize {
    if params.is_empty() {
        return 0;
    }
    // Extract the current argument segment after the last top-level comma in `arg_tail`.
    let bytes = arg_tail.as_bytes();
    let mut depth = 0usize;
    let mut in_str: Option<u8> = None;
    let mut last_comma = None;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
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
        match b {
            b'"' | b'\'' => in_str = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => last_comma = Some(i),
            _ => {}
        }
        i += 1;
    }
    let cur_seg = match last_comma {
        Some(idx) => arg_tail[idx + 1..].trim_start(),
        None => arg_tail.trim_start(),
    };
    if let Some((label_part, _)) = cur_seg.split_once(':') {
        let name = label_part.trim();
        if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            if let Some(pos) = params.iter().position(|p| {
                let p_clean = p.trim_start_matches("mut ").trim();
                let pname = p_clean
                    .split([':', '?'])
                    .next()
                    .unwrap_or("")
                    .trim();
                pname == name
            }) {
                return pos;
            }
        }
    }
    comma_idx.min(params.len().saturating_sub(1))
}

fn enclosing_struct_literal(prefix: &str, checked: &sciscript_ty::CheckedProgram) -> Option<String> {
    // Scan prefix skipping strings and comments to find innermost unclosed `{`
    let bytes = prefix.as_bytes();
    let mut stack: Vec<(u8, usize)> = Vec::new();
    let mut in_str: Option<u8> = None;
    let mut comment_depth = 0usize;
    let mut i = 0;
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
            b'{' | b'(' | b'[' => stack.push((b, i)),
            b'}' | b')' | b']' => {
                let exp = match b {
                    b'}' => b'{',
                    b')' => b'(',
                    _ => b'[',
                };
                if stack.last().is_some_and(|&(d, _)| d == exp) {
                    stack.pop();
                }
            }
            _ => {}
        }
        i += 1;
    }
    let &(b'{', brace_pos) = stack.last()? else {
        return None;
    };
    // Ensure we are at field-name position (no unclosed `:` since last `,` or `\n` or `{`)
    let inside = &prefix[brace_pos + 1..];
    let last_sep = inside.rfind([',', '\n']).map(|p| p + 1).unwrap_or(0);
    let current_entry = inside[last_sep..].trim_start();
    if current_entry.contains(':') {
        return None;
    }
    let before = prefix[..brace_pos].trim_end();
    let ident_start = before
        .char_indices()
        .rev()
        .find(|&(_, c)| !(c.is_alphanumeric() || c == '_'))
        .map(|(p, c)| p + c.len_utf8())
        .unwrap_or(0);
    let cand = &before[ident_start..];
    if cand.is_empty() || !checked.structs.contains_key(cand) {
        return None;
    }
    // Reject `struct Foo {` or `impl Foo {` declarations
    let before_cand = before[..ident_start].trim_end();
    if before_cand.ends_with("struct")
        || before_cand.ends_with("impl")
        || before_cand.ends_with("enum")
    {
        return None;
    }
    Some(cand.to_string())
}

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
    let kind = if sym.kind == SymbolKind::Method { 6 } else { 12 };
    let outer = sym.full_span.merge(sym.def_span);
    json!({
        "name": sym.name,
        "kind": kind,
        "detail": sym.ty.to_string(),
        "uri": uri,
        "range": span_to_lsp_range(file, outer),
        "selectionRange": span_to_lsp_range(file, sym.def_span),
        "data": { "symbolId": sym.id.0 }
    })
}

fn enclosing_function_at(res: &CheckResult, off: usize) -> Option<String> {
    let scope_key = |s: &SymbolDef| -> String {
        if s.kind == SymbolKind::Method {
            if let Some(c) = &s.container {
                return format!("{c}.{}", s.name);
            }
        }
        s.name.clone()
    };
    let is_callable = |s: &SymbolDef| -> bool {
        s.origin.is_none()
            && ((s.kind == SymbolKind::Function && s.container.is_none())
                || s.kind == SymbolKind::Method)
    };
    res.checked
        .symbols
        .iter()
        .filter(|s| {
            is_callable(s)
                && !s.full_span.is_empty()
                && (s.full_span.start as usize) <= off
                && off <= (s.full_span.end as usize)
        })
        .min_by_key(|s| s.full_span.len())
        .map(scope_key)
        .or_else(|| {
            res.checked
                .symbols
                .iter()
                .filter(|s| {
                    is_callable(s)
                        && !s.def_span.is_empty()
                        && (s.def_span.start as usize) <= off
                })
                .max_by_key(|s| s.def_span.start)
                .map(scope_key)
        })
}

fn resolve_receiver_type(
    res: &CheckResult,
    enclosing_fn: Option<&str>,
    off: usize,
    before_dot: &str,
) -> Option<Ty> {
    // 1. Exact typechecker-resolved expression directly preceding `.`
    //    Handles calls (`plot.figure().`), indexing (`sol.y[0].`), parenthesized exprs,
    //    and accurately reflects lexical block scoping & variable shadowing.
    if !before_dot.is_empty() {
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

    // 2. Identifier or dotted field chain (`fig`, `plot`, `sol.t`, `a.b`, `self`, `Model`, `ElementBehavior`)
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
    // Resolve in-scope user symbols first so locals always take precedence over module/type names
    let mut cur_ty = enclosing_fn
        .and_then(|fn_name| {
            res.checked
                .symbols
                .iter()
                .rev()
                .find(|s| {
                    s.origin.is_none()
                        && s.name == root_name
                        && s.container.as_deref() == Some(fn_name)
                        && (s.def_span.start as usize) <= off
                })
                .map(|s| s.ty.clone())
        })
        .or_else(|| {
            res.checked
                .symbols
                .iter()
                .find(|s| {
                    s.origin.is_none()
                        && s.name == root_name
                        && s.container.is_none()
                        && !matches!(s.kind, SymbolKind::Struct | SymbolKind::Enum)
                })
                .map(|s| s.ty.clone())
        });

    if cur_ty.is_none() {
        if root_name == "std"
            || sciscript_ty::builtins::is_known_module(root_name, &res.checked)
        {
            cur_ty = Some(Ty::Handle(format!("mod:{root_name}")));
        } else if res.checked.extern_types.contains_key(root_name)
            || res.checked.structs.contains_key(root_name)
            || res.checked.enums.contains_key(root_name)
        {
            cur_ty = Some(Ty::Handle(format!("type:{root_name}")));
        }
    }

    for &seg in &segments[1..] {
        cur_ty = match cur_ty {
            Some(Ty::Struct(sname)) => res
                .checked
                .structs
                .get(&sname)
                .and_then(|info| info.fields.get(seg).cloned()),
            Some(Ty::Handle(h)) if h.starts_with("mod:") => {
                let mname = h.strip_prefix("mod:").unwrap_or("");
                res.checked.resolve_module(mname).and_then(|m| {
                    if m.exported_types.iter().any(|t| t == seg) {
                        Some(Ty::Handle(format!("type:{seg}")))
                    } else {
                        m.consts.get(seg).map(|c| c.ty.clone())
                    }
                })
            }
            Some(Ty::Handle(h)) if !h.starts_with("type:") => res
                .checked
                .lookup_extern_field(&h, seg)
                .map(|f| f.ty.clone()),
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
        sciscript_ty::builtins::MemberKind::Type => 22,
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

fn format_builtin_hover(name: &str, checked: &sciscript_ty::CheckedProgram) -> String {
    sciscript_ty::builtins::format_hover(name, checked)
}

fn format_symbol_hover(checked: &sciscript_ty::CheckedProgram, sym: &SymbolDef) -> String {
    match sym.kind {
        SymbolKind::Function => {
            if let Some(origin) = &sym.origin {
                if let Some(m) = checked.modules.get(&origin.module) {
                    if let Some(c) = m.functions.get(&sym.name) {
                        return c.format_signature(&format!("{}.{}", m.name, sym.name));
                    }
                }
            }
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
            } else if let Some(ef) = checked.extern_fns.get(&sym.name) {
                ef.format_signature(&sym.name)
            } else {
                format!("fn {}: {}", sym.name, sym.ty)
            }
        }
        SymbolKind::Method => {
            if let Some(c) = &sym.container {
                if let Some(m) = checked.lookup_method(c, &sym.name) {
                    return m.format_signature(&format!("{c}.{}", sym.name));
                }
                format!("fn {c}.{}: {}", sym.name, sym.ty)
            } else {
                format!("fn {}: {}", sym.name, sym.ty)
            }
        }
        SymbolKind::Struct => {
            if checked.extern_types.contains_key(&sym.name) {
                format!("extern type {}", sym.name)
            } else {
                format!("struct {}", sym.name)
            }
        }
        SymbolKind::Enum => format!("enum {}", sym.name),
        SymbolKind::EnumVariant => {
            if let Some(ename) = &sym.container {
                if let Some(vinfo) = checked
                    .enums
                    .get(ename)
                    .and_then(|e| e.variants.get(&sym.name))
                {
                    if vinfo.fields.is_empty() {
                        return format!("{ename}.{}", sym.name);
                    }
                    let fs: Vec<String> = vinfo
                        .fields
                        .iter()
                        .map(|(fname, fty)| match fname {
                            Some(n) => format!("{n}: {fty}"),
                            None => fty.to_string(),
                        })
                        .collect();
                    return format!("{ename}.{}({})", sym.name, fs.join(", "));
                }
                format!("{ename}.{}", sym.name)
            } else {
                sym.name.clone()
            }
        }
        SymbolKind::Module => {
            if let Some(m) = checked.resolve_module(&sym.name) {
                format!("module {}", m.full_path())
            } else {
                format!("module {}", sym.name)
            }
        }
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
        SymbolKind::Const => {
            if let Some(origin) = &sym.origin {
                if let Some(m) = checked.modules.get(&origin.module) {
                    return format!("const {}.{}: {}", m.name, sym.name, sym.ty);
                }
            }
            format!("const {}: {}", sym.name, sym.ty)
        }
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

fn percent_decode_uri(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = |b: u8| -> Option<u8> {
                match b {
                    b'0'..=b'9' => Some(b - b'0'),
                    b'a'..=b'f' => Some(b - b'a' + 10),
                    b'A'..=b'F' => Some(b - b'A' + 10),
                    _ => None,
                }
            };
            if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.replace("%20", " "))
}

fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let stripped = uri
        .strip_prefix("file://localhost")
        .or_else(|| uri.strip_prefix("file://"))?;
    Some(PathBuf::from(percent_decode_uri(stripped)))
}

pub fn path_to_uri(path: &Path) -> String {
    let raw = path.display().to_string();
    let mut encoded = String::with_capacity(raw.len() + 8);
    for b in raw.bytes() {
        match b {
            b' ' => encoded.push_str("%20"),
            b'%' => encoded.push_str("%25"),
            b'#' => encoded.push_str("%23"),
            b'?' => encoded.push_str("%3F"),
            _ => encoded.push(b as char),
        }
    }
    format!("file://{encoded}")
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

pub fn read_rpc_message(reader: &mut impl BufRead) -> io::Result<Option<Value>> {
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
        if let Some((key, rest)) = trimmed.split_once(':') {
            if key.trim().eq_ignore_ascii_case("content-length") {
                content_len = rest.trim().parse().unwrap_or(0);
            }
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
