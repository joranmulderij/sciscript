// Zero-dependency full-featured VS Code Language Client & Runner for SciScript (`sciscript lsp`).
// Providers: Diagnostics, Hover, Signature Help, Code Actions/Quick Fixes, Document Highlight,
// CodeLens (▶ Run / ▶ Run Test), Semantic Tokens, Formatting, Folding Ranges, Call Hierarchy,
// Go-to-Definition, Find References, Scope-Aware Rename, Document & Workspace Symbols,
// Inlay Hints, Context-Aware Completions, and Run/Check/Test terminal commands.

const vscode = require("vscode");
const { spawn } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const SEMANTIC_TOKEN_TYPES = [
  "function",
  "struct",
  "enum",
  "parameter",
  "variable",
  "property",
  "type",
  "macro",
  "constant",
];
const SEMANTIC_TOKEN_MODIFIERS = ["declaration", "modification", "readonly"];
const SEMANTIC_LEGEND = new vscode.SemanticTokensLegend(
  SEMANTIC_TOKEN_TYPES,
  SEMANTIC_TOKEN_MODIFIERS
);

/** @type {SciScriptLspClient | null} */
let client = null;
/** @type {vscode.DiagnosticCollection} */
let diagnostics;
/** @type {vscode.OutputChannel} */
let output;

function resolveServerPath() {
  const cfg = vscode.workspace.getConfiguration("sciscript");
  let configured = (cfg.get("serverPath") || "").trim();
  const root =
    vscode.workspace.workspaceFolders && vscode.workspace.workspaceFolders[0]
      ? vscode.workspace.workspaceFolders[0].uri.fsPath
      : null;

  if (configured) {
    if (root) {
      configured = configured.replace(/\$\{workspaceFolder\}/g, root);
    }
    if (configured === "~") {
      configured = os.homedir();
    } else if (configured.startsWith("~/") || configured.startsWith("~\\")) {
      configured = path.join(os.homedir(), configured.slice(2));
    }
    if (root && !path.isAbsolute(configured) && (configured.includes("/") || configured.includes("\\"))) {
      configured = path.resolve(root, configured);
    }
    return configured;
  }

  const exeName = process.platform === "win32" ? "sciscript.exe" : "sciscript";
  const candidates = [];

  for (const folder of vscode.workspace.workspaceFolders || []) {
    const root = folder.uri.fsPath;
    candidates.push(path.join(root, "target", "release", exeName));
    candidates.push(path.join(root, "target", "debug", exeName));
  }
  candidates.push(path.join(os.homedir(), ".cargo", "bin", exeName));

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return exeName;
}

function toVscodeRange(r) {
  return new vscode.Range(
    new vscode.Position(r.start.line, r.start.character),
    new vscode.Position(r.end.line, r.end.character)
  );
}

function toVscodeWorkspaceEdit(editObj) {
  const wsEdit = new vscode.WorkspaceEdit();
  if (!editObj || !editObj.changes) return wsEdit;
  for (const [uriStr, edits] of Object.entries(editObj.changes)) {
    const uri = vscode.Uri.parse(uriStr);
    for (const ed of edits) {
      wsEdit.replace(uri, toVscodeRange(ed.range), ed.newText);
    }
  }
  return wsEdit;
}

function toVscodeSymbolKind(k) {
  switch (k) {
    case 6: return vscode.SymbolKind.Method;
    case 8: return vscode.SymbolKind.Field;
    case 10: return vscode.SymbolKind.Enum;
    case 12: return vscode.SymbolKind.Function;
    case 13: return vscode.SymbolKind.Variable;
    case 14: return vscode.SymbolKind.Constant;
    case 22: return vscode.SymbolKind.EnumMember;
    case 23: return vscode.SymbolKind.Struct;
    case 26: return vscode.SymbolKind.TypeParameter;
    default: return vscode.SymbolKind.Variable;
  }
}

function toVscodeCompletionKind(k) {
  switch (k) {
    case 2: return vscode.CompletionItemKind.Method;
    case 3: return vscode.CompletionItemKind.Function;
    case 5: return vscode.CompletionItemKind.Field;
    case 6: return vscode.CompletionItemKind.Variable;
    case 9: return vscode.CompletionItemKind.Module;
    case 11: return vscode.CompletionItemKind.Unit;
    case 13: return vscode.CompletionItemKind.Enum;
    case 14: return vscode.CompletionItemKind.Keyword;
    case 20: return vscode.CompletionItemKind.EnumMember;
    case 21: return vscode.CompletionItemKind.Constant;
    case 22: return vscode.CompletionItemKind.Struct;
    default: return vscode.CompletionItemKind.Text;
  }
}

function mapDocumentSymbol(s) {
  const ds = new vscode.DocumentSymbol(
    s.name,
    s.detail || "",
    toVscodeSymbolKind(s.kind),
    toVscodeRange(s.range),
    toVscodeRange(s.selectionRange)
  );
  if (Array.isArray(s.children)) {
    ds.children = s.children.map(mapDocumentSymbol);
  }
  return ds;
}

function toCallHierarchyItem(raw) {
  const item = new vscode.CallHierarchyItem(
    toVscodeSymbolKind(raw.kind),
    raw.name,
    raw.detail || "",
    vscode.Uri.parse(raw.uri),
    toVscodeRange(raw.range),
    toVscodeRange(raw.selectionRange)
  );
  item._lspData = raw;
  return item;
}

class SciScriptLspClient {
  constructor(binaryPath) {
    this.binaryPath = binaryPath;
    this.proc = null;
    this.nextId = 1;
    this.pending = new Map();
    this.buffer = Buffer.alloc(0);
    this.ready = false;
  }

  start() {
    output.appendLine(`[sciscript] Starting LSP: ${this.binaryPath} lsp`);
    this.proc = spawn(this.binaryPath, ["lsp"], { stdio: ["pipe", "pipe", "pipe"] });

    this.proc.on("error", (err) => {
      output.appendLine(`[sciscript] Failed to start LSP (${this.binaryPath}): ${err.message}`);
      vscode.window.showWarningMessage(
        `SciScript LSP failed to start ("${this.binaryPath}"). Set "sciscript.serverPath" or build with "cargo build -p sciscript-cli".`
      );
    });

    this.proc.stderr.on("data", (chunk) => {
      output.append(chunk.toString("utf8"));
    });

    this.proc.stdout.on("data", (chunk) => {
      this.onData(chunk);
    });

    this.proc.on("exit", (code) => {
      output.appendLine(`[sciscript] LSP exited with code ${code}`);
      this.ready = false;
      for (const [, { reject }] of this.pending) {
        reject(new Error("LSP exited"));
      }
      this.pending.clear();
    });

    const rootUri =
      vscode.workspace.workspaceFolders && vscode.workspace.workspaceFolders[0]
        ? vscode.workspace.workspaceFolders[0].uri.toString()
        : null;

    this.sendRequest("initialize", {
      processId: process.pid,
      rootUri,
      capabilities: {},
    })
      .then(() => {
        this.ready = true;
        this.sendNotification("initialized", {});
        for (const doc of vscode.workspace.textDocuments) {
          if (doc.languageId === "sciscript") {
            this.didOpen(doc);
          }
        }
      })
      .catch((err) => {
        output.appendLine(`[sciscript] Initialize error: ${err.message}`);
      });
  }

  stop() {
    if (!this.proc) return;
    try {
      this.sendNotification("shutdown", null);
      this.sendNotification("exit", null);
    } catch (_) {}
    try {
      this.proc.kill();
    } catch (_) {}
    this.proc = null;
    this.ready = false;
  }

  sendRaw(payload) {
    if (!this.proc || !this.proc.stdin.writable) return;
    const body = Buffer.from(JSON.stringify(payload), "utf8");
    const header = Buffer.from(`Content-Length: ${body.length}\r\n\r\n`, "ascii");
    this.proc.stdin.write(Buffer.concat([header, body]));
  }

  sendRequest(method, params) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.sendRaw({ jsonrpc: "2.0", id, method, params });
    });
  }

  sendNotification(method, params) {
    this.sendRaw({ jsonrpc: "2.0", method, params });
  }

  didOpen(doc) {
    if (!this.ready) return;
    this.sendNotification("textDocument/didOpen", {
      textDocument: {
        uri: doc.uri.toString(),
        languageId: "sciscript",
        version: doc.version,
        text: doc.getText(),
      },
    });
  }

  didChange(doc) {
    if (!this.ready) return;
    this.sendNotification("textDocument/didChange", {
      textDocument: {
        uri: doc.uri.toString(),
        version: doc.version,
      },
      contentChanges: [{ text: doc.getText() }],
    });
  }

  didSave(doc) {
    if (!this.ready) return;
    this.sendNotification("textDocument/didSave", {
      textDocument: { uri: doc.uri.toString() },
      text: doc.getText(),
    });
  }

  didClose(doc) {
    if (!this.ready) return;
    this.sendNotification("textDocument/didClose", {
      textDocument: { uri: doc.uri.toString() },
    });
  }

  onData(chunk) {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    while (true) {
      const sepIdx = this.buffer.indexOf("\r\n\r\n");
      if (sepIdx === -1) return;

      const headerStr = this.buffer.slice(0, sepIdx).toString("ascii");
      const match = /Content-Length:\s*(\d+)/i.exec(headerStr);
      if (!match) {
        this.buffer = this.buffer.slice(sepIdx + 4);
        continue;
      }

      const len = parseInt(match[1], 10);
      const total = sepIdx + 4 + len;
      if (this.buffer.length < total) return;

      const bodyBytes = this.buffer.slice(sepIdx + 4, total);
      this.buffer = this.buffer.slice(total);

      try {
        const msg = JSON.parse(bodyBytes.toString("utf8"));
        this.handleMessage(msg);
      } catch (err) {
        output.appendLine(`[sciscript] JSON parse error: ${err.message}`);
      }
    }
  }

  handleMessage(msg) {
    if (msg.id !== undefined && this.pending.has(msg.id)) {
      const { resolve, reject } = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      if (msg.error) {
        reject(new Error(msg.error.message || "LSP request error"));
      } else {
        resolve(msg.result);
      }
      return;
    }

    if (msg.method === "textDocument/publishDiagnostics" && msg.params) {
      const uri = vscode.Uri.parse(msg.params.uri);
      const list = (msg.params.diagnostics || []).map((d) => {
        const sev =
          d.severity === 1
            ? vscode.DiagnosticSeverity.Error
            : d.severity === 2
            ? vscode.DiagnosticSeverity.Warning
            : vscode.DiagnosticSeverity.Information;
        const diag = new vscode.Diagnostic(toVscodeRange(d.range), d.message, sev);
        diag.code = d.code;
        diag.source = d.source || "sciscript";
        return diag;
      });
      diagnostics.set(uri, list);
    }
  }
}

function restartClient() {
  if (client) {
    client.stop();
  }
  diagnostics.clear();
  client = new SciScriptLspClient(resolveServerPath());
  client.start();
}

function runCliOnFile(subcommand, uriArg) {
  let filePath = null;
  if (typeof uriArg === "string") {
    filePath = vscode.Uri.parse(uriArg).fsPath;
  } else {
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.document.languageId !== "sciscript") {
      vscode.window.showInformationMessage("Open a .sci file to run SciScript.");
      return;
    }
    filePath = editor.document.uri.fsPath;
    editor.document.save();
  }
  const bin = resolveServerPath();
  let term = vscode.window.terminals.find((t) => t.name === "SciScript");
  if (!term) {
    term = vscode.window.createTerminal("SciScript");
  }
  term.show(true);
  term.sendText(`"${bin}" ${subcommand} "${filePath}"`);
}

function activate(context) {
  output = vscode.window.createOutputChannel("SciScript");
  diagnostics = vscode.languages.createDiagnosticCollection("sciscript");
  context.subscriptions.push(output, diagnostics);

  restartClient();

  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument((doc) => {
      if (doc.languageId === "sciscript" && client) client.didOpen(doc);
    }),
    vscode.workspace.onDidChangeTextDocument((e) => {
      if (e.document.languageId === "sciscript" && client) client.didChange(e.document);
    }),
    vscode.workspace.onDidSaveTextDocument((doc) => {
      if (doc.languageId === "sciscript" && client) client.didSave(doc);
    }),
    vscode.workspace.onDidCloseTextDocument((doc) => {
      if (doc.languageId === "sciscript") {
        if (client) client.didClose(doc);
        diagnostics.delete(doc.uri);
      }
    }),
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("sciscript.serverPath")) {
        restartClient();
      }
    }),

    // 1. Hover
    vscode.languages.registerHoverProvider("sciscript", {
      async provideHover(document, position) {
        if (!client || !client.ready) return null;
        try {
          const res = await client.sendRequest("textDocument/hover", {
            textDocument: { uri: document.uri.toString() },
            position: { line: position.line, character: position.character },
          });
          if (!res || !res.contents) return null;
          const val = typeof res.contents === "string" ? res.contents : res.contents.value;
          const range = res.range ? toVscodeRange(res.range) : undefined;
          return new vscode.Hover(new vscode.MarkdownString(val), range);
        } catch (_) {
          return null;
        }
      },
    }),

    // 2. Signature Help
    vscode.languages.registerSignatureHelpProvider(
      "sciscript",
      {
        async provideSignatureHelp(document, position) {
          if (!client || !client.ready) return null;
          try {
            const res = await client.sendRequest("textDocument/signatureHelp", {
              textDocument: { uri: document.uri.toString() },
              position: { line: position.line, character: position.character },
            });
            if (!res || !Array.isArray(res.signatures) || res.signatures.length === 0) {
              return null;
            }
            const help = new vscode.SignatureHelp();
            help.activeSignature = res.activeSignature || 0;
            help.activeParameter = res.activeParameter || 0;
            help.signatures = res.signatures.map((s) => {
              const docVal =
                s.documentation && typeof s.documentation === "object"
                  ? new vscode.MarkdownString(s.documentation.value)
                  : s.documentation || "";
              const si = new vscode.SignatureInformation(s.label, docVal);
              si.parameters = (s.parameters || []).map(
                (p) => new vscode.ParameterInformation(p.label, p.documentation || "")
              );
              return si;
            });
            return help;
          } catch (_) {
            return null;
          }
        },
      },
      "(",
      ","
    ),

    // 3. Code Actions / Quick Fixes
    vscode.languages.registerCodeActionsProvider("sciscript", {
      async provideCodeActions(document, range) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/codeAction", {
            textDocument: { uri: document.uri.toString() },
            range: {
              start: { line: range.start.line, character: range.start.character },
              end: { line: range.end.line, character: range.end.character },
            },
            context: { diagnostics: [] },
          });
          return (res || []).map((a) => {
            const kind =
              a.kind === "quickfix"
                ? vscode.CodeActionKind.QuickFix
                : vscode.CodeActionKind.RefactorRewrite;
            const action = new vscode.CodeAction(a.title, kind);
            action.isPreferred = Boolean(a.isPreferred);
            if (a.edit) {
              action.edit = toVscodeWorkspaceEdit(a.edit);
            }
            return action;
          });
        } catch (_) {
          return [];
        }
      },
    }),

    // 4. Document Highlight (Read vs. Write)
    vscode.languages.registerDocumentHighlightProvider("sciscript", {
      async provideDocumentHighlights(document, position) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/documentHighlight", {
            textDocument: { uri: document.uri.toString() },
            position: { line: position.line, character: position.character },
          });
          return (res || []).map((h) => {
            const kind =
              h.kind === 3
                ? vscode.DocumentHighlightKind.Write
                : vscode.DocumentHighlightKind.Read;
            return new vscode.DocumentHighlight(toVscodeRange(h.range), kind);
          });
        } catch (_) {
          return [];
        }
      },
    }),

    // 5. CodeLens (▶ Run / ▶ Run Test)
    vscode.languages.registerCodeLensProvider("sciscript", {
      async provideCodeLenses(document) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/codeLens", {
            textDocument: { uri: document.uri.toString() },
          });
          return (res || []).map((l) => new vscode.CodeLens(toVscodeRange(l.range), l.command));
        } catch (_) {
          return [];
        }
      },
    }),

    // 6. Semantic Tokens (Full)
    vscode.languages.registerDocumentSemanticTokensProvider(
      "sciscript",
      {
        async provideDocumentSemanticTokens(document) {
          if (!client || !client.ready) return null;
          try {
            const res = await client.sendRequest("textDocument/semanticTokens/full", {
              textDocument: { uri: document.uri.toString() },
            });
            if (!res || !Array.isArray(res.data)) return null;
            return new vscode.SemanticTokens(new Uint32Array(res.data));
          } catch (_) {
            return null;
          }
        },
      },
      SEMANTIC_LEGEND
    ),

    // 7. Document Formatting
    vscode.languages.registerDocumentFormattingEditProvider("sciscript", {
      async provideDocumentFormattingEdits(document, options) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/formatting", {
            textDocument: { uri: document.uri.toString() },
            options: { tabSize: options.tabSize || 4, insertSpaces: true },
          });
          return (res || []).map((e) => vscode.TextEdit.replace(toVscodeRange(e.range), e.newText));
        } catch (_) {
          return [];
        }
      },
    }),

    // 8. Folding Ranges
    vscode.languages.registerFoldingRangeProvider("sciscript", {
      async provideFoldingRanges(document) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/foldingRange", {
            textDocument: { uri: document.uri.toString() },
          });
          return (res || []).map((r) => {
            const kind =
              r.kind === "comment"
                ? vscode.FoldingRangeKind.Comment
                : vscode.FoldingRangeKind.Region;
            return new vscode.FoldingRange(r.startLine, r.endLine, kind);
          });
        } catch (_) {
          return [];
        }
      },
    }),

    // 9. Call Hierarchy
    vscode.languages.registerCallHierarchyProvider("sciscript", {
      async prepareCallHierarchy(document, position) {
        if (!client || !client.ready) return null;
        try {
          const res = await client.sendRequest("textDocument/prepareCallHierarchy", {
            textDocument: { uri: document.uri.toString() },
            position: { line: position.line, character: position.character },
          });
          if (!Array.isArray(res) || res.length === 0) return null;
          return res.map(toCallHierarchyItem);
        } catch (_) {
          return null;
        }
      },
      async provideCallHierarchyIncomingCalls(item) {
        if (!client || !client.ready || !item._lspData) return [];
        try {
          const res = await client.sendRequest("callHierarchy/incomingCalls", {
            item: item._lspData,
          });
          return (res || []).map(
            (c) =>
              new vscode.CallHierarchyIncomingCall(
                toCallHierarchyItem(c.from),
                (c.fromRanges || []).map(toVscodeRange)
              )
          );
        } catch (_) {
          return [];
        }
      },
      async provideCallHierarchyOutgoingCalls(item) {
        if (!client || !client.ready || !item._lspData) return [];
        try {
          const res = await client.sendRequest("callHierarchy/outgoingCalls", {
            item: item._lspData,
          });
          return (res || []).map(
            (c) =>
              new vscode.CallHierarchyOutgoingCall(
                toCallHierarchyItem(c.to),
                (c.fromRanges || []).map(toVscodeRange)
              )
          );
        } catch (_) {
          return [];
        }
      },
    }),

    // 10. Go to Definition
    vscode.languages.registerDefinitionProvider("sciscript", {
      async provideDefinition(document, position) {
        if (!client || !client.ready) return null;
        try {
          const res = await client.sendRequest("textDocument/definition", {
            textDocument: { uri: document.uri.toString() },
            position: { line: position.line, character: position.character },
          });
          if (!res || !res.uri || !res.range) return null;
          return new vscode.Location(vscode.Uri.parse(res.uri), toVscodeRange(res.range));
        } catch (_) {
          return null;
        }
      },
    }),

    // 11. Find All References
    vscode.languages.registerReferenceProvider("sciscript", {
      async provideReferences(document, position, ctx) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/references", {
            textDocument: { uri: document.uri.toString() },
            position: { line: position.line, character: position.character },
            context: { includeDeclaration: ctx.includeDeclaration },
          });
          return (res || []).map(
            (loc) => new vscode.Location(vscode.Uri.parse(loc.uri), toVscodeRange(loc.range))
          );
        } catch (_) {
          return [];
        }
      },
    }),

    // 12. Scope-Aware Rename (F2)
    vscode.languages.registerRenameProvider("sciscript", {
      async prepareRename(document, position) {
        if (!client || !client.ready) {
          throw new Error("SciScript Language Server is not ready.");
        }
        const res = await client.sendRequest("textDocument/prepareRename", {
          textDocument: { uri: document.uri.toString() },
          position: { line: position.line, character: position.character },
        });
        if (!res || !res.range) {
          throw new Error("Cannot rename this element.");
        }
        return { range: toVscodeRange(res.range), placeholder: res.placeholder };
      },
      async provideRenameEdits(document, position, newName) {
        if (!client || !client.ready) return null;
        const res = await client.sendRequest("textDocument/rename", {
          textDocument: { uri: document.uri.toString() },
          position: { line: position.line, character: position.character },
          newName,
        });
        if (!res || !res.changes) return null;
        return toVscodeWorkspaceEdit(res);
      },
    }),

    // 13. Document Symbols (Outline & Breadcrumbs)
    vscode.languages.registerDocumentSymbolProvider("sciscript", {
      async provideDocumentSymbols(document) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/documentSymbol", {
            textDocument: { uri: document.uri.toString() },
          });
          return (res || []).map(mapDocumentSymbol);
        } catch (_) {
          return [];
        }
      },
    }),

    // 14. Workspace Symbols (Cmd+T)
    vscode.languages.registerWorkspaceSymbolProvider({
      async provideWorkspaceSymbols(query) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("workspace/symbol", { query });
          return (res || []).map(
            (s) =>
              new vscode.SymbolInformation(
                s.name,
                toVscodeSymbolKind(s.kind),
                "",
                new vscode.Location(vscode.Uri.parse(s.location.uri), toVscodeRange(s.location.range))
              )
          );
        } catch (_) {
          return [];
        }
      },
    }),

    // 15. Inlay Hints
    vscode.languages.registerInlayHintsProvider("sciscript", {
      async provideInlayHints(document) {
        const enabled = vscode.workspace
          .getConfiguration("sciscript")
          .get("inlayHints.enabled", true);
        if (!enabled || !client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/inlayHint", {
            textDocument: { uri: document.uri.toString() },
          });
          return (res || []).map(
            (h) =>
              new vscode.InlayHint(
                new vscode.Position(h.position.line, h.position.character),
                h.label,
                vscode.InlayHintKind.Type
              )
          );
        } catch (_) {
          return [];
        }
      },
    }),

    // 16. Context-Aware Completions
    vscode.languages.registerCompletionItemProvider(
      "sciscript",
      {
        async provideCompletionItems(document, position) {
          if (!client || !client.ready) return [];
          try {
            const items = await client.sendRequest("textDocument/completion", {
              textDocument: { uri: document.uri.toString() },
              position: { line: position.line, character: position.character },
            });
            return (items || []).map((it) => {
              const ci = new vscode.CompletionItem(
                it.label,
                toVscodeCompletionKind(it.kind)
              );
              ci.detail = it.detail;
              if (it.documentation) {
                ci.documentation =
                  typeof it.documentation === "object"
                    ? new vscode.MarkdownString(it.documentation.value)
                    : it.documentation;
              }
              return ci;
            });
          } catch (_) {
            return [];
          }
        },
      },
      ".",
      "[",
      "{"
    ),

    // Commands
    vscode.commands.registerCommand("sciscript.runFile", (uri) => runCliOnFile("run", uri)),
    vscode.commands.registerCommand("sciscript.checkFile", (uri) => runCliOnFile("check", uri)),
    vscode.commands.registerCommand("sciscript.testFile", (uri) => runCliOnFile("test", uri)),
    vscode.commands.registerCommand("sciscript.restartServer", () => {
      restartClient();
      vscode.window.showInformationMessage("SciScript Language Server restarted.");
    })
  );
}

function deactivate() {
  if (client) {
    client.stop();
    client = null;
  }
}

module.exports = { activate, deactivate };
