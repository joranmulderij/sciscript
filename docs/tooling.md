---
title = "CLI, REPL, LSP & VS Code"
eyebrow = "Tooling"
description = "Reference for the sciscript CLI (run, build, check, test, repl, lsp), interactive REPL, 17-capability Language Server, formatter, and VS Code extension."
lead = "A single `sciscript` binary provides JIT execution, AOT compilation, static checking, testing, an interactive REPL, and a full Language Server."
---

## `sciscript` CLI Reference

| Command | Flags | Description |
| :--- | :--- | :--- |
| `sciscript run <file>` | `--pkg SPEC`, `--lib PATH` | Static check + Cranelift JIT compile and execute `main()` |
| `sciscript build <file>` | `-o <out>`, `--runtime <path>`, `--pkg SPEC`, `--lib PATH` | AOT compile to `.o` via Cranelift and link with `cc` against `libsciscript_stdlib.a` into a standalone executable |
| `sciscript check <file>` | `--pkg SPEC` | Fast syntax, type, unit, shape, and mutability check without codegen |
| `sciscript test <file>` | `--pkg SPEC`, `--lib PATH` | JIT-compile and run every `@test` function in the file |
| `sciscript repl` | — | Start the interactive JIT REPL |
| `sciscript lsp` | — | Run the JSON-RPC Language Server over stdio |

```bash
# Quick check & JIT run
sciscript check examples/truss_solve.sci
sciscript run examples/truss_solve.sci

# Build a standalone native executable
sciscript build examples/truss_solve.sci -o truss
./truss

# Run unit tests in a package
sciscript test examples/packages/thermo/thermo_test.sci
```

## Interactive JIT REPL

Launch `sciscript repl` for quick calculations and type/unit exploration:

- Type any expression to evaluate and print its value via Cranelift JIT.
- `let` and `var` bindings persist across lines in the session history.
- Built-in REPL commands:
  - `:type <expr>` — inspect the inferred type and physical unit of an expression without executing it.
  - `:quit` / `:q` — exit the REPL.

```text
sci> let v = 90.0 [km/h]
sci> :type v
float[m/s]
sci> v in [m/s]
25
```

## Language Server (`sciscript lsp`)

The built-in Language Server (`sciscript-lsp`) indexes workspace `.sci` files on startup, re-checks dependent modules on edit, and reuses the exact compiler analysis pass (`CheckedProgram`) to deliver 17 IDE capabilities:

| Category | Implemented Capabilities |
| :--- | :--- |
| Inspection | Live diagnostics, hover with doc comments + inferred types & SI units, inline type/unit inlay hints, signature help |
| Navigation | Go to Definition, Find References, Document Symbols, cross-file Workspace Symbols, Call Hierarchy, Document Highlight (read/write) |
| Editing | Context-aware completions (SI units inside `[...]`, members after `.`, locals/builtins/modules), scope-aware Rename, Quick Fixes (`let` → `var` on E0206, `as float` on E0204, insert type annotation) |
| Structure & Run | Delimiter-aware Document Formatting (`lsp/src/format.rs`), Folding Ranges, Semantic Tokens, CodeLens (`▶ Run` on `main`, `▶ Run Test` on `@test`) |

## VS Code Extension (`editors/vscode`)

The zero-dependency VS Code extension connects directly to `sciscript lsp` over stdio:

- Auto-detects `sciscript` in workspace `target/release`, `target/debug`, `~/.cargo/bin`, or `PATH` (overridable via `sciscript.serverPath`).
- Ships a dedicated TextMate grammar (`syntaxes/sciscript.tmLanguage.json`) and bracket/comment language configuration.
- Adds editor commands and title-bar actions: **Run File**, **Check File**, **Test File**, and **Restart Language Server**, plus a toggle for `sciscript.inlayHints.enabled`.
