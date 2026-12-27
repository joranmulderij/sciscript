# SciScript for VS Code

Full IDE support for **SciScript** (`.sci`) powered by `sciscript lsp` — zero npm dependencies required.

## Installation

1. **Build (or install) the `sciscript` CLI binary:**
   ```bash
   cargo build --release -p sciscript-cli
   # Optional: install globally into ~/.cargo/bin/sciscript
   cargo install --path crates/sciscript-cli
   ```
2. **Install the VS Code extension** from the packaged `.vsix`:
   ```bash
   code --install-extension editors/vscode/sciscript-0.1.0.vsix --force
   ```
   *(Rebuild `.vsix` anytime with `python3 editors/vscode/package_vsix.py`.)*

## Full Feature Set
- **Live Diagnostics:** Syntax, static type (`E0204`), SI physical unit (`E0201`), matrix shape (`E0304`), immutability (`E0206`), and arity (`E0209`) checks as you type.
- **Hover & Inlay Hints:** Inferred types and physical units (`: float[m/s]`, `Mat<float[N/m], 3, 3>`).
- **Signature Help (`(` / `,`):** Live parameter signatures with active parameter highlighting.
- **Quick Fixes & Refactorings (`Cmd+.`):** Change `let` to `var`, insert `as float` casts, or insert explicit inferred type annotations.
- **Lexical Scope-Aware Rename (`F2`):** Renames declarations and references (including inside `${...}` interpolated strings) strictly within lexical scope.
- **Go to Definition (`F12`), Find References (`Shift+F12`), Document Highlights (Read vs. Write).**
- **CodeLens:** Clickable `▶ Run` above `fn main()` and `▶ Run Test` above `@test` functions.
- **Semantic Tokens, Document Formatting (`Shift+Alt+F`), Folding Ranges, Outline & Workspace Symbols (`Cmd+T`), Call Hierarchy.**
- **Context-Aware Completions:** SI units inside `[...]`, struct/module fields after `.`, and in-scope symbols.
