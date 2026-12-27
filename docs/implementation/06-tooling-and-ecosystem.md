# 06 — Developer Tooling, LSP, REPL, Packaging & Testing

A scientific language succeeds or fails on its interactive ergonomics and reliability. Because the entire compiler is built as reusable Rust libraries over `salsa`, tooling shares a single source of truth.

---

## 1. Unified CLI (`sciscript-cli`)

Built with **`clap`** (derive API), exposing a cohesive Cargo-inspired workflow:

| Command | Action |
| :--- | :--- |
| `sciscript run file.sci` | Parse, type/unit-check, MIR-optimize, and execute immediately via Cranelift JIT. |
| `sciscript build [-o bin]` | Compile to a standalone native executable binary. |
| `sciscript check` | Run full type, unit, and static shape checking without codegen (instant feedback). |
| `sciscript test` | Discover and execute all `@test` functions natively via Cranelift JIT. |
| `sciscript repl` | Start an interactive stateful JIT terminal session. |
| `sciscript lsp` | Start the Language Server Protocol daemon over stdio. |

---

## 2. Build Cache & Package Manager (`sciscript-driver`, `sciscript-pkg`)

- **Content-Addressed Caching (`blake3`)**: Each compiled module's `.scimeta` (exported signatures) and object file (`.o`) are keyed by the `blake3` hash of its source, dependency interface hashes, target triple, and build flags. Body-only edits trigger zero downstream recompilation.
- **Manifest & Resolver (`sci.toml` / `sci.lock`)**:
  - Parsed with **`toml`** + **`serde`**; version constraints resolved via **`pubgrub`** (CDCL-based PubGrub version solver, giving clear conflict explanations) and **`semver`**.
  - Supports local path dependencies, Git repositories (`gix` / pure-Rust `gitoxide`), and registry packages (`reqwest`).

---

## 3. Interactive REPL & Jupyter Kernel (`sciscript-repl`)

Engineers iterate interactively. SciScript makes static typing feel as fluid as a dynamic notebook:

- **Terminal REPL (`rustyline`)**:
  - Maintains a persistent `ReplSession` holding the accumulated `salsa` database and a heap-allocated `ReplEnvironment` table storing live variable values (and their static types + units).
  - Each entered line/block is wrapped in a synthetic `__cell_N(env: *mut ReplEnv)` function, typechecked against previous bindings, compiled in ~15 ms via `cranelift-jit`, and executed immediately.
  - Supports magic inspection commands: `:type expr` (prints inferred type, physical unit, and tensor shape), `:mir fn_name`, `:time expr`.
- **Jupyter Kernel (`zeromq` / `zmq`)**:
  - Implements the Jupyter Wire Protocol v5 over ZeroMQ sockets.
  - When a cell returns a `plot.Figure`, the kernel automatically renders it headless to SVG and emits a `display_data` (`image/svg+xml`) message inline in the notebook!

---

## 4. Language Server Protocol (`sciscript-lsp`) & VS Code Extension

Built on **`tower-lsp`** + **`tokio`**, holding an in-memory **`salsa`** `SciDatabase`:

- **Real-Time Diagnostics**: Red squiggles for syntax, type, unit, and matrix shape errors as you type.
- **Unit- & Shape-Aware Hover & Inlay Hints**: Hovering any variable displays both its base type and inferred physical dimension/shape (e.g., `alpha: float[m^2/s]`, `K: Mat<float[N/m], 3, 3>`). Inlay hints optionally show inferred units on `let` bindings.
- **Semantic Tokens**: Differentiates physical units (`[m/s^2]`), derived struct types, and broadcasted operators using real compiler resolution.
- **Go-to-Definition, Find References, Rename, Format**: Powered directly by `sciscript-resolve` symbol tables and the `rowan` CST formatter (`sci fmt`).
- **Unit-Aware & Compiler-Backed Autocomplete**: Inside `[ ... ]` unit brackets, suggests matching SI units and prefixes; module/type member completions (`ode.`, `sol.`, struct fields) are driven directly from the canonical `sciscript_ty::builtins` registry shared with the compiler.

### VS Code Extension (`editors/vscode`)

Because all language intelligence lives in `sciscript-lsp`, the VS Code extension in `editors/vscode/` is a zero-dependency extension communicating directly with `sciscript lsp` over JSON-RPC stdio:

```text
editors/vscode/
├── package.json                        # `.sci` language registration, settings, commands
├── language-configuration.json         # Auto-closing `{}`, `[]`, `()`, `//` & `/* */` comment toggling
├── syntaxes/sciscript.tmLanguage.json  # TextMate grammar for `.sci` keywords, units, broadcast ops
├── extension.js                        # Zero-dependency JSON-RPC client spawning `sciscript lsp` + Run/Check/Test commands
└── package_vsix.py                     # Packages a standalone `sciscript-0.1.0.vsix` for `code --install-extension`
```

**Integration & SciScript-Specific IDE Features:**
- **Zero-Config Transport**: `extension.js` auto-locates `sciscript` (checking `sciscript.serverPath`, workspace `target/{release,debug}/sciscript`, `~/.cargo/bin/sciscript`, and `PATH`) and launches `sciscript lsp` over `stdio`.
- **Diagnostics, Hover & Completions**: Live red squiggles for syntax/type/unit/shape errors, hover tooltips showing inferred types and SI units (`float[m/s]`), and SI unit / stdlib completions.
- **Editor Commands**: `SciScript: Run Current File`, `SciScript: Check Current File`, `SciScript: Test Current File`, and `SciScript: Restart Language Server`.

---

## 5. Testing, Verification & Fuzzing Strategy

Scientific compilers require extraordinary correctness guarantees — a subtle wrong sign in an AD rule or unit conversion factor can invalidate an engineering design:

1. **Golden Snapshot Testing (`insta`)**:
   - Hundreds of small `.sci` fixtures snapshotting lexer streams, CST trees, error diagnostics, lowered HIR, optimized MIR, and LLVM IR.
2. **Property-Based Testing (`proptest`)**:
   - **Dimensional Algebra Laws**: Generates random expression trees with physical units and asserts associativity, commutativity, inverse cancellation, and exact unit-erasure equivalence.
   - **Autodiff Verification**: For randomly generated smooth SciScript functions (including branches and loops), verifies `ad.grad`, `ad.jacobian`, and `ad.hessian` against central finite differences and complex-step differentiation ($\text{Im}(f(x + i h)) / h$) to $< 10^{-9}$ relative error.
   - **Backend Equivalence**: Differential testing compiles the same test suite with both **Cranelift** and **LLVM** and verifies identical outputs.
3. **Parser & Compiler Fuzzing (`cargo-fuzz` / `libfuzzer-sys`)**:
   - Fuzzes the lexer, brace-delimited parser, and typechecker to guarantee zero panics on malformed input.
4. **Performance Benchmarks (`criterion`)**:
   - Continuous regression tracking against reference C/Rust/Julia kernels (2D heat stencil, dense GEMM, stiff BDF ODE solve, vectorized forward-mode AD Jacobians).
