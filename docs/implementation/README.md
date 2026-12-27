# SciScript Implementation Architecture (Rust -> Native Machine Code)

This directory describes the complete engineering blueprint for implementing **SciScript** in Rust, compiling `.sci` source code directly to native machine code (both instant JIT execution for interactive scripting/REPL and heavily optimized AOT binaries for production simulations).

## Architectural Principles

1. **Query-Driven & Library-First (`salsa`)**: Every compiler phase is a pure, memoized query inside a shared incremental database. The exact same compiler engine powers the CLI (`sci run` / `sci build`), the interactive REPL (`sci repl`), and the Language Server (`sci-lsp`) with zero duplicated logic.
2. **Dual Native Codegen Backends**:
   - **Cranelift (`cranelift-jit` / `cranelift-object`)** for sub-100ms script execution, interactive REPL cells, Jupyter notebooks, and fast debug builds.
   - **LLVM (`inkwell`)** for `--release` AOT executables and shared libraries (`--cdylib`), delivering AVX2/AVX-512/NEON auto-vectorization, FMA contraction, and Link-Time Optimization (LTO).
3. **Zero-Cost Scientific Abstractions**: Physical units (`float[kg*m/s^2]`), static tensor shapes, and broadcasted array chains are fully resolved, fused, and erased in the mid-level IR (MIR) before reaching codegen.
4. **Clean Separation Between Compiler & Native Runtime**: Generated machine code calls into a slim, C-ABI Rust runtime (`sciscript-rt`) only for dynamic allocations, CoW tensor management, BLAS/LAPACK kernels, ODE solvers, I/O, and plotting.

---

## End-to-End Compilation Pipeline

```mermaid
flowchart TD
    SRC["Source Files (.sci) + sci.toml"] --> LEX["sciscript-lexer\n(logos DFA + Interpolated Strings)"]
    LEX --> PARSE["sciscript-parser\n(Pratt + Recursive Descent -> rowan CST)"]
    PARSE --> HIR["sciscript-hir & sciscript-resolve\n(Desugaring, @derive Expansion, Module Graph)"]
    HIR --> TY["sciscript-ty\n(HM Inference, SI Unit Solver, Shape Checker, Traits)"]
    TY --> MIR["sciscript-mir\n(SSA CFG, Unit Erasure, Autodiff, Loop Fusion, CoW/Perceus RC)"]
    MIR -->|"sci run / repl / debug"| CL["sciscript-codegen-cranelift\n(Fast JIT & Object Codegen)"]
    MIR -->|"sci build --release"| LLVM["sciscript-codegen-llvm (inkwell)\n(SIMD, FMA, LTO Machine Code)"]
    CL --> RT["sciscript-rt (In-Process Host Symbols)"]
    LLVM --> LINK["Linker (lld / cc) + libsciscript_rt.a"]
    LINK --> BIN["Native Executable / .so / .dylib / .dll"]
    RT --> RUN["Immediate Native Execution"]
```

---

## Cargo Workspace Separation

The codebase is split into narrowly scoped crates with strict acyclic dependencies so incremental Rust builds remain fast and each compiler stage can be unit-tested and snapshot-tested in isolation:

```text
sciscript/
├── Cargo.toml                         # Workspace manifest
├── crates/
│   ├── sciscript-span/                # FileId, TextRange, string interning (lasso)
│   ├── sciscript-diag/                # Structured diagnostics & terminal rendering (ariadne)
│   ├── sciscript-lexer/               # Tokenization (logos), nested /* */, unit-bracket disambiguation
│   ├── sciscript-syntax/              # Lossless CST (rowan) & typed AST view wrappers
│   ├── sciscript-parser/              # Error-recovering recursive descent + Pratt parser
│   ├── sciscript-hir/                 # High-level IR and desugaring
│   ├── sciscript-resolve/             # Module tree, imports, visibility, name resolution
│   ├── sciscript-units/               # Rational-exponent SI dimension algebra & affine units
│   ├── sciscript-ty/                  # Bidirectional HM typechecker, trait solver, shape checker
│   ├── sciscript-mir/                 # SSA MIR, unit erasure, AD passes, loop fusion, CoW RC
│   ├── sciscript-codegen/             # Backend-agnostic ABI, layout, and CodegenBackend trait
│   ├── sciscript-codegen-cranelift/   # Cranelift JIT & AOT backend
│   ├── sciscript-codegen-llvm/        # LLVM (inkwell) optimizing AOT backend
│   ├── sciscript-driver/              # Salsa DB orchestration, caching, linker invocation
│   ├── sciscript-rt/                  # C-ABI native runtime (CoW tensors, Rayon, math, I/O)
│   ├── sciscript-plot/                # Plot scene graph, plotters/tiny-skia SVG/PNG/PDF/TikZ, egui_plot viewer
│   ├── sciscript-pkg/                 # sci.toml manifest, dependency resolver, lockfile
│   ├── sciscript-repl/                # Interactive JIT REPL & Jupyter ZMQ kernel
│   ├── sciscript-lsp/                 # Language Server Protocol (tower-lsp)
│   └── sciscript-cli/                 # `sciscript` binary entry point (clap)
├── stdlib/                            # Pure SciScript standard library source (.sci)
│   ├── core/                          # Numeric traits, Option, Result, Vec/Mat, str/bytes, std.ffi
│   ├── math/                          # Special functions, constants, polynomials
│   ├── units/                         # SI base/derived units & CODATA constants
│   ├── linalg/                        # High-level typed wrappers over sciscript-rt BLAS/faer
│   ├── ode/                           # Typed model/ODE solver API
│   ├── optimize/                      # L-BFGS-B, LM, Brent wrappers + AD glue
│   ├── signal/                        # FFT, filters, control theory
│   ├── stats/                         # Distributions & RNG
│   ├── data/                          # Typed Table, CSV, Parquet, HDF5
│   └── plot/                          # Typed Figure / Axes / Theme API
├── editors/
│   └── vscode/                        # Zero-dependency VS Code extension (`sciscript lsp`, syntax highlighting, .vsix)
├── docs/                              # Language specification website
└── implementation/                    # This architecture documentation
```

---

## How Subsystems Integrate

### 1. Shared `salsa` Database
`sciscript-driver` defines the central `SciDatabase` implementing query groups for parsing, name resolution, type checking, and MIR generation:
- Editing a single `.sci` file invalidates only that file's CST and downstream queries whose **public item signatures** changed (body-only edits never re-typecheck dependents).
- `sciscript-lsp` holds the exact same `SciDatabase` in memory, answering hover queries (including inferred physical units and matrix shapes!) in single-digit milliseconds.

### 2. Standard Library Embedding & Precompilation
- The `stdlib/` `.sci` sources are embedded into the compiler binary (or shipped alongside the toolchain) and precompiled to serialized **metadata (`.scimeta`) + MIR/LLVM bitcode archives** during toolchain build.
- Generic stdlib functions (e.g., `trapz<dim X, dim Y>`, `normalize<T, dim D, const N>`) serialize their typed HIR/MIR so user code can monomorphize and inline them across crate boundaries.

### 3. Runtime Bridge (`sciscript-rt`)
- In **AOT mode**, `sciscript-driver` links the compiled object files with `libsciscript_rt.a` (a `staticlib` compiled from `crates/sciscript-rt`) and optional native BLAS/LAPACK libraries.
- In **JIT mode**, `sciscript-codegen-cranelift` registers the function pointers of `sciscript-rt` directly into `JITBuilder::symbols(...)`, allowing instant execution of plotting windows, FFTs, and linear solvers inside `sci run` and `sci repl` without invoking a system linker.

---

## Detailed Design Documents

| Document | Contents |
| :--- | :--- |
| [01-frontend-parsing.md](01-frontend-parsing.md) | Source spans, `logos` lexer, brace-delimited Pratt/recursive-descent parser, `rowan` CST, diagnostics |
| [02-type-system-and-units.md](02-type-system-and-units.md) | HIR desugaring, HM type inference, SI rational-vector unit solver, const shapes & `einsum` |
| [03-mir-autodiff-and-optimizations.md](03-mir-autodiff-and-optimizations.md) | SSA MIR, unit erasure, broadcast loop fusion, forward-mode AD (+ Phase 2 reverse-mode), CoW + Perceus RC |
| [04-codegen-and-linking.md](04-codegen-and-linking.md) | Backend abstraction, Cranelift JIT, LLVM (`inkwell`) AOT + SIMD, ABI layout, C/Fortran FFI, linking |
| [05-runtime-and-stdlib.md](05-runtime-and-stdlib.md) | `sciscript-rt` tensor layout, `faer`/BLAS, ODE/optimization solvers, HDF5/Parquet, and `std.plot` rendering |
| [06-tooling-and-ecosystem.md](06-tooling-and-ecosystem.md) | `sci` CLI, package manager, REPL & Jupyter kernel, `tower-lsp` & VS Code extension, snapshot/property testing & fuzzing |
| [07-crates-and-dependencies.md](07-crates-and-dependencies.md) | Complete catalog of Rust crates, alternatives considered, and sample root `Cargo.toml` |
