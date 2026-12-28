---
title = "Compiler Architecture"
eyebrow = "Internals"
description = "Concise overview of SciScript's Rust compiler pipeline and the high-level methods used across lexing, parsing, dimensional analysis, MIR autodiff, RC insertion, and Cranelift codegen."
lead = "SciScript is a modular Rust compiler backed by Cranelift for both JIT execution and AOT native binaries. Here is the pipeline and the core methods each stage uses."
---

## End-to-End Pipeline

```text
Source (.sci)
  │
  ▼  sciscript-lexer & sciscript-parser    Single-pass scanner + recursive descent / Pratt parser
AST
  │
  ▼  sciscript-driver (packages)           BFS `use` discovery (embedded stdlib + local files + Cargo libs)
Resolved Module Graph
  │
  ▼  sciscript-units & sciscript-ty        8-axis rational unit algebra, shape/bounds & anti-aliasing check
CheckedProgram  ─────────────────────────▶ Also directly powers `sciscript lsp` (hover, hints, symbols)
  │
  ▼  sciscript-mir                         CFG lowering, unit erasure, forward-mode AD synthesis, RC pass
MirModule
  │
  ▼  sciscript-codegen (Cranelift)         SSA Variable construction, opt_level = speed
  ├── JITModule    ──▶ In-memory native execution (`run`, `test`, `repl`) + `dlopen` native packages
  └── ObjectModule ──▶ PIC `.o` + system `cc` + `libsciscript_stdlib.a` ──▶ Standalone native binary
```

## High-Level Methods by Stage

### 1. Whitespace-Aware Lexing & Pratt Parsing
- **Single-pass lexer (`compiler/lexer`):** Scans UTF-8 bytes directly and attaches a `had_whitespace_before` flag to every token. That single bit cleanly separates indexing (`a[i]`) from physical unit attachment (`9.81 [m/s^2]`) without grammar ambiguity, while handling nested `/* */` comments, `///` doc comments, Unicode math identifiers, and dotted broadcast operators.
- **Recursive descent + Pratt expressions (`compiler/parser`):** Declarations, statements, types, and unit expressions use straightforward recursive descent; expressions use top-down operator precedence (Pratt parsing) with exact binding powers (so `^` binds tighter than unary `-` and `|>` sits cleanly between arithmetic and comparisons). Interpolated `${...}` strings are re-lexed and parsed with shifted byte spans for accurate diagnostics.

### 2. Rational-Vector Dimensional Analysis & Zero-Cost Erasure
- **Algebraic representation (`compiler/units`):** Every physical dimension is reduced to an 8-element vector of exact rational exponents `[L, M, T, I, Θ, N, J, Angle]` paired with a linear scale factor and optional affine offset (for `degC`/`degF`).
- **Compile-time checking:** Addition/subtraction check vector equality; multiplication/division add/subtract exponent vectors; constant integer powers scale them; `sqrt` halves them; affine units are restricted to non-multiplicative contexts.
- **Erasure:** During MIR lowering, all `float[Dim]` values erase to plain IEEE-754 `f64`. Unit scale factors and affine offsets are emitted inline only at unit attachment (`v [km]`) and conversion (`v in [mm]`) sites — zero runtime unit tags.

### 3. Unified Semantic, Shape & Alias Analysis
- **Multi-pass checking (`compiler/ty`):** Pass 1 registers imports, types, `dim`/`unit`, and structs; Pass 2 registers function/method signatures; Pass 3 type-checks bodies with local synthesis and single-pass structural unification for `<T>`, `<const N: int>`, and `<dim D>` calls.
- **Directional shapes & bounds:** Static (`Const(N)`) and dynamic (`?`) dimensions allow widening (`Const -> ?`) while rejecting unsafe narrowing (`E0306`), and constant indices on static containers are bounds-checked statically (`E0307`).
- **Immutability anti-aliasing:** Tracks binding mutability across expressions and parameters (`E0206`), forbidding mutable aliasing of `let` reference containers without explicit `copy`/`deepcopy`.
- **Single source of truth for LSP:** The checker records per-span types, unit scales, lexical definitions/references, inlay hints, and call edges in one `CheckedProgram` shared directly by MIR lowering and `sciscript-lsp`.

### 4. MIR-Level Forward-Mode Autodiff Synthesis
- **Program transformation (`compiler/mir`):** Rather than overloading operators at runtime, `synthesize_forward_ad` clones each `ad.deriv(f, x)` target's MIR control-flow graph into a tangent function `f__jvp(x, dx)`.
- **Dual locals in-place:** Every primal `f64` virtual local is paired with a shadow tangent `f64` local, and dual-number chain rules are emitted inline alongside the primal instructions — preserving branches and loops with zero heap allocation.

### 5. Deterministic Reference Counting (`+0 / +1`)
- **Intrusive RC (`runtime` + `compiler/mir`):** Heap containers (`SciVec`, `SciMat`, `SciStr`, `SciTuple`, `SciObjVec`, `@drop` `SciExtern`) share a common `RcHeader` at offset 0.
- **CFG-aware insertion pass:** `insert_rc_pass` enforces a `+0 borrow` convention for non-reassigned pointer parameters and `+1 owned` for locals and return values. It inspects loop membership and single-def/use temporaries to elide redundant retain/release pairs via dead-temporary moves.

### 6. Unified Cranelift JIT & AOT Code Generation
- **Single lowering target (`compiler/codegen`):** Both JIT and AOT translate the same `MirModule` into Cranelift IR (`opt_level = speed`), declaring MIR locals as Cranelift `Variable`s so Cranelift's SSA builder handles phi insertion across all CFG merges automatically.
- **JIT vs. AOT emission:** `JITModule` links `sciscript-rt`, `sciscript-stdlib`, and any auto-built native Cargo packages via `dlopen`/`dlsym` for instant `run`/`test`/`repl` execution. `ObjectModule` emits PIC `.o` object files wrapped in a C `main` entry point and invokes the system C compiler (`cc`) to link a standalone binary.
