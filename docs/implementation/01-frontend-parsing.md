# 01 — Frontend: Lexing, Parsing, CST & Diagnostics

The frontend transforms UTF-8 `.sci` source files into a lossless Concrete Syntax Tree (CST) with complete span and trivia (comments/whitespace) fidelity, enabling accurate diagnostics, formatting, and IDE features.

---

## 1. Source Management & Interning (`sciscript-span`)

- **Interned Identifiers (`lasso`)**: All identifier strings, module names, and unit symbols are interned into compact 32-bit `Symbol` handles (`Spur`). Comparing identifiers during name resolution and unit parsing becomes an $O(1)$ integer comparison.
- **Compact Spans (`text-size`)**: Every token and AST node records a `Span { file: FileId, range: TextRange }` (12 bytes total), avoiding heap-allocated line/column structs on every node. Line/column numbers are computed lazily from a precomputed newline-offset table only when formatting a diagnostic.

---

## 2. Lexing (`sciscript-lexer`)

Because SciScript uses explicit curly-brace blocks (`{ ... }`) with **no significant whitespace**, lexing is a single, fast, stateless-except-strings DFA powered by **`logos`**:

- **Keywords**: `fn`, `let`, `var`, `const`, `unit`, `dim`, `struct`, `enum`, `trait`, `impl`, `if`, `else`, `match`, `for`, `while`, `loop`, ...
- **Comments**: `//` line comments, `///` doc comments, and nestable `/* ... */` block comments (tracked via a small nesting counter callback in `logos`).
- **Unicode identifiers**: Validated via `unicode-ident` so Greek letters like `ω_n`, `Δt`, and `θ` work seamlessly.
- **Numeric literals**: integers (`0xff`, `1_000` -> `int`), floats (`1.5e-9` -> `float`), imaginary suffix (`3.0i` -> `complex`).
- **Operators**: Dotted broadcast operators (`.+`, `.-`, `.*`, `./`, `.^`, `.==`, `.<`, `.<=`, `.>`, `.>=`, `.(`), logical operators (`&&`, `||`, `!`), pipe (`|>`), ranges (`..`, `..=`), and linear solve (`\`).
- **Strings & bytes**: UTF-8 strings (`"..."`, `r"..."`), raw byte literals (`b"..."`), and interpolated strings (`"v = ${v in [km/s]:.2f}"` using a lightweight lexer mode stack so expressions inside `${ ... }` are lexed directly without re-scanning). There is no separate `char` literal.

### Optional Semicolons & Newline Statement Separation
Just like Swift, Kotlin, and Go, whitespace/indentation never affects block nesting, while newlines cleanly separate statements so trailing semicolons aren't required:
- A `NEWLINE` trivia token acts as an implicit statement separator when the previous token can end an expression (identifiers, literals, `)`, `]`, `}`, `?`) and the next non-trivia token does not continue the expression (e.g., binary operators like `+`, `*`, `|>`, `.`, or `else`).
- Explicit `;` is always accepted for placing multiple statements on one line (`let a = 1; let b = 2`) or discarding the final expression value of a block.

### Disambiguating Indexing `a[i]` vs. Unit Attachment `9.81 [m/s^2]`
Because every token preserves exact trivia and byte offsets in the CST:
- `x[0]` (adjacent `[`, zero whitespace): always parsed as an **index/slice postfix**.
- `9.81 [m/s^2]`, `(a + b) [kPa]`, `[1.0, 2.0] [mm]` (whitespace before `[`, or `[` directly after a type in type position like `float[m/s]`): parsed as a **unit attachment**.
- Inside `[unit_expr]`, the parser enters a dedicated mini-grammar `parse_unit_expr()` where identifiers resolve in the unit namespace (`m`, `s`, `kg`, `kN`, `degC`) and only `*`, `/`, `·`, `^`, and `(...)` are valid.

---

## 3. Lossless CST & Error-Recovering Parser (`sciscript-syntax`, `sciscript-parser`)

### Why `rowan` (Red-Green CST)?
Instead of discarding comments and whitespace during parsing, we use **`rowan`** (the lossless syntax tree library powering `rust-analyzer`):
- **IDE & Formatter Ready**: `sci fmt` and `sci-lsp` operate directly on the lossless CST without needing a separate parser.
- **Doc Comments**: `///` doc comments remain attached to their target `FnDecl` / `StructDecl` / `EnumDecl` nodes automatically.
- **Resilient Partial Trees**: Even mid-keystroke in an editor, `rowan` produces a complete CST containing `ERROR` nodes so type inference and hover completions keep working on the rest of the file.

### Parsing Strategy
- **Top-level & Statements**: Hand-written **recursive descent** parser, giving full control over error recovery and domain-specific constructs (`unit`, `dim`, `@derive`, `[unit]` attachments).
- **Expressions**: **Pratt (top-down operator precedence) parser** encoding the 13 precedence levels cleanly, including the mathematical convention that `-x^2` binds as `-(x^2)` while `2^-3` binds as `2^(-3)` (achieved by giving prefix unary operators a binding power slightly lower than `^` on the left, while permitting unary parsing in the right-hand `nud` of `^`).
- **Set-Builder vs. Matrix Literals**: Inside `[ ... ]`, after parsing the first expression, peeking `|` dispatches to the set-builder comprehension parser (`[expr | pat in iter, guard]`), while `,` / `;` dispatches to vector/matrix literal parsing.
- **Error Recovery**:
  - Within `{ ... }` blocks: on unexpected tokens, wrap tokens in an `ERROR` node and advance to the next statement boundary or matching `}`.
  - Within delimited lists (`(...)`, `[...]`): synchronize on `,`, `;`, or the matching closing delimiter.
  - At top-level: synchronize on item-starting keywords (`fn`, `struct`, `enum`, `trait`, `impl`, `unit`, `dim`, `use`, `pub`, `@`).

---

## 4. Rich Diagnostics (`sciscript-diag`)

All compiler phases (lexing, parsing, resolution, type/unit checking, MIR) emit structured `Diagnostic` values containing:
- Diagnostic code (e.g., `E0201` for unit mismatch, `E0304` for matrix shape mismatch)
- Primary span + secondary labeled spans (e.g., where a variable's unit was inferred)
- Structured help hints & machine-applicable code fixes (used by `sci-lsp` Quick Fixes)

Rendered in the terminal via **`ariadne`**:

```text
error[E0201]: incompatible physical dimensions in addition
  ┌─ pendulum.sci:14:19
  │
11 │     let length = 1.5 [m]
   │                  ------- has dimension `Length` [m]
12 │     let period = 2.4 [s]
   │                  ------- has dimension `Time` [s]
   │
14 │     let bad = length + period
   │               ^^^^^^ ^ ^^^^^^ cannot add `float[m]` and `float[s]`
   │
   = help: physical quantities must share identical dimensions to be added or subtracted
```
