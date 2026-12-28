---
title = "Syntax & Grammar"
eyebrow = "Language Reference"
description = "Lexical structure, brace-delimited layout, comments, Unicode math identifiers, literals, string interpolation, and exact Pratt operator precedence."
lead = "Complete lexical rules, literal forms, and exact operator precedence as implemented in `sciscript-lexer` and `sciscript-parser`."
---

## Source Encoding & Brace-Delimited Layout

- Source files are UTF-8 encoded with the `.sci` extension.
- **No significant indentation:** All blocks (`fn`, `struct`, `enum`, `trait`, `impl`, `if`, `for`, `while`, `match`) are delimited explicitly with curly braces `{ ... }`.
- **Statement termination:** Statements are separated by newlines or optional semicolons `;`. Semicolons are only needed when placing multiple statements on a single line (`let x = 1; let y = 2`).
- **Expression-oriented blocks:** A `{ ... }` block evaluates to its final expression when not terminated by `;` or `return`.
- **Cross-newline continuation:** A binary expression automatically continues onto the next line when that line starts with `|>`, `.+`, `.-`, `.*`, `./`, `&&`, or `||` (as well as inside `(...)` or `[...]`).

```sci
let wave = sin.(2.0 * PI * 8.0 [Hz] * t)
        .+ 0.5 * cos.(2.0 * PI * 20.0 [Hz] * t)
```

:::info One Exact Whitespace Rule
The lexer records `had_whitespace_before` on every token to disambiguate **indexing** from **physical unit attachment**:
- `a[i]` (no whitespace before `[`) is indexing.
- `9.81 [m/s^2]` or `v [m]` (whitespace before `[`) attaches a physical unit.
- In type annotations, no whitespace is needed: `float[m/s^2]`.
:::

## Comments & Doc Comments

```sci
// Single-line comment

/// Documentation comment attached to the following item, struct field, or impl method.
/// Surfaced directly on hover and completions in `sciscript lsp`.

/* Multi-line block comment
   /* Block comments nest arbitrarily */
*/
```

Note that `///` (strictly three slashes, not `////`) produces a doc comment token. Doc comments are preserved whether placed before or after attributes such as `@test` or `@get(...)`.

## Identifiers & Keywords

Identifiers start with `_` or any Unicode alphabetic character (`char::is_alphabetic()`) and continue with `_` or alphanumeric characters. Greek and mathematical identifiers such as `ω_n`, `Δt`, `θ`, `ρ`, and `Ω` are first-class and optional.

```sci
let ω_n = sqrt(k / m)
let Δt  = 0.01 [s]
```

### Reserved Keywords

```text
as       assert   break    const    continue dim      else     enum
extern   false    fn       for      if       impl     in       let
match    mod*     mut      pub      return   struct   trait    true
type     unit     use      var      where*   while
```

- `self` and `Self` are contextual identifiers rather than reserved keywords.
- `mod*` and `where*` are reserved by the lexer for future use and are not currently parsed.

## Literals

| Kind | Examples | Type |
| :--- | :--- | :--- |
| Integer | `42`, `1_000_000`, `0xFF`, `0b1010_0110`, `0o755` | `int` (`i64`) |
| Float | `3.14159`, `6.674_30e-11`, `1e-9` *(dot requires a trailing digit)* | `float` (`f64`) |
| Quantity | `9.81 [m/s^2]`, `300 [K]`, `20.0 [degC]`, `4.7 [kΩ]` | `float[Dim]` |
| Boolean | `true`, `false` | `bool` |
| String | `"hello"`, `'world'`, `"x = ${x:.4f}"`, `r"raw\npath"`, `r'raw'` | `str` |
| Vector | `[1.0, 2.0, 3.0]`, `[]` (`Vec<float, 0>`) | `Vec<T, N>` |
| Matrix | `[1.0, 2.0; 3.0, 4.0]` *(semicolon separates rows)* | `Mat<T, R, C>` |
| Tuple | `()` (unit), `(a, b)` *(comma required)* | `(T1, T2)` |
| Range | `0..10` (exclusive), `0..=10` (inclusive) | `Range<int>` |
| Struct literal | `Point { x: 1.0, y: 2.0 }`, `geo.Point { x: 1.0, y: 2.0 }` | `Point` |

:::warn Single quotes & parsed-only literals
- Single quotes (`'...'`) delimit regular UTF-8 strings — **not** characters or matrix transpose (use `.T` for transpose).
- Imaginary literals (`3.0i`) and byte/C-string literals (`b"..."`, `c"..."`) are lexed, parsed, and type-checked (`complex`, `bytes`), but are not yet lowered in MIR.
:::

### String Interpolation & Format Specifiers

Both `"..."` and `'...'` support `${expr}` interpolation and standard escapes (`\n`, `\r`, `\t`, `\\`, `\"`, `\'`, `\$`, `\0`). Raw strings (`r"..."`, `r'...'`) disable escapes and interpolation.

```sci
let x = 0.7390851332
let s = "x = ${x:.6f}, err = ${abs(cos(x) - x):.2e}"
```

Float format specifiers support fixed-point (`.Nf`), scientific notation (`.Ne`), and default formatting (4 decimal places).

## Operator Precedence & Associativity

SciScript uses a Pratt expression parser. Operators are listed below from **highest** precedence (tightest binding) to **lowest**:

| Level | Operators / Forms | Associativity | Notes |
| :---: | :--- | :--- | :--- |
| 12 | `f(x)`, `f.(x)`, `a.field`, `a[i]`, `v [unit]`, `expr?`, `T { ... }` | Left | Postfix calls, broadcasts, indexing, units |
| 11 | `^`, `.^` | **Right** | Tighter than unary `-`: `-x^2` is `-(x^2)` |
| 10 | `-`, `+`, `!`, `~` | Right (prefix) | Unary operators |
| 9 | `as Type`, `in [unit]` | Left | Type casts and physical unit conversions |
| 8 | `*`, `/`, `\`, `%`, `.*`, `./` | Left | `\` is matrix left-division solve (`A \ b`) |
| 7 | `+`, `-`, `.+`, `.-` | Left | Scalar, container, and string concatenation |
| 6 | `..`, `..=` | Non-assoc | Exclusive and inclusive integer ranges |
| 5 | `\|>` | Left | Pipe (`x \|> f(a)` desugars to `f(x, a)`) |
| 4 | `==`, `!=`, `<`, `<=`, `>`, `>=`, `.==`, `.!=`, `.<`, `.<=`, `.>`, `.>=` | Left | Comparisons (dotted forms type-checked only) |
| 3 | `&&` | Left | Short-circuit logical AND |
| 2 | `\|\|` | Left | Short-circuit logical OR |
| 1 | `=`, `+=`, `-=`, `*=`, `/=`, `.+=`, `.-=`, `.*=`, `./=` | Right | Assignment and compound assignment |

:::tip Transpose & Matrix Multiplication
Matrix multiplication uses `*` (`A * B`, `A * v`), not `@` (`@` is reserved for attributes like `@test` and `@drop`). Matrix transpose uses postfix `.T` (`A.T`).
:::

## Attributes

Attributes begin with `@` and attach to declarations or extern fields:

| Attribute | Target | Purpose |
| :--- | :--- | :--- |
| `@test` | `fn name()` | Marks a zero-argument function for `sciscript test` and LSP CodeLens |
| `@link_name("sym")` | `extern "C" fn` | Overrides the linked C-ABI symbol name |
| `@drop("sym")` | `extern type` | Registers a C destructor called automatically when RC hits zero |
| `@get("sym")` | `extern type` field | Maps field read `obj.field` to a C getter function |
| `@index_get("sym")` | `extern type` field | Maps indexed read `obj.field[i]` to a C indexed getter |
