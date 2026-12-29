---
title = "Functions, Control Flow & Modules"
eyebrow = "Language Reference"
description = "Functions, named and default arguments, pipes (|>), if/while/for loops, match pattern matching, comprehensions, and auto-discovered use imports."
lead = "Clean expression-oriented control flow, ergonomic function calls with named/default parameters, and zero-config local module discovery."
---

## Functions & Call Conventions

Functions can use either a curly-brace block or the single-expression `= expr` shorthand. Parameters may specify default values and be passed positionally or by name (`param: value`):

```sci
fn square(x: float) -> float = x * x

fn stagnation_temp(t: float[K], mach: float, gamma: float = 1.4) -> float[K] {
    t * (1.0 + 0.5 * (gamma - 1.0) * mach^2)
}

fn main() {
    let t0_air = stagnation_temp(288.15 [K], 2.0)
    let t0_he  = stagnation_temp(288.15 [K], mach: 2.0, gamma: 1.66)
    print("Air: ${t0_air:.2f} K, He: ${t0_he:.2f} K")
}
```

### Mutable Parameters & Function Pointers

- Mark parameters `mut` to mutate a caller's `var` container in place:

```sci
fn reset_first(mut v: Vec<float, ?>) {
    v[0] = 0.0
}
```

- Named top-level functions can be passed as first-class C-ABI function pointers to APIs like `ode.solve(osc_rhs, ...)` or `ad.deriv(f, x)`.

## Pipe Operator (`|>`)

The left-associative pipe operator feeds the left value as the **first argument** of the right-hand call:

```sci
let result = 4.0
    |> sqrt
    |> scale(factor: 3.0)   // equivalent to scale(sqrt(4.0), factor: 3.0)
```

Notice from the [precedence table](syntax.html#operator-precedence-associativity) that `|>` binds looser than arithmetic and ranges, and tighter than comparisons and logical operators.

## Control Flow

### `if` / `else if` / `else` Expressions

`if` is an expression; branches with matching types produce a value (widening `Const` and `Dynamic` container shapes to `Dynamic` if needed):

```sci
let label = if temp in [degC] > 100.0 {
    "steam"
} else if temp in [degC] > 0.0 {
    "liquid"
} else {
    "ice"
}
```

### `while` and `for` Loops

`while` loops run while a `bool` condition holds. `for` loops iterate over integer ranges (`a..b` exclusive, `a..=b` inclusive) and support `break` and `continue`:

```sci
var acc = 0.0
for i in 1..=10 {
    if i % 2 == 0 {
        continue
    }
    acc += 1.0 / (i as float)
}
```

:::warn Current `for` iterator scope
In `v0.1`, `for` loops lower integer ranges (`a..b`, `a..=b`). To traverse a vector `v`, iterate over indices `for i in 0..v.len() { ... v[i] ... }`.
:::

### Assertions

Use `assert` with an optional failure message for invariants and `@test` functions:

```sci
assert abs(norm(u) - 1.0) < 1e-9, "vector must be normalized"
```

## Pattern Matching (`match`)

`match` is an expression supporting wildcard (`_`), identifier bindings, integer/bool/string literals, tuple destructuring, and `if` arm guards:

```sci
fn quadrant(x: int, y: int) -> str {
    match (x, y) {
        (0, 0) => "origin"
        (a, b) if a > 0 && b > 0 => "Q1"
        (a, b) if a < 0 && b > 0 => "Q2"
        _ => "other"
    }
}
```

## Comprehensions

Build vectors concisely with `for` comprehensions over ranges or vectors, with optional `if` filters and full `{ ... }` block bodies:

```sci
let squares = [for i in 0..10 { (i * i) as float }]
let evens   = [for i in 0..20 if i % 2 == 0 { i as float }]
let doubled = [for x in squares { x * 2.0 }]
let shifted = [for i in 0..5 {
    let f = i as float
    f * f + 1.0
}]
```

## Modules, Visibility & Imports (`use` / `pub`)

Every module — including `std.*` packages (except compiler-intrinsic `ad`) — is imported explicitly with `use`. Declarations default to module-private and are exported with `pub`.

```sci
use std.ode
use std.plot as plt
use std.consts.G_0
use std.consts.{G, C}
use thermo.{self, STD_PRESSURE, STD_TEMP}
```

### Automatic Local Module Discovery

When you write `use foo.bar` (any non-`std` path), the compiler automatically searches relative to the entry file (and LSP workspace root) in order:

1. `<dir>/foo/bar.sci`
2. `<dir>/foo/bar/bar.sci`
3. `<dir>/foo/bar/mod.sci`

You can also map custom package paths explicitly via `--pkg name=path.sci`. See [Packages & Native Rust FFI](packages-ffi.html) for multi-file and Rust-backed packages.
