---
title = "Types, Mutability & Memory"
eyebrow = "Language Reference"
description = "SciScript's static type system, structs, impl methods, generics, strict let/var/mut anti-aliasing rules, and deterministic reference counting."
lead = "Static types with local inference, explicit immutability guarantees, and deterministic reference counting with zero garbage-collector pauses."
---

## Primitive & Container Types

| Category | Types | Runtime Representation | Semantics |
| :--- | :--- | :--- | :--- |
| Scalars | `int`, `float`, `float[Dim]`, `bool`, `()` | `i64`, `f64`, `i8`, void | Value (copied by value) |
| Text | `str` | RC heap `SciStr` | Reference (immutable UTF-8) |
| Numeric Containers | `Vec<T, N>`, `Mat<T, R, C>` | RC heap `SciVec` / column-major `SciMat` | Reference |
| Object Vectors | `Vec<str, N>`, `Vec<MyStruct, N>`, `Vec<Vec<...>, N>` | RC heap `SciObjVec` | Reference |
| Aggregates | Tuples `(T1, T2)`, `struct` | RC heap `SciTuple` | Reference |
| FFI Handles | `extern type Name` | `RawPtr` or RC heap `SciExtern` (if `@drop`) | Opaque handle |

Type annotations are optional on `let` and `var` bindings (inferred from the initializer) and required on function parameters and return types (omitting `-> ReturnType` defaults to unit `()`).

```sci
let count: int = 42
let speed = 12.5 [m/s]        // inferred: float[m/s]
let coords = [1.0, 2.0, 3.0]  // inferred: Vec<float, 3>
let pair = (count, speed)     // inferred: (int, float[m/s])
```

### Numeric Interop, Casts & Aliases

`int` widens implicitly to dimensionless `float` in scalar contexts:

- **Mixed arithmetic & comparisons:** `int` and `float` work together directly (`5 * 1.2`, `1 + 2.5`, `2 * 9.81 [m/s^2]`, `10.0 [m] / 2`, `1 < 1.5`). Physical dimensions remain strictly checked (`5 + 1.0 [m]` is an error `E0201`).
- **True division:** `int / int` returns `float` (`5 / 2 == 2.5`). Use `(a / b) as int` when truncating integer division is desired.
- **Scalar widening:** Any `int` expression widens where a dimensionless `float` is expected (assignments, function arguments, returns, struct fields, `if`/`match` branches).
- **Container literals:** Mixed array/matrix literals (`[1, 2.5, 3]`) infer `Vec<float, N>` / `Mat<float, R, C>`, and integer literals like `[1, 2, 3]` work directly where `Vec<float, ...>` or `Mat<float, ...>` is expected. Already-typed `Vec<int>` / `Mat<int>` variables do not implicitly coerce to `Vec<float>` / `Mat<float>`.
- **Narrowing requires `as`:** Converting `float` to `int` is always explicit:

```sci
let i = 7
let f: float = i + 1          // implicit widening -> 8.0
let half = 5 / 2              // true division -> 2.5 (float)
let k = 3.9 as int            // truncates toward zero -> 3
```

Non-generic type aliases use `type`:

```sci
type State2D = Vec<float, 2>
type Time = float[s]
```

## Structs & `impl` Blocks

Structs are nominal records with optional `pub` visibility on types and fields. Methods and static constructors are defined in `impl` blocks:

```sci
pub struct Spring {
    pub k: float[N/m]
    pub c: float[N*s/m]
    pub m: float[kg]
}

impl Spring {
    pub fn new(k: float[N/m], c: float[N*s/m], m: float[kg]) -> Self {
        Spring { k: k, c: c, m: m }
    }

    pub fn natural_freq(self) -> float[s^-1] {
        sqrt(self.k / self.m)
    }

    pub fn stiffen(mut self, factor: float) {
        self.k = self.k * factor
    }
}

fn main() {
    var s = Spring.new(50.0 [N/m], 0.8 [N*s/m], 2.0 [kg])
    s.stiffen(1.5)
    print("omega_n = ${s.natural_freq():.3f} rad/s")
}
```

- Instance methods take `self` (read-only) or `mut self` (mutable receiver).
- Static associated functions omit `self` and are called as `Type.method(...)` or `mod.Type.method(...)`.

## Generics

Functions and `extern "C" fn` declarations support three generic parameter kinds:

- **Type parameters:** `<T, U>`
- **Const integer shape parameters:** `<const N: int>` (unified by exact identity at call sites)
- **Physical dimension parameters:** `<dim D>` (used inside `float[D]` to write unit-polymorphic APIs)

```sci
// From std.stats — works for any physical unit!
pub fn mean<dim D>(x: Vec<float[D], ?>) -> float[D]

// From std.linalg — enforces matching square matrix and vector length
pub fn solve<const N: int>(a: Mat<float, N, N>, b: Vec<float, N>) -> Vec<float, N>
```

Generics are type-erased in MIR rather than monomorphized, so polymorphic `<dim D>` and `<const N: int>` functions add zero code bloat.

## Strict Mutability & Anti-Aliasing (`E0206`)

SciScript separates immutable (`let`) and mutable (`var`) bindings strictly so container mutations never silently corrupt immutable data:

1. **No mutation through `let`:** Reassigning a `let` variable, mutating its fields (`s.k = ...`), or mutating its elements (`v[0] = 1.0`) is a compile-time error (`E0206`).
2. **No immutable values passed to `mut`:** Calling a `mut` parameter or `mut self` method with a `let` or `const` binding is rejected.
3. **No mutable aliasing of immutable references:** Binding a `var` directly to an immutable reference container (`Vec`, `Mat`, `struct`, or tuple containing a reference) is rejected unless you make an explicit copy:

```sci
let base = [1.0, 2.0, 3.0]

// ERROR E0206: cannot alias immutable reference `base` into mutable `var`
// var v = base

// OK: explicitly copy before mutating
var v = copy(base)
v[0] = 99.0
```

## Memory Model: Deterministic RC & Explicit Copying

SciScript uses **no garbage collector** and requires **no manual lifetime annotations**:

- Scalars (`int`, `float`, `bool`) are stack/register values.
- Heap containers (`Vec`, `Mat`, `str`, `struct`, tuples, `@drop` extern handles) carry an intrusive reference-count header (`RcHeader`) managed deterministically by the compiler's MIR RC pass (`+0 borrow / +1 owned` convention with dead-temporary move elision).
- Assignment of reference types never performs hidden deep copies. When you want an independent clone, call:
  - `copy(x)` — shallow copy of the container or struct.
  - `deepcopy(x)` — recursive deep copy with cycle/DAG memoization.

## Current Implementation Status Notes

To keep this reference completely consistent with `v0.1`:

| Feature | Status in v0.1 |
| :--- | :--- |
| `int`, `float`, `float[Dim]`, `bool`, `str`, `()`, `Vec`, `Mat`, tuples, `struct`, `impl`, `extern type` | **Fully implemented** (lex, parse, typecheck, MIR, Cranelift JIT/AOT) |
| `<dim D>`, `<const N: int>`, `<T>` on functions | **Implemented** (type-erased; shape/unit checked at call sites) |
| `complex`, `bytes` | Parsed & type-checked; MIR lowering not yet implemented |
| `enum`, `trait` | Parsed (`enum` type name registered); variant/trait checking & lowering not yet implemented |
| `Option<T>`, `Result<T, E>` | Recognized in type annotations and currently unwrap directly to `T` (`?` passes through) |
| Closures `\|x\| ...` & indirect `fn` calls | Parsed & type-checked; passing **named** functions as C-ABI callbacks (`ode.solve`) works end-to-end |
| `Tensor<T, ...>` | Resolves to dynamic 1D `Vec<T, ?>` in `v0.1` |
