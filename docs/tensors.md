---
title = "Vectors, Matrices & Broadcasting"
eyebrow = "Language Reference"
description = "Statically and dynamically shaped Vec and Mat types, compile-time bounds checks, slicing, linear algebra operators, and dotted broadcasting."
lead = "Shape-checked 1D vectors and column-major 2D matrices with compile-time bounds checking, native LU solves, and elementwise broadcasting."
---

## Static & Dynamic Shapes

SciScript tracks container dimensions in the type system using three shape kinds:

- **Static constant shape:** `Vec<float, 3>`, `Mat<float, 3, 3>`
- **Dynamic shape (`?`):** `Vec<float, ?>` (shorthand `Vec<float>`), `Mat<float, ?, ?>` (shorthand `Mat<float>`)
- **Generic const shape parameter:** `<const N: int>` (unified by exact identity at call sites)

### Directional Shape Assignability

- **Widening** from static to dynamic (`Vec<float, 3>` → `Vec<float, ?>`) is always allowed.
- **Narrowing** from dynamic to static (`Vec<float, ?>` → `Vec<float, 3>`) is rejected statically (`E0306`).
- **Binary operations** require identical static dimensions when both sides are `Const`, and perform runtime shape checks when either side is `?`.

```sci
let a = [1.0, 2.0, 3.0]             // Vec<float, 3>
let b = zeros(3)                    // Vec<float, 3> (constant length -> static!)
let t = linspace(0.0 [s], 1.0 [s], 128) // Vec<float[s], 128>
let dyn: Vec<float, ?> = a          // OK: widening static -> dynamic
```

## Construction

```sci
let v = [1.0, 2.0, 3.0]                       // 1D vector literal
let A = [1.0, 2.0; 3.0, 4.0]                  // 2x2 matrix (`;` separates rows)
let Z = zeros(4, 4)                           // Mat<float, 4, 4>
let O = ones(5)                               // Vec<float, 5>
let sq = [i * i | i in 0..6]                  // comprehension -> Vec<int, ?> (stored as SciVec)
let names = ["alpha", "beta", "gamma"]        // Vec<str, 3> (SciObjVec)
```

Jagged matrix literals (rows with mismatched column counts) are rejected at compile time.

## Indexing, Negative Indices & Slicing

Indexing is **0-based** and supports Python-style **negative indices** (`-1` is the last element). When the container has a static shape and the index is a compile-time constant, out-of-bounds indices are caught at compile time (`E0307`); dynamic accesses are bounds-checked at runtime.

```sci
let v = [10.0, 20.0, 30.0, 40.0]
let first = v[0]           // 10.0
let last  = v[-1]          // 40.0

// Vector slicing (supports .., ..=, open bounds)
let mid   = v[1..3]        // [20.0, 30.0]
let incl  = v[1..=3]       // [20.0, 30.0, 40.0]
let tail  = v[2..]         // [30.0, 40.0]
let clone = v[..]          // full slice copy
```

For matrices (`Mat<T, R, C>`), SciScript supports scalar indexing, full row extraction, full column extraction, and full matrix slicing:

```sci
let M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]  // Mat<float, 2, 3>
let cell = M[1, 2]                      // 6.0
let row0 = M[0, ..]                     // Vec<float, 3> -> [1.0, 2.0, 3.0]
let col1 = M[.., 1]                     // Vec<float, 2> -> [2.0, 5.0]
let dup  = M[.., ..]                    // Mat<float, 2, 3>
```

## Linear Algebra & Container Methods

| Operation | Signature / Meaning | Notes |
| :--- | :--- | :--- |
| `A * B` | `Mat<T, M, K> * Mat<U, K, N> -> Mat<T*U, M, N>` | Matrix-matrix product (`sciscript-linalg`) |
| `A * v` | `Mat<T, M, N> * Vec<U, N> -> Vec<T*U, M>` | Matrix-vector product |
| `A \ b` | `Mat<T, N, N> \ Vec<U, N> -> Vec<U/T, N>` | Dense LU solve with partial pivoting (requires square `A`) |
| `A.T` | `Mat<T, R, C> -> Mat<T, C, R>` | Transpose (swaps static row/col dimensions) |
| `A.shape()` | `-> (int, int)` | Returns `(rows, cols)` |
| `v.len()` | `-> int` | Number of elements in vector |
| `dot(a, b)` | `Vec<T, N>, Vec<U, N> -> T*U` | Inner product preserving physical dimensions |
| `cross(a, b)` | `Vec<T, 3>, Vec<U, 3> -> Vec<T*U, 3>` | Strictly requires static 3D vectors |
| `norm(x)` | `Vec<T, N>` or `Mat<T, R, C>` → `T` | Euclidean / Frobenius norm preserving units |
| `sum`, `min`, `max` | Reductions over `Vec<T, ?>` | Preserve physical dimensions |

## Elementwise & Broadcasted Operations

Prefix arithmetic operators or math functions with `.` to apply them elementwise across vectors and matrices:

```sci
let x = linspace(0.0, 2.0 * PI, 100)
let y = sin.(x) .+ 0.25 * cos.(3.0 * x)
let sq = y .^ 2.0
let shifted = y .+ 1.0
let scaled = y .* x
```

### Supported Broadcasted Operations (v0.1)

- **Container–Container:** `+` / `.+`, `-` / `.-`, `.*`, `./`, `==`, `!=` (including string vector concatenation `Vec<str> + Vec<str>`, `Vec<str> .+ str`, `str .+ Vec<str>`).
- **Scalar–Container:** `*` / `.*`, `/` / `./` (container on LHS), `.+` (either side), `.-` (container on LHS), `.^` (scalar exponent).
- **Broadcasted math functions (`f.(x)`):** `sin.`, `cos.`, `tan.`, `exp.`, `ln.`, `sqrt.`, `abs.`, and `log10.`.

:::warn Current v0.1 Scope Notes
- Elementwise comparisons (`.==`, `.<`, etc.) and boolean mask indexing (`v[mask]`) are type-checked but not yet lowered in MIR.
- Matrix sub-range slicing (`M[0..2, 1..3]`) is not yet lowered in MIR; use row/column extraction (`M[r, ..]`, `M[.., c]`) or element indexing.
:::
