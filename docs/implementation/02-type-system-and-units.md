# 02 — HIR, Name Resolution, Type System & Unit/Shape Solver

This stage lowers the lossless CST into a concise, typed High-level IR (HIR), resolves all symbols and modules, performs full static type inference, verifies every physical dimension and static tensor shape, and resolves trait implementations.

---

## 1. HIR Lowering & Desugaring (`sciscript-hir`)

The CST is lowered into arena-allocated (`la-arena`) HIR trees per module, eliminating syntactic sugar before type checking:

| Surface Syntax | Lowered HIR Form |
| :--- | :--- |
| `x \|> f(a, b)` | `f(x, a, b)` (or placeholder substitution for `_`) |
| `a .+ b .* c` | `BroadcastExpr(Add, a, BroadcastExpr(Mul, b, c))` (tagged for MIR fusion) |
| `[f(x) \| x in iter, p(x)]` | Pre-sized vector builder loop with filter |
| `expr?` | `match expr { Ok(v) => v, Err(e) => return Err(e) }` |

---

## 2. Name Resolution & Module Graph (`sciscript-resolve`)

- Builds a directed module graph from `sci.toml` + `mod` / `use` statements (detecting cyclic module definitions cleanly).
- Maintains **three separate lexical namespaces** (just like Rust, preventing collisions):
  1. **Value namespace**: variables, functions, parameters, enum constructors, constants.
  2. **Type & Trait namespace**: structs, enums, traits, type aliases, generic type parameters.
  3. **Unit & Dimension namespace**: SI base units, SI prefixes, derived units (`N`, `Pa`, `J`, `Ω`), custom `unit` and `dim` declarations.
- Supports hygiene for compiler-generated `@derive` items and attribute expansions.

---

## 3. Compile-Time Physical Unit & Dimension Solver (`sciscript-units`)

### Internal Representation
Every physical dimension is represented as a **canonical sparse/fixed rational exponent vector** using `num-rational::Ratio<i16>`:

```rust
/// Canonical physical dimension vector.
/// Base exponents: [L (m), M (kg), T (s), I (A), Θ (K), N (mol), J (cd), Angle (rad)]
/// Plus optional user-defined base dimensions (e.g., Currency, Bit, Pixel).
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct Dimension {
    pub si: [Ratio<i16>; 8],
    pub custom: SmallVec<[(CustomDimId, Ratio<i16>); 2]>,
}

/// Affine offset metadata (for degC, degF vs K).
#[derive(Clone, Copy, Eq, PartialEq, Hash, Debug)]
pub enum ScaleKind {
    Linear { factor: f64 },                  // e.g., km -> 1000.0 * m
    Affine { factor: f64, offset: f64 },     // e.g., degC -> 1.0 * K + 273.15
}
```

### Dimension Unification (Abelian Group Solver)
Because physical dimensions form a **free abelian group** under multiplication ($\mathbb{Q}^k$ under vector addition), dimension inference is completely decidable and integrates cleanly into Hindley-Milner unification!

- A dimension term is either a concrete `Dimension`, a dimension variable `DimVar(id)`, or a linear combination $\sum_i c_i d_i$ ($c_i \in \mathbb{Q}$).
- Adding/subtracting `T[D1]` and `T[D2]` emits the constraint $D_1 - D_2 = \mathbf{0}$.
- Multiplying `T[D1] * T[D2]` produces $D_1 + D_2$.
- Taking `sqrt(T[D])` or `x ^ (p/q)` scales the exponent vector by $p/q$.
- **Gaussian Elimination over $\mathbb{Q}$**: When polymorphic dimension variables (`dim D`) appear in constraints (e.g., `D^2 = [m^2/s^2]`), a tiny rational linear solver solves for `D = [m/s]` uniquely or reports an under-constrained / contradictory dimension error.
- **Human-Friendly Unit Pretty-Printer**: When displaying types in errors or LSP hover tooltips, a lookup table matches canonical exponent vectors against common derived SI units (`[kg*m/s^2]` prints as `[N]`, `[kg/(m*s^2)]` prints as `[Pa]`, `[kg*m^2/s^2]` prints as `[J]`).

---

## 4. Static Type Inference & Const-Shape Checker (`sciscript-ty`)

### Core Type Representation
```rust
pub enum PrimTy {
    Int,                                     // 64-bit signed (i64)
    Float,                                   // 64-bit IEEE-754 (f64)
    Complex,                                 // 64-bit complex pair (re, im)
    Bool,
    Str,                                     // UTF-8 SSO/CoW string (no `char` type)
    Bytes,                                   // Packed raw byte buffer
    Ffi(FfiPrim),                            // Isolated std.ffi exact C widths (c_int, c_float, u8, c_size, ...)
}

pub enum Ty {
    Primitive(PrimTy),
    Quantity(Box<Ty>, DimTerm),              // e.g. float[m/s^2]
    Tensor { elem: Box<Ty>, shape: SmallVec<[ShapeDim; 4]> },
    Tuple(Vec<Ty>),
    Struct(StructId, Vec<GenericArg>),
    Enum(EnumId, Vec<GenericArg>),
    Fn { params: Vec<Ty>, ret: Box<Ty> },
    Infer(InferVar),                         // Unification variable (ena)
    Param(GenericParamId),
    Error,                                   // Poison type to prevent cascading errors
}

pub enum ShapeDim {
    Const(usize),                            // Known statically: e.g. 3
    Param(ConstParamId),                     // Generic const: e.g. N (exact identity only, no arithmetic!)
    Dynamic,                                 // Runtime `?`
    Infer(ShapeInferVar),                    // Inferred within function body
}
```

> **Design constraint (No Dependent Shape Arithmetic):** `ShapeDim` intentionally forbids arithmetic expressions like `N - 1` or `2 * N` in types. Unifying shapes is strictly exact equality (`Const(3) == Const(3)`, `Param(N) == Param(N)`), with operations whose result length is computed (e.g., slicing `v[1..n]`, `diff(v)`) returning `ShapeDim::Dynamic` (`?`). This keeps shape checking fast, decidable, and free of SMT/dependent-type complexity.

### Bidirectional Hindley-Milner Inference
- Uses **`ena`** (`InPlaceUnificationTable`) for fast union-find unification of `InferVar`s, `DimVar`s, and `ShapeInferVar`s.
- **Bidirectional propagation** (`check_expr(expr, expected_ty)` vs `infer_expr(expr)`) resolves numeric literal types (`2 * x` adopts `float` when `x: float`), closure parameter types (`ode.solve(..., |t, y| ...)`), and generic return types without requiring redundant annotations.
- **Trait Resolution**:
  - Uses a clean chalk-inspired / Rust-style trait solver supporting associated types (`type Scalar`), blanket impls (`impl<T: Float, dim D> Numeric for T[D]`), and operator overloading traits (`Add`, `Mul`, `MatMul`, `LinearSolve`).
  - Orphan rules guarantee global coherence across packages.
- **Static `einsum` Validation**:
  - When encountering `linalg.einsum("ijkl,kl->ij", a, b)`, the type checker parses the compile-time string literal, verifies that the rank of `a` is 4 and `b` is 2, unifies `a.shape[2] == b.shape[0]` and `a.shape[3] == b.shape[1]`, multiplies element physical dimensions (`dim(a) * dim(b)`), and infers the output type `Tensor<Elem[D_a * D_b], [a.shape[0], a.shape[1]]>`.
- **Monomorphization Collection**:
  - After type checking succeeds, a reachability walk starting from `main` (or `@extern("C")` exports) collects every concrete `(FnId, SubstList)` instantiation needed for MIR lowering — eliminating all generics, dimension parameters, and trait dispatch from runtime execution.
