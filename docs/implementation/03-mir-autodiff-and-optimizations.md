# 03 — MIR, Automatic Differentiation, Loop Fusion & CoW Memory Model

After type checking and monomorphization, typed HIR is lowered to **SciScript MIR** (`sciscript-mir`) — a typed, SSA-form Control-Flow Graph (CFG) where all high-level scientific abstractions are systematically transformed into fast low-level scalar and array loops.

---

## 1. MIR Design

Each monomorphized function is represented as a CFG of `BasicBlock`s with SSA `ValueId`s (using block parameters rather than explicit $\phi$-nodes, matching Cranelift and MLIR ergonomics):

```rust
pub struct MirFunction {
    pub id: InstanceId,
    pub params: Vec<(ValueId, MirTy)>,
    pub ret_ty: MirTy,
    pub blocks: IndexVec<BlockId, BasicBlock>,
    pub locals: IndexVec<LocalId, LocalDecl>,
}
```

Key MIR instructions include:
- Scalar arithmetic (`Add`, `Sub`, `Mul`, `Div`, `Pow`, `Fma`), math intrinsics (`Sin`, `Cos`, `Exp`, `Sqrt`)
- Tensor primitives (`TensorAlloc`, `TensorLoad`, `TensorStore`, `TensorSlice`, `BroadcastMap`, `MatMul`, `LinearSolve`)
- Memory / CoW operations (`RcInc`, `RcDec`, `CowEnsureUnique`)
- Autodiff markers (`AdDeriv`, `AdGrad`, `AdJvp`, `AdVjp`) before AD lowering

---

## 2. MIR Optimization & Transformation Pipeline

Passes execute in a strict, composable order:

```mermaid
flowchart LR
    A["HIR -> MIR Lowering"] --> B["1. Physical Unit Erasure"]
    B --> C["2. Autodiff Lowering\n(Forward Dual & Vectorized Duals)"]
    C --> D["3. Broadcast & Tensor Loop Fusion"]
    D --> E["4. Escape Analysis &\nStack Promotion"]
    E --> F["5. Perceus CoW RC\nInsertion & Elision"]
    F --> G["6. Scalar Opts\n(Inlining, LICM, CSE, DCE)"]
    G --> H["Backend Codegen\n(Cranelift / LLVM)"]
```

### Pass 1: Physical Unit Erasure
- Every `MirTy::Quantity(inner, _dim)` is stripped down to `inner` (e.g., `float[kg*m/s^2]` -> raw IEEE-754 `f64`).
- Unit literal scales (`5.0 [km]` -> `5000.0`) and affine conversions (`20.0 [degC]` -> `293.15`, `T in [degC]` -> `T - 273.15`) are lowered to constant-folded scalar multiply/add instructions.
- **Result:** Zero runtime memory or CPU cost for physical units.

### Pass 2: Compiler-Native Automatic Differentiation (`sciscript-mir::autodiff`)
Running AD on typed SSA MIR (rather than runtime operator overloading or AST macros) gives us exact derivatives through arbitrary `if`/`else`, `for`, `while`, structs, and tensor loops, and lets LLVM vectorize the differentiated code.

#### Core v1: Forward-Mode & Vectorized Forward-Mode AD (Dual Numbers)
For `ad.deriv(f, x)`, `ad.jvp(f, x, v)`, `ad.jacobian(f, x)`, and `ad.grad(f, x)` (for typical engineering dimensions $N \le 32$):
- Clones the monomorphized MIR of `f` into `f_jvp` (or `f_jvp_vec<K>` for $K$-wide SIMD dual chunks, e.g., $K = 4$ on AVX2).
- Runs **Activity Analysis** (dataflow pass) to identify which SSA values depend on the differentiated input; inactive variables stay plain `f64` (saving work).
- Each active `f64` value $u$ is paired with its tangent $\dot{u}$ (or tangent vector $[\dot{u}_0, \dots, \dot{u}_{K-1}]$), and every primitive instruction emits its tangent rule (e.g., `Mul(u, v)` -> `(u*v, u*dv + du*v)`, `Sin(u)` -> `(sin(u), cos(u)*du)`).
- Respects `@custom_jvp` overrides immediately without descending into the target body.
- **Advantages for v1:** Requires **zero tape memory**, handles arbitrary dynamic loops (`while`) and branches seamlessly, computes 3–32 parameter gradients in just a few SIMD passes, and delivers exact analytical Jacobians for stiff ODE solvers (`BDF`, `Radau`).

#### Phase 2 Extension: Reverse-Mode AD (Source-to-Source Adjoint Generation)
For high-dimensional scalar objectives ($N \gg 100$ parameters, e.g., topology optimization or large surrogate models), a future Phase 2 pass adds reverse-mode AD (`ad.vjp` / `@custom_vjp`):
- Generates a paired primal forward pass + reverse pullback pass using a compact arena tape (`sciscript_rt::AdTape`) for nonlinear intermediates.
- Differentiates dense linear algebra (`MatMul`) directly at the BLAS level ($\bar{A} += \bar{C} B^T$, $\bar{B} += A^T \bar{C}$) and initially targets pure functions with statically bounded loops before adding checkpointing for dynamic loops.

### Pass 3: Broadcast & Stencil Loop Fusion
Chains of elementwise operations like:
```sci
let y = sin.(omega * t) .* exp.(-gamma * t) .+ offset
```
arrive in MIR as a DAG of `BroadcastMap` nodes. The fusion pass:
1. Identifies producer-consumer `BroadcastMap` chains whose intermediate results have a single consumer.
2. Merges them into a **single loop nest** (or tiled 2D loop for matrices/stencils) allocating only the final output tensor `y`.
3. Eliminates bounds checks inside the fused loop by hoisting a single upfront shape assertion before the loop header, enabling LLVM to emit full-width AVX2/AVX-512/NEON vector instructions.

### Pass 4 & 5: Value Semantics via CoW + Perceus-Style Reference Counting
SciScript gives users clean value semantics without garbage collection or manual lifetimes:
1. **Stack Promotion (Escape Analysis)**: Small fixed-size vectors/matrices (`Vec<float, 3>`, `Mat<float, 4, 4>`) and non-escaping temporary buffers are allocated directly on the stack (`alloca`), never touching the heap or refcounts. Short `str` values ($\le 23$ bytes) stay inline on the stack via Small String Optimization (SSO).
2. **Perceus Precise Reference Counting**:
   - Inserts `RcInc` on value duplication and `RcDec` at the *exact last use* of a heap tensor (not waiting until scope exit!).
   - Because `RcDec` happens before the next mutation, an expression like `a = a .+ 1.0` sees `refcount == 1` and **reuses `a`'s buffer in place** instead of allocating a fresh array!
3. **Copy-on-Write (`CowEnsureUnique`)**:
   - Before any indexed write (`a[i] = v`), MIR inserts `CowEnsureUnique(a)`.
   - If `a` is provably uniquely owned by static dataflow analysis (the common case inside loops), the check is statically eliminated.
   - Otherwise, at runtime `if rc > 1 { clone_buffer() }` triggers a single cheap branch hoisted outside inner loops via Loop-Invariant Code Motion (LICM).
