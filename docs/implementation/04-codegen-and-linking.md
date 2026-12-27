# 04 — Native Code Generation, ABI & Linking

SciScript compiles MIR directly to native machine code using a **dual-backend architecture** abstracted behind a clean trait in `sciscript-codegen`.

---

## 1. Backend Abstraction (`sciscript-codegen`)

Both backends consume the exact same optimized, monomorphized MIR and shared type layout engine (`LayoutOf`):

```rust
pub trait CodegenBackend {
    type Module;
    type CompiledArtifact;

    fn new(target: TargetTriple, opt_level: OptLevel) -> Self;
    fn declare_function(&mut self, sig: &AbiSignature, name: &str) -> FuncHandle;
    fn compile_function(&mut self, handle: FuncHandle, mir: &MirFunction) -> Result<(), CodegenError>;
    fn finish(self) -> Result<Self::CompiledArtifact, CodegenError>;
}
```

### Why Two Backends?

| Dimension | Cranelift (`sciscript-codegen-cranelift`) | LLVM (`sciscript-codegen-llvm`) |
| :--- | :--- | :--- |
| **Primary Role** | `sci run`, `sci repl`, Jupyter kernel, debug builds | `sci build --release`, HPC sweeps, `--cdylib` |
| **Compile Speed** | Extremely fast (10–80 ms typical script) | Slower (0.5–3s), runs full optimization pipeline |
| **Execution Mode** | In-memory JIT (`cranelift-jit`) or `.o` (`cranelift-object`) | Native `.o` / `.a` / binary via `inkwell` (LLVM 18/19) |
| **Math Optimization** | Fast register allocation, basic SIMD | Full auto-vectorization (AVX2/AVX-512/NEON), loop unrolling, FMA, polyhedral/LICM, LTO |
| **Binary Footprint** | Tiny pure-Rust dependency, zero C++ toolchain needed | Links against LLVM static/dynamic libs (optional feature flag for minimal builds) |

---

## 2. Cranelift Backend (`sciscript-codegen-cranelift`)

Crates: `cranelift-codegen`, `cranelift-frontend`, `cranelift-module`, `cranelift-jit`, `cranelift-object`, `cranelift-native`.

- **Direct SSA Mapping**: SciScript MIR basic blocks with block parameters map 1:1 to Cranelift's `FunctionBuilder` blocks (`append_block_param`), making lowering straightforward and bug-resistant.
- **In-Process JIT Execution (`sci run` / `sci repl`)**:
  - Registers all `sciscript-rt` C-ABI symbols (`sci_tensor_alloc`, `sci_linalg_gemm`, `sci_ode_solve`, `sci_plot_show`, etc.) in `JITBuilder::symbol(...)`.
  - Finalizes definitions into executable memory pages (`module.finalize_definitions()`) and casts the `main` symbol to `extern "C" fn() -> i32`.
  - In REPL mode, each submitted cell compiles as a small JIT function taking a pointer to the persistent `ReplState` struct holding top-level bindings.
- **FFI in JIT Mode**: `@extern("C", lib: "CoolProp")` dynamically opens shared libraries via `libloading` and injects resolved symbol addresses into the JIT symbol table.

---

## 3. LLVM Backend (`sciscript-codegen-llvm`)

Crates: `inkwell` (idiomatic safe Rust wrapper around LLVM C API).

- **SIMD & Auto-Vectorization**:
  - Dense loops over `Tensor` buffers emit LLVM `noalias` metadata on distinct buffers (proven via CoW uniqueness checks!) and `llvm.loop.vectorize.enable` metadata on `@simd` loops.
  - Small fixed-size vectors (`Vec<float, 4>`) map directly to LLVM `<4 x double>` vector types so dot products, cross products, and 3D transforms compile straight to SSE/AVX/NEON vector instructions.
- **Fast-Math Control (`@fast_math`)**:
  - By default, SciScript preserves strict IEEE-754 reproducibility (critical for validating scientific simulations).
  - Functions or blocks annotated `@fast_math` set LLVM fast-math flags (`reassoc`, `contract`, `nsz`, `arcp`) to unlock fused multiply-add (FMA) and SIMD reduction vectorization.
- **Math Intrinsics**: Scalar `sin`, `cos`, `exp`, `sqrt`, `fma` lower to LLVM intrinsics (`llvm.sqrt.f64`, `llvm.fmuladd.f64`) and optionally link against vectorized math libraries (SLEEF / Apple Accelerate vForce) for vectorized array loops.
- **Parallelism (`std.parallel`)**:
  - Rather than adding a compiler data-race verifier for imperative `@parallel for` loops, parallelism is exposed cleanly via `std.parallel` (`parallel.map`, `parallel.reduce`). Because SciScript closures capture outer data by CoW value semantics (read-only shared atomic refcount), data-race freedom is guaranteed automatically; `parallel.map` passes `(start, end, env_ptr, closure_fn_ptr)` directly to `sci_rt_parallel_map` backed by Rayon.

---

## 4. Data Layout & C-ABI Interoperability

Deterministic memory layouts ensure zero-overhead interop with C, Fortran, BLAS, and Rust:

| SciScript Type | Native ABI Representation |
| :--- | :--- |
| `int` | 64-bit signed integer (`i64`, align 8) |
| `float`, `float[D]` | IEEE-754 `double` (`f64`, 8 bytes, align 8) |
| `complex`, `complex[D]` | `#[repr(C)] struct { re: f64, im: f64 }` (matches C99 `double _Complex`) |
| `str` | 24-byte `SciStr` (inline SSO up to 23 UTF-8 bytes; otherwise CoW heap slice `{ ptr, len, header }`) |
| `bytes` | CoW byte-buffer handle `{ buf: *mut BytesHeader, ptr: *mut u8, len: usize }` |
| `std.ffi` (`ffi.c_int`, `ffi.c_float`, `ffi.u8`, ...) | Exact platform C ABI scalar/pointer types (`i32`, `f32`, `u8`, `usize`, `*const c_char`, ...) |
| `Vec<float, 3>` | Stack `[f64; 3]` (24 bytes) |
| `Mat<float, R, C>` (small, $R \cdot C \le 16$) | Stack `[f64; R * C]` column-major |
| `Tensor<T, Dynamic>` | Fat handle `TensorHandle { buf: *mut TensorHeader, data: *mut T, shape_ptr, stride_ptr, rank }` |
| `struct Foo` | Field-reordered by alignment internally; `#[repr(C)]` when marked `@repr("C")` |
| `enum Bar` | Tagged union (`tag: u8/u16` + max-variant payload; niche-optimized for `Option<&T>`) |

---

## 5. Linking & Artifact Emission

For `sci build` (AOT mode):
1. Codegen emits native object files (`.o`) per compilation unit in parallel using `rayon`.
2. **Linking**: Invokes bundled `lld` (or falls back to the platform linker via `cc` crate discovery), linking:
   - Compiled user `.o` files
   - Prebuilt `libsciscript_rt.a`
   - Selected BLAS/LAPACK backend (pure-Rust `faer` requires **zero** external system libraries; OpenBLAS / Accelerate / MKL linked when configured in `sci.toml`)
   - Any `@extern("C", lib: ...)` libraries
3. **`--cdylib` Header Generation**: When exporting `@extern("C") pub fn` items as a shared library (`.so`/`.dylib`/`.dll`), `sciscript-codegen` simultaneously emits a clean C header (`<pkg>.h`) describing the exported function signatures and `@repr("C")` structs.
