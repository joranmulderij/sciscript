# 07 — Rust Crates & Workspace Dependencies

A curated catalog of every Rust crate used across the SciScript compiler, runtime, plotting engine, and tooling — along with rationale and alternatives considered.

---

## 1. Crate Catalog by Subsystem

### Frontend, Incremental DB & Diagnostics
| Crate | Role | Why Chosen (vs. Alternatives) |
| :--- | :--- | :--- |
| **`salsa`** | Incremental query-based compilation engine | Battle-tested in `rust-analyzer` and `ruff`; cleanly shares state between CLI, REPL, and LSP. |
| **`logos`** | High-speed DFA lexer generator | Generates table-driven Rust lexers at >1 GB/s with zero whitespace-indentation overhead. |
| **`rowan`** | Lossless Red-Green Concrete Syntax Tree | Preserves comments/whitespace for `sci fmt`, `sci doc`, and error-tolerant LSP parsing. |
| **`text-size`** | Compact 32-bit byte offsets & ranges | Minimal memory footprint across large CSTs. |
| **`lasso`** | Thread-safe string interning (`ThreadedRodeo`) | Fast `Symbol` equality and low memory usage for identifiers and unit names. |
| **`unicode-ident`** | Unicode UAX #31 identifier validation | Enables clean Greek/mathematical identifiers (`ω`, `Δt`, `θ`). |
| **`ariadne`** | Multi-span terminal diagnostic rendering | Produces Rustc-quality colored source snippets with secondary labels and hints (alternative: `miette`). |

### Type System, Units & MIR
| Crate | Role | Why Chosen (vs. Alternatives) |
| :--- | :--- | :--- |
| **`la-arena`** | Typed index-based arenas (`Arena<T>`, `Idx<T>`) | Cache-friendly, lifetime-free HIR/MIR graphs with zero `Rc`/`RefCell` cycles. |
| **`ena`** | Disjoint-set / union-find unification tables | Fast, snapshot-capable unification (used in `rustc`) for HM type, unit, and shape variables. |
| **`num-rational`** | Exact rational arithmetic (`Ratio<i16>`) | Exact fractional exponents in physical dimensions (`Hz^(-1/2)`, `m^(1/2)`). |
| **`smallvec`** | Stack-optimized inline vectors | Avoids heap allocation for tensor shapes (usually rank $\le 4$), custom dimensions, and function args. |
| **`rustc-hash`** | Fast `FxHashMap` / `FxHashSet` | 2–3&times; faster than SipHash for compiler internal IDs (non-adversarial keys). |
| **`indexmap`** | Insertion-order-preserving hash maps | Deterministic iteration order for struct fields, monomorphization, and reproducible builds. |

### Native Machine Code Generation & Linking
| Crate | Role | Why Chosen (vs. Alternatives) |
| :--- | :--- | :--- |
| **`cranelift-codegen`**, **`cranelift-frontend`**, **`cranelift-module`**, **`cranelift-jit`**, **`cranelift-object`**, **`cranelift-native`** | Fast JIT & debug AOT backend | Pure Rust, sub-100ms compile latency for `sci run` and `sci repl`, direct SSA block-param match with MIR. |
| **`inkwell`** | Safe Rust bindings to LLVM 18/19 | Unmatched loop auto-vectorization (AVX2/AVX-512/NEON), FMA contraction, and LTO for `--release` simulations. |
| **`target-lexicon`** | Target triple parsing & queries | Shared standard across Cranelift and LLVM backends. |
| **`libloading`** | Dynamic `.so`/`.dylib`/`.dll` loading | Resolves `@extern("C", lib: ...)` symbols inside Cranelift JIT mode. |
| **`cc`** | System linker & toolchain discovery | Reliable fallback when bundled `lld` is unavailable. |

### Native Runtime (`sciscript-rt`) & Scientific Libraries
| Crate | Role | Why Chosen (vs. Alternatives) |
| :--- | :--- | :--- |
| **`mimalloc`** | High-performance aligned allocator | Low fragmentation and fast multi-threaded allocations for CoW tensors. |
| **`unicode-segmentation`** | Unicode UAX #29 grapheme clusters | Powers `str.graphemes()` cleanly without a separate `char` type. |
| **`rayon`** | Work-stealing data parallelism | Powers `std.parallel` (`parallel.map`/`reduce`) and parallel AOT module codegen. |
| **`faer`** | Pure-Rust dense & sparse linear algebra | SIMD-accelerated LU, QR, Cholesky, SVD, Eigen, and sparse solvers with zero Fortran/C install friction. |
| **`blas-src`** / **`lapack-src`** | Optional native BLAS/LAPACK linking | Opt-in Apple Accelerate / OpenBLAS / MKL for HPC clusters. |
| **`rustfft`** + **`realfft`** | High-speed 1D/ND FFTs | Pure Rust with runtime AVX/NEON dispatch. |
| **`libm`** + **`statrs`** | Special math functions & distributions | Deterministic cross-platform erf, gamma, Bessel, and probability distributions. |
| **`rand`**, **`rand_pcg`**, **`rand_xoshiro`** | Deterministic PRNGs | Reproducible, splittable streams for parallel Monte Carlo simulations. |
| **`csv`**, **`arrow`**, **`parquet`**, **`hdf5-metno`**, **`serde_json`** | Scientific & tabular I/O | Zero-copy columnar interoperability with Python/Polars/MATLAB/HPC tools. |

### Plotting Engine (`sciscript-plot`)
| Crate | Role | Why Chosen (vs. Alternatives) |
| :--- | :--- | :--- |
| **`plotters`** | 2D scientific plotting primitives | Mature pure-Rust chart/axes/projection builder; avoids reinventing tick layout and rendering from scratch. |
| **`tiny-skia`** | Headless CPU 2D rasterizer | Zero-dependency high-DPI PNG/animation rendering on headless servers/clusters. |
| **`eframe`** + **`egui_plot`** | Lightweight interactive 2D viewer | Cross-platform native pan/zoom/cursor window with tiny maintenance surface compared to a custom `wgpu`/`vello` engine. |
| **`svg`** + **`printpdf`** | Vector publication export | Generates clean editable SVGs and vector PDFs directly from the scene graph. |

### Tooling, CLI, Packaging, REPL, LSP & Testing
| Crate | Role | Why Chosen |
| :--- | :--- | :--- |
| **`clap`** | CLI argument parser | Ergonomic subcommands (`run`, `build`, `check`, `test`, `repl`, `lsp`). |
| **`toml`** + **`serde`** + **`semver`** + **`pubgrub`** | Manifest & dependency solver | Deterministic `sci.toml` / `sci.lock` resolution with clear conflict diagnostics. |
| **`blake3`** | Cryptographic content hashing | Multi-GB/s incremental build artifact cache keys. |
| **`rustyline`** | Interactive REPL line editor | Syntax highlighting, history, balanced-brace multi-line editing. |
| **`zeromq`** | Jupyter kernel transport | Pure-Rust async ZeroMQ for `sci jupyter` inline SVG plotting. |
| **`tower-lsp`** + **`tokio`** | Language Server Protocol | Clean async LSP server backed directly by our `salsa` database. |
| **`insta`**, **`proptest`**, **`criterion`** | Testing & benchmarking | Snapshot tests, property-based AD/unit verification, and regression benchmarks. |

---

## 2. Sample Root Workspace `Cargo.toml`

```toml
[workspace]
resolver = "2"
members = [
    "crates/sciscript-span",
    "crates/sciscript-diag",
    "crates/sciscript-lexer",
    "crates/sciscript-syntax",
    "crates/sciscript-parser",
    "crates/sciscript-hir",
    "crates/sciscript-resolve",
    "crates/sciscript-units",
    "crates/sciscript-ty",
    "crates/sciscript-mir",
    "crates/sciscript-codegen",
    "crates/sciscript-codegen-cranelift",
    "crates/sciscript-codegen-llvm",
    "crates/sciscript-driver",
    "crates/sciscript-rt",
    "crates/sciscript-plot",
    "crates/sciscript-pkg",
    "crates/sciscript-repl",
    "crates/sciscript-lsp",
    "crates/sciscript-cli",
]

[workspace.package]
version = "0.1.0"
edition = "2024"
rust-version = "1.85"
license = "MIT OR Apache-2.0"

[workspace.dependencies]
# Core compiler infrastructure
salsa = "0.22"
logos = "0.15"
rowan = "0.16"
text-size = "1.1"
lasso = { version = "0.7", features = ["multi-threaded"] }
unicode-ident = "1.0"
ariadne = "0.5"
la-arena = "0.3"
ena = "0.14"
num-rational = "0.4"
smallvec = "1.13"
rustc-hash = "2.1"
indexmap = "2.7"
blake3 = "1.6"

# Code generation
cranelift-codegen = "0.116"
cranelift-frontend = "0.116"
cranelift-module = "0.116"
cranelift-jit = "0.116"
cranelift-object = "0.116"
cranelift-native = "0.116"
inkwell = { version = "0.5", features = ["llvm18-0"] }
target-lexicon = "0.13"
libloading = "0.8"
cc = "1.2"

# Native runtime & scientific computing
mimalloc = { version = "0.1", default-features = false }
unicode-segmentation = "1.12"
rayon = "1.10"
faer = "0.21"
rustfft = "6.2"
realfft = "3.4"
libm = "0.2"
statrs = "0.18"
rand = "0.9"
rand_pcg = "0.9"
rand_xoshiro = "0.7"
csv = "1.3"
arrow = "54"
parquet = "54"
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"

# Plotting
plotters = "0.3"
tiny-skia = "0.11"
eframe = "0.31"
egui_plot = "0.31"
svg = "0.18"
printpdf = "0.8"

# Tooling, Packaging, REPL, LSP
clap = { version = "4.5", features = ["derive"] }
toml = "0.8"
semver = "1.0"
pubgrub = "0.3"
rustyline = "15"
zeromq = "0.4"
tower-lsp = "0.20"
tokio = { version = "1.43", features = ["full"] }

# Testing & Benchmarking
insta = "1.42"
proptest = "1.6"
criterion = "0.5"
```
