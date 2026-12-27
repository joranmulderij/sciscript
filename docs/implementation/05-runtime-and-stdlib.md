# 05 — Native Runtime (`sciscript-rt`) & Scientific Standard Library

Compiled SciScript code links against **`sciscript-rt`**, a lightweight, high-performance Rust runtime exposing stable `extern "C"` entry points. High-level typed wrappers in `stdlib/*.sci` provide the unit-checked, shape-checked user API on top of these native primitives.

---

## 1. Memory Allocator & CoW Tensor Runtime

- **SIMD-Aligned Allocator**: Uses **`mimalloc`** (or 64-byte aligned `std::alloc::Layout`) so every dense tensor buffer starts on a cache-line / AVX-512 boundary.
- **Tensor Buffer Header**:
```rust
#[repr(C, align(64))]
pub struct TensorBufferHeader {
    pub refcount: AtomicUsize,   // 1 => uniquely owned (CoW mutates in-place!)
    pub len_elems: usize,
    pub elem_size: usize,
    pub elem_align: usize,
    // Followed immediately in memory by aligned payload bytes
}
```
- **Zero-Copy Views & Slicing**: `TensorView` holds a pointer to the shared `TensorBufferHeader`, an offset data pointer, and small-vec `shape`/`strides`. Transposing (`A.T`) or slicing (`M[0..2, 1..4]`) only increments `refcount` and updates strides — never copying memory unless mutated while `refcount > 1`.
- **Small String Optimization (`SciStr`) & `bytes`**:
  - Because SciScript has a single `str` type (no `char`), `SciStr` uses a 24-byte tagged representation (similar to Rust's `compact_str` / `ecow`): any UTF-8 string $\le 23$ bytes — including single characters, Unicode graphemes, unit labels, and axis titles — is stored inline on the stack with **zero heap allocation**. Longer strings share an immutable CoW UTF-8 buffer with zero-copy slicing.
  - `bytes` uses a CoW packed `u8` buffer for binary file streams and image data, returning elements as signed 64-bit `int` (`0..255`).
  - Unicode grapheme segmentation (`str.graphemes()`) and case/digit classification are backed by **`unicode-segmentation`**.
- **Parallelism (`std.parallel`)**: `sci_rt_parallel_map` / `sci_rt_parallel_reduce` dispatch work-stealing chunks onto a global **`rayon`** thread pool, keeping thread-local arenas for zero-contention scratch memory. Because closures capture by CoW value semantics, no compiler alias-analysis pass is needed to prevent data races.

---

## 2. Linear Algebra (`std.linalg`)

SciScript supports **pluggable linear algebra backends** selectable in `sci.toml`:

1. **Default — Pure Rust (`faer`)**:
   - **`faer`** delivers competitive-with-OpenBLAS SIMD performance (AVX2/AVX-512/NEON) in 100% pure Rust with **zero Fortran/C build headaches** — `sci` works out of the box on macOS, Linux, and Windows.
   - Provides LU, QR, Cholesky, SVD, symmetric/general eigendecomposition, matrix exponential, and sparse CSR/CSC solvers (`faer::sparse` + Krylov iterative solvers CG/BiCGSTAB/GMRES).
2. **Optional Native System BLAS/LAPACK**:
   - Via `blas-src` / `lapack-src` feature flags: Apple Accelerate on macOS, OpenBLAS, or Intel MKL for cluster/HPC deployments.
3. **Small Fixed-Size Matrices**:
   - Matrices $\le 4 \times 4$ are lowered directly in MIR to inline register arithmetic (no runtime call at all!).

---

## 3. Numerical Solvers, Signal Processing & Statistics

| Stdlib Module | Runtime Implementation & Rust Crates |
| :--- | :--- |
| **`std.math` (Special)** | **`libm`** + **`statrs`** / **`special`** (erf, gamma, Bessel $J/Y/I/K$, Legendre polynomials). |
| **`std.ode` / `std.integrate`** | Custom Rust solver suite in `sciscript-rt::ode`: Dormand-Prince (`RK45`), Hairer `DOP853`, variable-order `BDF` (1–5), `Radau IIA`, symplectic `Verlet`, and event root-finding via Brent's method. Uses the compiler-generated AD Jacobian + `faer` LU factorization for stiff implicit Newton iterations! Adaptive Gauss-Kronrod (`quad`) for quadrature. |
| **`std.optimize`** | Custom / **`argmin`**-powered implementations of L-BFGS-B, Levenberg-Marquardt (`least_squares`), Trust-Region Newton, Nelder-Mead, and Brent root-finding. Callbacks directly invoke compiled SciScript objective + AD gradient function pointers with zero FFI overhead. |
| **`std.signal` & `std.control`** | **`rustfft`** + **`realfft`** for 1D/ND complex & real FFTs; custom SOS biquad IIR (`butter`, `cheby1`, `filtfilt`) and Welch PSD; Riccati/CARE solver via `faer` Schur decomposition for `control.lqr`. |
| **`std.stats`** | **`rand`**, **`rand_pcg`** (`Pcg64Mcg`), **`rand_xoshiro`** (splittable deterministic RNG streams for parallel Monte Carlo), and **`statrs`** for probability distributions (Normal, Student-t, Weibull, Gamma, Beta, Poisson, etc.). |
| **`std.data` / `std.io`** | **`csv`** (fast streaming parser), **`arrow`** + **`parquet`** (columnar binary tables matching SciScript's SoA `Table<T>` layout!), **`hdf5-metno`** (HDF5 scientific arrays), **`serde`** + **`serde_json`**. |

---

## 4. Visualization Subsystem (`sciscript-plot` -> `std.plot`)

The plotting engine is built as a pragmatic, standalone Rust crate **`sciscript-plot`** separating a declarative **Scene Graph** from off-the-shelf render backends (avoiding the multi-year cost of writing a custom GPU text/shader engine from scratch):

```mermaid
flowchart LR
    API["std.plot (.sci)\nFigure / Axes / Series"] --> SG["Plot Scene Graph\n(Layout, Tick Solver, Colormaps, Units)"]
    SG --> INTERACTIVE["Interactive Window\n(eframe + egui_plot / HTML Canvas)"]
    SG --> RASTER["Headless PNG / GIF\n(plotters + tiny-skia)"]
    SG --> VECTOR["Publication Vector\n(SVG / printpdf / TikZ-PGFPlots)"]
```

### Core Plotting Architecture
1. **Declarative Scene Graph**:
   - `std.plot` calls build a serializable Rust `FigureSpec` (axes limits, log/linear transforms, nice-tick solver, legend placement, color palettes, colormap LUTs for Viridis/Plasma/Inferno/Cividis).
   - Contour lines (`ax.contour`) use a compact pure-Rust **Marching Squares** kernel; `ax.streamplot` uses RK4 streamline integration over the velocity grid.
2. **Headless Static & Publication Backends (`plotters` + `tiny-skia` + `svg` + `printpdf`)**:
   - **SVG**: Clean, minimal, editable XML emitted directly via `plotters` / `svg`.
   - **PNG**: High-DPI headless rasterization via **`tiny-skia`** / `plotters-bitmap` (zero GPU/display required — works seamlessly on headless Linux HPC clusters).
   - **PDF**: Native vector PDF via **`printpdf`** / `svg2pdf`.
   - **LaTeX (`TikZ` / `PGFPlots`)**: Emits standalone `.tex` `axis` environments for direct `\input{}` in academic papers.
   - **Animations**: Streams rasterized RGBA frames to GIF (`gif` crate) or MP4 (piped to `ffmpeg`).
3. **Lightweight Interactive & 3D Backends**:
   - **Interactive 2D (`eframe` + `egui_plot`)**: Opening `fig.show()` launches a fast, cross-platform native window with smooth pan, scroll-zoom, legend toggling, and live coordinate/unit cursor readouts — with minimal maintenance overhead.
   - **Interactive 3D & Web Export (`fig.save("plot.html")`)**: Serializes the `FigureSpec` into a self-contained HTML viewer (with built-in orbitable WebGL/Canvas 3D surfaces and trajectories), which also integrates cleanly into Jupyter notebooks and the VS Code Webview plot pane.
