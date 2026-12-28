---
title = "Builtins & Standard Library"
eyebrow = "Scientific Computing"
description = "Complete reference for global prelude builtins and all std.* modules: std.consts, std.linalg, std.ode, std.plot, std.signal, std.stats, std.rng, and std.ad."
lead = "Every global builtin and embedded `std.*` module shipped in SciScript v0.1, with exact signatures."
---

## Global Prelude (No Import Needed)

Core mathematical functions, vector/matrix constructors, I/O, and memory utilities are always available without `use`:

### Constants & I/O

| Symbol | Type / Signature | Description |
| :--- | :--- | :--- |
| `PI`, `TAU`, `E` | `float` | π, 2π, Euler's number e |
| `print(...)`, `println(...)` | Variadic | Prints formatted values with trailing newline |
| `copy(x)` / `deepcopy(x)` | Generic | Shallow copy / cycle-safe recursive deep copy |

### Scalar Math (19 Functions)

`abs`, `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `ln`, `log10`, `log2`, `floor`, `ceil`, `round`.

- `abs` preserves physical units (`float[D] -> float[D]`).
- `sqrt` halves physical dimension exponents (`float[m^2/s^2] -> float[m/s]`).
- Trigonometric, hyperbolic, exponential, and logarithmic functions require dimensionless `float`.
- Eight of these also support dotted broadcasting: `sin.`, `cos.`, `tan.`, `exp.`, `ln.`, `sqrt.`, `abs.`, `log10.`.

### Vectors, Matrices & Member Builtins

| Function / Member | Description |
| :--- | :--- |
| `zeros(n)`, `zeros(r, c)` | Zero-initialized `Vec` or `Mat` (static shape when args are constant ints) |
| `ones(n)`, `ones(r, c)` | One-initialized `Vec` or `Mat` |
| `linspace(start, stop, n)` | `n` evenly spaced samples preserving physical units (`Vec<float[D], N>`) |
| `dot(a, b)` | Dot product of matching vectors, multiplying their dimensions |
| `cross(a, b)` | 3D cross product (requires static `Vec<_, 3>`) |
| `norm(x)` | Euclidean norm of a `Vec` or Frobenius norm of a `Mat` |
| `sum(v)`, `min(v)`, `max(v)` | Vector reductions preserving physical dimensions |
| `v.len()`, `s.len()` | Length of a `Vec` or `str` |
| `A.shape()`, `A.T` | Matrix `(rows, cols)` tuple and transpose |

---

## `std.consts` — Physical Constants

Pure-SciScript module exporting 8 exact SI constants with compile-time units:

| Constant | Type | Value |
| :--- | :--- | :--- |
| `consts.G` | `float[m^3 * kg^-1 * s^-2]` | `6.67430e-11` (Newtonian gravity) |
| `consts.C` | `float[m/s]` | `299792458.0` (Speed of light) |
| `consts.G_0` | `float[m/s^2]` | `9.80665` (Standard gravity) |
| `consts.H` | `float[J*s]` | `6.62607015e-34` (Planck constant) |
| `consts.HBAR` | `float[J*s]` | `1.054571817e-34` (Reduced Planck constant) |
| `consts.K_B` | `float[J/K]` | `1.380649e-23` (Boltzmann constant) |
| `consts.R_GAS` | `float[J * mol^-1 * K^-1]` | `8.314462618` (Molar gas constant) |
| `consts.E_CHARGE` | `float[A*s]` | `1.602176634e-19` (Elementary charge) |

---

## `std.linalg` — Dense Linear Algebra

Backed by pure-Rust `sciscript-linalg` (Gaussian elimination / LU with partial pivoting):

```sci
use std.linalg

pub fn solve<const N: int>(a: Mat<float, N, N>, b: Vec<float, N>) -> Vec<float, N>
```

Matrix multiplication (`*`), matrix-vector multiplication (`A * v`), transpose (`.T`), `dot`, `norm`, and the dimension-preserving left-division operator (`A \ b`) are built directly into the language and backed by the same `sciscript-linalg` kernels.

---

## `std.ode` — Adaptive ODE Solvers

Backed by pure-Rust `sciscript-ode` (Dormand-Prince RK45):

```sci
use std.ode

pub fn solve<const N: int>(
    rhs: fn(float[s], Vec<float, N>) -> Vec<float, N>,
    y0: Vec<float, N>,
    t_span: (float[s], float[s]),
    rtol: float = 1e-8,
    atol: float = 1e-10
) -> OdeSolution
```

See [Autodiff & ODE Solvers](autodiff.html) for full `OdeSolution` fields (`sol.t`, `sol.y[i]`) and examples.

---

## `std.plot` — 2D Visualization

Backed by **`ruviz` 0.16** (`sciscript-plot`) for fast static export and interactive plotting:

```sci
use std.plot

let fig = plot.figure(title: "Response", width: 900, height: 540)
fig.line(x, y1, label: "Model")
fig.scatter(x_obs, y_obs, label: "Measured")
fig.xlabel("Time [s]")
fig.ylabel("Amplitude")
fig.save("response.svg")     // supports .svg, .png, .pdf, .html
// fig.show(block: false)    // opens interactive viewer window
```

### `Figure` & `Axes` API

| Function / Method | Signature | Notes |
| :--- | :--- | :--- |
| `plot.figure` | `(title: str = "", width: int = 800, height: int = 500) -> Figure` | Creates a new figure |
| `.line` | `(self, x: Vec<float, ?>, y: Vec<float, ?>, label: str = "")` | Adds 2D line series (auto-cycles 6-color palette) |
| `.scatter` | `(self, x: Vec<float, ?>, y: Vec<float, ?>, label: str = "")` | Adds 2D scatter series |
| `.xlabel`, `.ylabel`, `.title` | `(self, text: str)` | Axis labels and title |
| `.size` | `(self, width: int, height: int)` | Pixel dimensions (clamped to min 100×100) |
| `.legend` | `(self)` | Legend renders automatically when any series has a non-empty `label` |
| `.save` | `(self, path: str)` | Exports `.svg`, `.png`, `.pdf`, or standalone `.html` |
| `.show` | `(self, block: bool = true)` | Spawns interactive viewer (`sciscript __plot-viewer`; non-blocking cap `SCISCRIPT_MAX_PLOTS`, default 16) |
| `.axes` | `(self) -> Axes` | Returns `Axes` handle supporting the same plotting methods |

---

## `std.signal`, `std.stats` & `std.rng`

All three modules are backed by pure-Rust `sciscript-signal`:

### `std.signal`

```sci
use std.signal
pub fn fft_mag(x: Vec<float, ?>) -> Vec<float, ?>
```

Computes the single-sided DFT magnitude spectrum of a real signal `x`, returning `n / 2 + 1` frequency bins.

### `std.stats`

```sci
use std.stats
pub fn mean<dim D>(x: Vec<float[D], ?>) -> float[D]
pub fn std<dim D>(x: Vec<float[D], ?>) -> float[D]
```

Arithmetic mean and Bessel-corrected (`n - 1`) sample standard deviation, both preserving physical units via `<dim D>`.

### `std.rng`

```sci
use std.rng

let g = rng.new(seed: 42)               // deterministic PCG32 PRNG (@drop handle)
let noise = g.normal_vec(1000, mean: 0.0, std: 0.1)
```

---

## `std.ad` & `std.parallel`

- **`std.ad`** (compiler-intrinsic; usable as `ad.deriv(f, x)` without `use`): forward-mode dual-number differentiation. See [Autodiff & ODE Solvers](autodiff.html).
- **`std.parallel`**: declares `pub fn map<T, U>(x: Vec<T, ?>, f: fn(T) -> U) -> Vec<U, ?>` as a forward-looking API stub (currently returns `zeros(x.len())`).
