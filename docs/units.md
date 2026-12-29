---
title = "Physical Units & Dimensions"
eyebrow = "Language Reference"
description = "First-class compile-time dimensional analysis using an 8-axis rational exponent algebra, SI prefixes, affine temperature scales, and custom dim/unit declarations."
lead = "Every physical quantity is checked across arithmetic, matrices, linear solves, and derivatives at compile time — and erased completely to raw IEEE-754 doubles."
---

## 8-Axis Rational Dimension Algebra

Internally, `sciscript-units` represents every physical dimension as an 8-element reduced rational exponent vector:

```text
[ Length (m), Mass (kg), Time (s), Current (A), Temp (K), Amount (mol), Luminosity (cd), Angle (rad) ]
```

Because exponents are exact fractions (`Ratio { num, den }`), operations like `sqrt(float[m^2/s^2]) -> float[m/s]` and spectral densities such as `float[V * Hz^(-1/2)]` work natively without rounding drift.

## Syntax: Annotating, Attaching & Converting

| Form | Example | Meaning |
| :--- | :--- | :--- |
| Type annotation | `v: float[m/s]`, `Vec<float[N], 3>` | Declares required physical dimension (no space before `[`) |
| Value attachment | `9.81[m/s^2]`, `9.81 [m/s^2]`, `2[N]` | Scales value into canonical SI; whitespace before `[` is optional on number literals, required on variables/expressions (`x [m]`) |
| Matrix / Vector attachment | `[1.0, 2.0; 3.0, 4.0] [N/m]` | Attaches unit to every element of a container literal |
| Conversion / stripping | `u in [mm]`, `t in [degC]` | Verifies dimension matches, converts from SI, returns **dimensionless** `float` (or container) |

```sci
let distance = 1.5 [km]           // stored in canonical SI: 1500.0 (float[m])
let elapsed  = 2.0 [min]          // stored in canonical SI: 120.0  (float[s])
let speed    = distance / elapsed // inferred: float[m/s]

print("Speed: ${speed in [km/h]:.1f} km/h")
```

:::warn Always use `in [...]` for conversion
SciScript converts and strips units via the `expr in [unit]` operator (there is no `.to(...)` method). If the target unit has a different dimension, the compiler rejects it with `E0201`.
:::

## Dimensional Rules Across Operations

- **`+`, `-`, comparisons (`<`, `<=`, `==`, ...):** Operands must have identical dimensions.
- **`*`, `/`:** Exponents add or subtract (`[N] / [m^2] -> [Pa]`, `[Hz] * [s] -> 1`).
- **`^k`:** Constant integer exponents scale the dimension vector (`float[m]^3 -> float[m^3]`). Raising a dimensional quantity to a non-constant exponent is a compile error (`E0201`).
- **`sqrt(x)`:** Halves every dimension exponent (`float[m^2/s^2] -> float[m/s]`).
- **Transcendentals (`sin`, `cos`, `tan`, `exp`, `ln`, `log10`, ...):** Require dimensionless `float`.
- **Linear solve (`A \ b`):** Yields `dim(b) / dim(A)` (e.g., `Mat<float[N/m], 3, 3> \ Vec<float[N], 3> -> Vec<float[m], 3>`).
- **Autodiff (`ad.deriv(f, x)`):** Yields `dim(y) / dim(x)` (e.g., differentiating `float[m]` with respect to `float[s]` produces `float[m/s]`).

## Built-In Units, Prefixes & Dimension Aliases

### Prefixable SI Units (24)

| Category | Units |
| :--- | :--- |
| Base SI | `m`, `g` (`kg = 1.0`), `s`, `A`, `K`, `mol`, `cd`, `rad` |
| Mechanical & Energy | `N`, `Pa`, `J`, `W`, `Hz`, `L` (`1e-3 m^3`), `bar` (`1e5 Pa`), `eV` |
| Electromagnetic | `C`, `V`, `Ω`, `ohm`, `F`, `H`, `T`, `Wb` |

### SI Prefixes (14)

`f` (10⁻¹⁵), `p` (10⁻¹²), `n` (10⁻⁹), `u` / `µ` (10⁻⁶), `m` (10⁻³), `c` (10⁻²), `d` (10⁻¹), `h` (10²), `k` (10³), `M` (10⁶), `G` (10⁹), `T` (10¹²), `P` (10¹⁵).

### Convenience & Affine Units

| Kind | Units |
| :--- | :--- |
| Dimensionless | `1` |
| Time & Angle | `min`, `h`, `day`, `deg`, `rpm` |
| Pressure & Imperial | `atm`, `inch`, `ft`, `lbf`, `psi` |
| Affine Temperature | `degC` (+273.15 K), `degF` (× 5/9 + 255.3722… K) |

:::info Affine temperature safety
`20.0 [degC]` converts to `293.15 [K]`, and `t in [degC]` subtracts `273.15`. Multiplying, dividing, or exponentiating an affine unit (like `[degC/s]` or `[degC^2]`) is rejected at compile time to prevent temperature-offset bugs — use `[K]` for temperature intervals and ratios.
:::

### Built-In Dimension Aliases (12)

`Length`, `Mass`, `Time`, `Temperature`, `Area`, `Volume`, `Velocity`, `Acceleration`, `Force`, `Pressure`, `Energy`, `Power`.

```sci
fn kinetic_energy(m: float[Mass], v: float[Velocity]) -> float[Energy] {
    0.5 * m * v^2
}
```

## Custom `dim` and `unit` Declarations

Define domain-specific dimension names and conversion factors at module scope:

```sci
dim Stiffness = N/m
unit knot = 0.514444 [m/s]
unit nmi  = 1852.0 [m]

fn flight_time(dist: float[m], speed: float[m/s]) -> float[s] {
    dist / speed
}

fn main() {
    let t = flight_time(250.0 [nmi], 450.0 [knot])
    print("Flight time: ${t in [min]:.1f} min")
}
```

## Dimension-Polymorphic Functions (`<dim D>`)

Functions and `extern "C" fn` bindings can declare `<dim D>` parameters so a single compiled implementation preserves whatever physical unit the caller supplies — for example `std.stats.mean<dim D>` and `std.stats.std<dim D>`:

```sci
use std.stats

fn main() {
    let speeds    = [10.0, 12.0, 14.0] [m/s]
    let pressures = [100.0, 102.0, 104.0] [kPa]

    let avg_v = stats.mean(speeds)        // inferred: float[m/s]
    let avg_p = stats.mean(pressures)     // inferred: float[Pa]
    print("v = ${avg_v:.1f} m/s, p = ${avg_p in [kPa]:.1f} kPa")
}
```
