// Physical and fundamental constants with SI units (`G`, `C`, `G_0`, `H`, `HBAR`, `K_B`, `R_GAS`, `E_CHARGE`).

/// Newtonian constant of gravitation (6.67430e-11 m³/(kg·s²)).
pub const G: float[m^3 * kg^-1 * s^-2] = 6.67430e-11 [m^3 * kg^-1 * s^-2]

/// Speed of light in vacuum (299,792,458 m/s).
pub const C: float[m/s] = 299792458.0 [m/s]

/// Standard acceleration of gravity (9.80665 m/s²).
pub const G_0: float[m/s^2] = 9.80665 [m/s^2]

/// Planck constant (6.62607015e-34 J·s).
pub const H: float[J*s] = 6.62607015e-34 [J*s]

/// Reduced Planck constant ħ = h / (2π) (1.054571817e-34 J·s).
pub const HBAR: float[J*s] = 1.054571817e-34 [J*s]

/// Boltzmann constant (1.380649e-23 J/K).
pub const K_B: float[J/K] = 1.380649e-23 [J/K]

/// Molar gas constant (8.314462618 J/(mol·K)).
pub const R_GAS: float[J * mol^-1 * K^-1] = 8.314462618 [J * mol^-1 * K^-1]

/// Elementary charge (1.602176634e-19 C).
pub const E_CHARGE: float[A*s] = 1.602176634e-19 [A*s]
