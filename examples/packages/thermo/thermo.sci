// Ideal-gas thermodynamics & compressible-flow package written purely in SciScript.
// Demonstrates `pub const`, private helper functions, default/named parameters,
// and compile-time SI physical unit verification without any native Rust code.

/// Specific gas constant for dry air (`287.058 J/(kg·K)`).
pub const R_AIR: float[J/(kg*K)] = 287.058 [J/(kg*K)]

/// Ratio of specific heats `cp / cv` for dry air (`1.4`).
pub const GAMMA_AIR: float = 1.4

/// Standard sea-level atmospheric pressure (`101,325 Pa`).
pub const STD_PRESSURE: float[Pa] = 101325.0 [Pa]

/// Standard sea-level atmospheric temperature (`288.15 K` / `15 °C`).
pub const STD_TEMP: float[K] = 288.15 [K]

// Private helper: `T0 / T = 1 + 0.5 * (gamma - 1) * M^2`.
fn isentropic_temp_ratio(mach: float, gamma: float) -> float {
    1.0 + 0.5 * (gamma - 1.0) * mach^2
}

/// Computes ideal-gas mass density `rho = P / (R * T)` in `kg/m^3`.
pub fn ideal_gas_density(
    pressure: float[Pa],
    temp: float[K],
    r_specific: float[J/(kg*K)] = 287.058 [J/(kg*K)],
) -> float[kg/m^3] {
    pressure / (r_specific * temp)
}

/// Computes ideal-gas static pressure `P = rho * R * T` in `Pa`.
pub fn ideal_gas_pressure(
    density: float[kg/m^3],
    temp: float[K],
    r_specific: float[J/(kg*K)] = 287.058 [J/(kg*K)],
) -> float[Pa] {
    density * r_specific * temp
}

/// Computes the local speed of sound `a = sqrt(gamma * R * T)` in `m/s`.
pub fn speed_of_sound(
    temp: float[K],
    gamma: float = 1.4,
    r_specific: float[J/(kg*K)] = 287.058 [J/(kg*K)],
) -> float[m/s] {
    sqrt(gamma * r_specific * temp)
}

/// Computes the dimensionless Mach number `M = v / a`.
pub fn mach_number(
    velocity: float[m/s],
    temp: float[K],
    gamma: float = 1.4,
    r_specific: float[J/(kg*K)] = 287.058 [J/(kg*K)],
) -> float {
    velocity / speed_of_sound(temp, gamma: gamma, r_specific: r_specific)
}

/// Computes total (stagnation) temperature `T0` for isentropic compressible flow.
pub fn stagnation_temp(
    static_temp: float[K],
    mach: float,
    gamma: float = 1.4,
) -> float[K] {
    static_temp * isentropic_temp_ratio(mach, gamma)
}

/// Computes total (stagnation) pressure `P0` for isentropic compressible flow.
pub fn stagnation_pressure(
    static_pressure: float[Pa],
    mach: float,
    gamma: float = 1.4,
) -> float[Pa] {
    let ratio = isentropic_temp_ratio(mach, gamma)
    static_pressure * ratio^(gamma / (gamma - 1.0))
}

/// Computes incompressible dynamic pressure `q = 0.5 * rho * v^2`.
pub fn dynamic_pressure(density: float[kg/m^3], velocity: float[m/s]) -> float[Pa] {
    0.5 * density * velocity^2
}

/// Computes the maximum theoretical Carnot heat-engine efficiency `1 - T_cold / T_hot`.
pub fn carnot_efficiency(t_cold: float[K], t_hot: float[K]) -> float {
    1.0 - t_cold / t_hot
}

// ============================================================================
// Inline Unit Tests (`sciscript test examples/packages/thermo/thermo.sci`)
// ============================================================================

@test
fn test_isentropic_temp_ratio_private_helper() {
    assert abs(isentropic_temp_ratio(0.0, GAMMA_AIR) - 1.0) < 1e-12
    assert abs(isentropic_temp_ratio(1.0, GAMMA_AIR) - 1.2) < 1e-12
    assert abs(isentropic_temp_ratio(2.0, GAMMA_AIR) - 1.8) < 1e-12
}

@test
fn test_ideal_gas_round_trip() {
    let rho = ideal_gas_density(STD_PRESSURE, STD_TEMP, r_specific: R_AIR)
    let p = ideal_gas_pressure(rho, STD_TEMP, r_specific: R_AIR)
    assert abs((p - STD_PRESSURE) in [Pa]) < 1e-9, "ideal gas P -> rho -> P mismatch"
}

