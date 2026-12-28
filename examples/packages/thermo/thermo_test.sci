// Public API test suite for the pure-SciScript `thermo` package.
//
// Run with:
//   sciscript test examples/packages/thermo/thermo_test.sci

use thermo
use thermo.{GAMMA_AIR, R_AIR, STD_PRESSURE, STD_TEMP}

@test
fn test_sea_level_density_and_pressure_round_trip() {
    let rho = thermo.ideal_gas_density(STD_PRESSURE, STD_TEMP)
    assert abs((rho in [kg/m^3]) - 1.2250) < 0.001, "ISA sea-level density mismatch"

    let p_back = thermo.ideal_gas_pressure(rho, STD_TEMP)
    assert abs((p_back - STD_PRESSURE) in [Pa]) < 1e-9, "round-trip pressure mismatch"
}

@test
fn test_custom_gas_properties() {
    // Helium at 300 K, 200 kPa: R_He = 2077.0 J/(kg*K), gamma = 1.667
    let r_he = 2077.0 [J/(kg*K)]
    let rho_he = thermo.ideal_gas_density(200.0 [kPa], 300.0 [K], r_specific: r_he)
    assert abs((rho_he in [kg/m^3]) - (200000.0 / (2077.0 * 300.0))) < 1e-9

    let a_he = thermo.speed_of_sound(300.0 [K], gamma: 1.667, r_specific: r_he)
    assert abs((a_he in [m/s]) - 1019.16) < 0.1, "helium speed of sound mismatch"
}

@test
fn test_speed_of_sound_and_mach_number() {
    let a0 = thermo.speed_of_sound(STD_TEMP)
    assert abs((a0 in [m/s]) - 340.294) < 0.05

    assert abs(thermo.mach_number(0.0 [m/s], STD_TEMP)) < 1e-12
    assert abs(thermo.mach_number(a0, STD_TEMP) - 1.0) < 1e-12
    assert abs(thermo.mach_number(2.0 * a0, STD_TEMP) - 2.0) < 1e-12
}

@test
fn test_isentropic_stagnation_relations() {
    // At Mach 0, stagnation conditions equal static conditions
    let t0_zero = thermo.stagnation_temp(STD_TEMP, 0.0)
    let p0_zero = thermo.stagnation_pressure(STD_PRESSURE, 0.0)
    assert abs((t0_zero - STD_TEMP) in [K]) < 1e-12
    assert abs((p0_zero - STD_PRESSURE) in [Pa]) < 1e-12

    // At Mach 1 in dry air (gamma = 1.4): T0/T = 1.2, P0/P = 1.2^3.5 = 1.892929...
    let t0_sonic = thermo.stagnation_temp(STD_TEMP, 1.0, gamma: GAMMA_AIR)
    let p0_sonic = thermo.stagnation_pressure(STD_PRESSURE, 1.0, gamma: GAMMA_AIR)
    assert abs((t0_sonic / STD_TEMP) - 1.2) < 1e-12
    assert abs((p0_sonic / STD_PRESSURE) - (1.2 ^ 3.5)) < 1e-9
}

@test
fn test_dynamic_pressure_and_carnot_efficiency() {
    let rho = thermo.ideal_gas_density(STD_PRESSURE, STD_TEMP, r_specific: R_AIR)
    let q = thermo.dynamic_pressure(rho, 100.0 [m/s])
    assert abs((q in [kPa]) - 6.125) < 0.01

    // Carnot efficiency between 300 K and 600 K is exactly 50%
    let eta_exact = thermo.carnot_efficiency(300.0 [K], 600.0 [K])
    assert abs(eta_exact - 0.5) < 1e-12

    // Affine Celsius inputs convert automatically to Kelvin
    let eta_c = thermo.carnot_efficiency(0.0 [degC], 273.15 [degC])
    assert abs(eta_c - 0.5) < 1e-12
}
