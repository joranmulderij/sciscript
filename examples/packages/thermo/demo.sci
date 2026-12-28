// Demo: using the pure-SciScript custom package `thermo`.
// `thermo.sci` sits alongside this file, so `use thermo` resolves automatically (no `--pkg` needed).
//
// Run with:
//   sciscript run examples/packages/thermo/demo.sci
//
// Build a standalone native executable:
//   sciscript build examples/packages/thermo/demo.sci -o /tmp/thermo_demo

use thermo
use thermo.{STD_PRESSURE, STD_TEMP}

fn main() {
    // Sea-level ISA conditions
    let rho0 = thermo.ideal_gas_density(STD_PRESSURE, STD_TEMP)
    let a0 = thermo.speed_of_sound(STD_TEMP)

    // Subsonic cruise at 250 m/s in standard sea-level air
    let v_cruise = 250.0 [m/s]
    let mach = thermo.mach_number(v_cruise, STD_TEMP)
    let t0 = thermo.stagnation_temp(STD_TEMP, mach)
    let p0 = thermo.stagnation_pressure(STD_PRESSURE, mach)
    let q = thermo.dynamic_pressure(rho0, v_cruise)

    // Ideal Carnot cycle between 20 degC and 550 degC (affine degC -> K conversion checked at compile time)
    let eta = thermo.carnot_efficiency(20.0 [degC], 550.0 [degC])

    print("Sea-level density:    ${rho0 in [kg/m^3]:.4f} kg/m^3")
    print("Speed of sound:       ${a0 in [m/s]:.2f} m/s")
    print("Cruise Mach number:   ${mach:.4f}")
    print("Stagnation temp:      ${t0 in [K]:.2f} K (${t0 in [degC]:.2f} degC)")
    print("Stagnation pressure:  ${p0 in [kPa]:.2f} kPa")
    print("Dynamic pressure:     ${q in [kPa]:.2f} kPa")
    print("Carnot efficiency:    ${eta * 100.0:.2f}%")

    assert abs((rho0 in [kg/m^3]) - 1.2250) < 0.001, "sea-level density mismatch"
    assert abs((a0 in [m/s]) - 340.29) < 0.1, "speed of sound mismatch"
    assert abs(mach - 0.7347) < 0.001, "Mach number mismatch"
    assert eta > 0.64 && eta < 0.65, "Carnot efficiency mismatch"
}
