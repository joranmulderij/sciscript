use sciscript_ast::UnitExpr;
use sciscript_units::{Dimension, Ratio, ResolvedUnit, UnitRegistry, UnitScale};

#[test]
fn si_prefixes_and_derived_identities() {
    let reg = UnitRegistry::new();
    let km = reg.lookup_atom("km").unwrap();
    assert_eq!(km.dim, Dimension::LENGTH);
    assert!((km.scale.factor - 1000.0).abs() < 1e-12);

    let kpa = reg.lookup_atom("kPa").unwrap();
    let n_per_m2 = reg
        .resolve(&UnitExpr::Div(
            Box::new(UnitExpr::Atom("N".into())),
            Box::new(UnitExpr::Pow(Box::new(UnitExpr::Atom("m".into())), 2, 1)),
        ))
        .unwrap();
    assert_eq!(kpa.dim, n_per_m2.dim);
    assert_eq!(kpa.dim.to_string(), "Pa");
}

#[test]
fn fractional_exponent_noise_density() {
    let reg = UnitRegistry::new();
    let u = reg
        .resolve(&UnitExpr::Div(
            Box::new(UnitExpr::Atom("nV".into())),
            Box::new(UnitExpr::Pow(Box::new(UnitExpr::Atom("Hz".into())), 1, 2)),
        ))
        .unwrap();
    assert!((u.scale.factor - 1e-9).abs() < 1e-20);
    let sq = u.dim.pow(Ratio::int(2));
    let v_sq_s = reg
        .resolve(&UnitExpr::Mul(
            Box::new(UnitExpr::Pow(Box::new(UnitExpr::Atom("V".into())), 2, 1)),
            Box::new(UnitExpr::Atom("s".into())),
        ))
        .unwrap();
    assert_eq!(sq, v_sq_s.dim);
}

#[test]
fn affine_celsius_conversion() {
    let reg = UnitRegistry::new();
    let c = reg.lookup_atom("degC").unwrap();
    assert_eq!(c.dim, Dimension::TEMP);
    assert!((20.0 * c.scale.factor + c.scale.offset - 293.15).abs() < 1e-12);
}

#[test]
fn affine_fahrenheit_and_forbidden_compound_operations() {
    let reg = UnitRegistry::new();
    let f = reg.lookup_atom("degF").unwrap();
    assert_eq!(f.dim, Dimension::TEMP);
    assert!(f.scale.is_affine());
    assert!((32.0 * f.scale.factor + f.scale.offset - 273.15).abs() < 1e-9);
    assert!((212.0 * f.scale.factor + f.scale.offset - 373.15).abs() < 1e-9);

    let mul_err = reg.resolve(&UnitExpr::Mul(
        Box::new(UnitExpr::Atom("degC".into())),
        Box::new(UnitExpr::Atom("s".into())),
    ));
    assert!(mul_err.is_err());

    let div_err = reg.resolve(&UnitExpr::Div(
        Box::new(UnitExpr::Atom("m".into())),
        Box::new(UnitExpr::Atom("degF".into())),
    ));
    assert!(div_err.is_err());

    let pow_err = reg.resolve(&UnitExpr::Pow(
        Box::new(UnitExpr::Atom("degC".into())),
        2,
        1,
    ));
    assert!(pow_err.is_err());

    assert!(reg.resolve(&UnitExpr::Atom("furlong".into())).is_err());
}

#[test]
fn ratio_reduction_custom_units_prefixes_and_dimension_formatting() {
    assert_eq!(Ratio::new(2, -4), Ratio { num: -1, den: 2 });
    assert_eq!(Ratio::new(0, 7), Ratio::ZERO);
    assert_eq!(Ratio::new(1, 2).add(Ratio::new(1, 3)), Ratio::new(5, 6));
    assert_eq!(Ratio::new(1, 2).sub(Ratio::new(1, 2)), Ratio::ZERO);

    let mut reg = UnitRegistry::new();
    assert!((reg.lookup_atom("g").unwrap().scale.factor - 1e-3).abs() < 1e-15);
    assert!((reg.lookup_atom("kg").unwrap().scale.factor - 1.0).abs() < 1e-15);
    assert!((reg.lookup_atom("mg").unwrap().scale.factor - 1e-6).abs() < 1e-18);
    assert!((reg.lookup_atom("µm").unwrap().scale.factor - 1e-6).abs() < 1e-18);
    assert!((reg.lookup_atom("um").unwrap().scale.factor - 1e-6).abs() < 1e-18);

    reg.define(
        "knot".into(),
        ResolvedUnit {
            dim: Dimension::LENGTH.div(Dimension::TIME),
            scale: UnitScale::linear(1852.0 / 3600.0),
        },
    );
    let kn = reg.resolve(&UnitExpr::Atom("knot".into())).unwrap();
    assert_eq!(kn.dim.to_string(), "m/s");

    assert_eq!(Dimension::DIMENSIONLESS.to_string(), "1");
    assert_eq!(Dimension::from_ints([2, 1, -2, 0, 0, 0, 0, 0]).to_string(), "J");
    assert_eq!(Dimension::from_ints([2, 1, -3, -2, 0, 0, 0, 0]).to_string(), "Ω");
    assert_eq!(Dimension::LENGTH.sqrt().to_string(), "m^(1/2)");
    assert_eq!(
        Dimension::from_ints([0, -1, -2, 0, 0, 0, 0, 0]).to_string(),
        "1/(kg*s^2)"
    );
    assert_eq!(
        Dimension::from_ints([3, 0, -1, 0, 0, 0, 0, 0]).to_string(),
        "m^3/s"
    );
}
