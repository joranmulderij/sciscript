//! Compile-time physical unit & dimensional analysis engine.
//!
//! Represents every physical dimension as an 8-element rational exponent vector:
//! `[L (m), M (kg), T (s), I (A), Θ (K), N (mol), J (cd), Angle (rad)]`.
//! Supports SI prefixes, derived SI units, affine temperature units (`degC`, `degF`),
//! fractional exponents (`Hz^(-1/2)`), custom user-defined units, and human-friendly formatting.

use indexmap::IndexMap;
use sciscript_ast::UnitExpr;
use std::fmt;

/// Exact reduced rational exponent (denominator always > 0).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct Ratio {
    pub num: i16,
    pub den: i16,
}

impl Ratio {
    pub const ZERO: Ratio = Ratio { num: 0, den: 1 };
    pub const ONE: Ratio = Ratio { num: 1, den: 1 };

    pub fn new(num: i16, den: i16) -> Self {
        assert!(den != 0, "zero denominator in dimension exponent");
        if num == 0 {
            return Self::ZERO;
        }
        let (n, d) = if den < 0 { (-num, -den) } else { (num, den) };
        let g = gcd(n.unsigned_abs(), d.unsigned_abs()) as i16;
        Self {
            num: n / g,
            den: d / g,
        }
    }

    pub const fn int(n: i16) -> Self {
        Self { num: n, den: 1 }
    }

    pub fn add(self, rhs: Self) -> Self {
        let n = self.num as i32 * rhs.den as i32 + rhs.num as i32 * self.den as i32;
        let d = self.den as i32 * rhs.den as i32;
        Self::new(n as i16, d as i16)
    }

    pub fn sub(self, rhs: Self) -> Self {
        self.add(Self {
            num: -rhs.num,
            den: rhs.den,
        })
    }

    pub fn mul(self, rhs: Self) -> Self {
        let n = self.num as i32 * rhs.num as i32;
        let d = self.den as i32 * rhs.den as i32;
        Self::new(n as i16, d as i16)
    }

    pub fn is_zero(self) -> bool {
        self.num == 0
    }
}

fn gcd(mut a: u16, mut b: u16) -> u16 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// 8-axis SI + angular physical dimension vector.
/// Order: [L (m), M (kg), T (s), I (A), Θ (K), N (mol), J (cd), Angle (rad)]
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct Dimension {
    pub exp: [Ratio; 8],
}

impl Dimension {
    pub const DIMENSIONLESS: Dimension = Dimension {
        exp: [Ratio::ZERO; 8],
    };

    pub const fn base(axis: usize) -> Self {
        let mut exp = [Ratio::ZERO; 8];
        exp[axis] = Ratio::ONE;
        Self { exp }
    }

    pub const fn from_ints(e: [i16; 8]) -> Self {
        Self {
            exp: [
                Ratio::int(e[0]),
                Ratio::int(e[1]),
                Ratio::int(e[2]),
                Ratio::int(e[3]),
                Ratio::int(e[4]),
                Ratio::int(e[5]),
                Ratio::int(e[6]),
                Ratio::int(e[7]),
            ],
        }
    }

    pub const LENGTH: Dimension = Dimension::base(0);
    pub const MASS: Dimension = Dimension::base(1);
    pub const TIME: Dimension = Dimension::base(2);
    pub const CURRENT: Dimension = Dimension::base(3);
    pub const TEMP: Dimension = Dimension::base(4);
    pub const AMOUNT: Dimension = Dimension::base(5);
    pub const LUMINOUS: Dimension = Dimension::base(6);
    pub const ANGLE: Dimension = Dimension::base(7);

    pub fn is_dimensionless(&self) -> bool {
        self.exp.iter().all(|r| r.is_zero())
    }

    pub fn mul(self, rhs: Self) -> Self {
        let mut exp = [Ratio::ZERO; 8];
        for i in 0..8 {
            exp[i] = self.exp[i].add(rhs.exp[i]);
        }
        Self { exp }
    }

    pub fn div(self, rhs: Self) -> Self {
        let mut exp = [Ratio::ZERO; 8];
        for i in 0..8 {
            exp[i] = self.exp[i].sub(rhs.exp[i]);
        }
        Self { exp }
    }

    pub fn pow(self, r: Ratio) -> Self {
        let mut exp = [Ratio::ZERO; 8];
        for i in 0..8 {
            exp[i] = self.exp[i].mul(r);
        }
        Self { exp }
    }

    pub fn sqrt(self) -> Self {
        self.pow(Ratio::new(1, 2))
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_dimensionless() {
            return write!(f, "1");
        }
        // Friendly derived SI names for common engineering quantities
        const KNOWN: &[(Dimension, &str)] = &[
            (Dimension::from_ints([1, 1, -2, 0, 0, 0, 0, 0]), "N"),
            (Dimension::from_ints([-1, 1, -2, 0, 0, 0, 0, 0]), "Pa"),
            (Dimension::from_ints([2, 1, -2, 0, 0, 0, 0, 0]), "J"),
            (Dimension::from_ints([2, 1, -3, 0, 0, 0, 0, 0]), "W"),
            (Dimension::from_ints([0, 0, -1, 0, 0, 0, 0, 0]), "Hz"),
            (Dimension::from_ints([2, 1, -3, -1, 0, 0, 0, 0]), "V"),
            (Dimension::from_ints([2, 1, -3, -2, 0, 0, 0, 0]), "Ω"),
            (Dimension::from_ints([-2, -1, 4, 2, 0, 0, 0, 0]), "F"),
            (Dimension::from_ints([2, 1, -2, -2, 0, 0, 0, 0]), "H"),
            (Dimension::from_ints([0, 0, 1, 1, 0, 0, 0, 0]), "C"),
            (Dimension::from_ints([1, 0, -1, 0, 0, 0, 0, 0]), "m/s"),
            (Dimension::from_ints([1, 0, -2, 0, 0, 0, 0, 0]), "m/s^2"),
            (Dimension::from_ints([0, 1, -2, 0, 0, 0, 0, 0]), "N/m"),
            (Dimension::from_ints([0, 1, -1, 0, 0, 0, 0, 0]), "N*s/m"),
            (Dimension::from_ints([2, 0, -1, 0, 0, 0, 0, 0]), "m^2/s"),
            (Dimension::from_ints([2, 0, -2, 0, 0, 0, 0, 0]), "J/kg"),
        ];
        for (dim, name) in KNOWN {
            if self == dim {
                return write!(f, "{name}");
            }
        }

        const SYMS: [&str; 8] = ["m", "kg", "s", "A", "K", "mol", "cd", "rad"];
        let mut num_parts = Vec::new();
        let mut den_parts = Vec::new();

        for (i, &r) in self.exp.iter().enumerate() {
            if r.is_zero() {
                continue;
            }
            let pos_r = Ratio {
                num: r.num.abs(),
                den: r.den,
            };
            let part = if pos_r == Ratio::ONE {
                SYMS[i].to_string()
            } else if pos_r.den == 1 {
                format!("{}^{}", SYMS[i], pos_r.num)
            } else {
                format!("{}^({}/{})", SYMS[i], pos_r.num, pos_r.den)
            };
            if r.num > 0 {
                num_parts.push(part);
            } else {
                den_parts.push(part);
            }
        }

        let num_str = if num_parts.is_empty() {
            "1".to_string()
        } else {
            num_parts.join("*")
        };
        if den_parts.is_empty() {
            write!(f, "{num_str}")
        } else if den_parts.len() == 1 {
            write!(f, "{num_str}/{}", den_parts[0])
        } else {
            write!(f, "{num_str}/({})", den_parts.join("*"))
        }
    }
}

/// Linear or affine conversion from a unit to canonical SI base units:
/// `si_value = value * factor + offset`
/// `unit_value = (si_value - offset) / factor`
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct UnitScale {
    pub factor: f64,
    pub offset: f64,
}

impl UnitScale {
    pub const IDENTITY: UnitScale = UnitScale {
        factor: 1.0,
        offset: 0.0,
    };

    pub const fn linear(factor: f64) -> Self {
        Self {
            factor,
            offset: 0.0,
        }
    }

    pub const fn affine(factor: f64, offset: f64) -> Self {
        Self { factor, offset }
    }

    pub fn is_affine(&self) -> bool {
        self.offset != 0.0
    }
}

/// A fully resolved unit with its canonical SI dimension and conversion scale.
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct ResolvedUnit {
    pub dim: Dimension,
    pub scale: UnitScale,
}

/// Registry containing all built-in SI units, prefixes, and user-defined `unit` / `dim` aliases.
#[derive(Clone, Debug)]
pub struct UnitRegistry {
    units: IndexMap<String, ResolvedUnit>,
    /// Units that accept SI prefixes (e.g., `m`, `g`, `s`, `N`, `Pa`, `J`, `W`, `Hz`, `V`, `A`, `Ω`, `F`, `H`).
    prefixable: IndexMap<String, ResolvedUnit>,
}

impl Default for UnitRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl UnitRegistry {
    pub fn new() -> Self {
        let mut r = Self {
            units: IndexMap::new(),
            prefixable: IndexMap::new(),
        };

        // Prefixable base & derived SI units
        let mut add_p = |sym: &str, dim: Dimension, factor: f64| {
            let u = ResolvedUnit {
                dim,
                scale: UnitScale::linear(factor),
            };
            r.units.insert(sym.to_string(), u);
            r.prefixable.insert(sym.to_string(), u);
        };

        add_p("m", Dimension::LENGTH, 1.0);
        add_p("g", Dimension::MASS, 1e-3); // so `kg` = 1.0, `mg` = 1e-6!
        add_p("s", Dimension::TIME, 1.0);
        add_p("A", Dimension::CURRENT, 1.0);
        add_p("K", Dimension::TEMP, 1.0);
        add_p("mol", Dimension::AMOUNT, 1.0);
        add_p("cd", Dimension::LUMINOUS, 1.0);
        add_p("rad", Dimension::ANGLE, 1.0);

        add_p("N", Dimension::from_ints([1, 1, -2, 0, 0, 0, 0, 0]), 1.0);
        add_p("Pa", Dimension::from_ints([-1, 1, -2, 0, 0, 0, 0, 0]), 1.0);
        add_p("J", Dimension::from_ints([2, 1, -2, 0, 0, 0, 0, 0]), 1.0);
        add_p("W", Dimension::from_ints([2, 1, -3, 0, 0, 0, 0, 0]), 1.0);
        add_p("Hz", Dimension::from_ints([0, 0, -1, 0, 0, 0, 0, 0]), 1.0);
        add_p("C", Dimension::from_ints([0, 0, 1, 1, 0, 0, 0, 0]), 1.0);
        add_p("V", Dimension::from_ints([2, 1, -3, -1, 0, 0, 0, 0]), 1.0);
        add_p("Ω", Dimension::from_ints([2, 1, -3, -2, 0, 0, 0, 0]), 1.0);
        add_p("ohm", Dimension::from_ints([2, 1, -3, -2, 0, 0, 0, 0]), 1.0);
        add_p("F", Dimension::from_ints([-2, -1, 4, 2, 0, 0, 0, 0]), 1.0);
        add_p("H", Dimension::from_ints([2, 1, -2, -2, 0, 0, 0, 0]), 1.0);
        add_p("T", Dimension::from_ints([0, 1, -2, -1, 0, 0, 0, 0]), 1.0);
        add_p("Wb", Dimension::from_ints([2, 1, -2, -1, 0, 0, 0, 0]), 1.0);
        add_p("L", Dimension::from_ints([3, 0, 0, 0, 0, 0, 0, 0]), 1e-3);
        add_p("eV", Dimension::from_ints([2, 1, -2, 0, 0, 0, 0, 0]), 1.602_176_634e-19);
        add_p("bar", Dimension::from_ints([-1, 1, -2, 0, 0, 0, 0, 0]), 1e5);

        // Non-prefixed engineering & convenience units
        let mut add = |sym: &str, dim: Dimension, scale: UnitScale| {
            r.units.insert(sym.to_string(), ResolvedUnit { dim, scale });
        };

        add("1", Dimension::DIMENSIONLESS, UnitScale::IDENTITY);
        add("min", Dimension::TIME, UnitScale::linear(60.0));
        add("h", Dimension::TIME, UnitScale::linear(3600.0));
        add("day", Dimension::TIME, UnitScale::linear(86400.0));
        add("deg", Dimension::ANGLE, UnitScale::linear(std::f64::consts::PI / 180.0));
        add("rpm", Dimension::from_ints([0, 0, -1, 0, 0, 0, 0, 1]), UnitScale::linear(std::f64::consts::TAU / 60.0));
        add("atm", Dimension::from_ints([-1, 1, -2, 0, 0, 0, 0, 0]), UnitScale::linear(101_325.0));
        add("inch", Dimension::LENGTH, UnitScale::linear(0.0254));
        add("ft", Dimension::LENGTH, UnitScale::linear(0.3048));
        add("lbf", Dimension::from_ints([1, 1, -2, 0, 0, 0, 0, 0]), UnitScale::linear(4.448_221_615_260_5));
        add("psi", Dimension::from_ints([-1, 1, -2, 0, 0, 0, 0, 0]), UnitScale::linear(6894.757_293_168));
        add("degC", Dimension::TEMP, UnitScale::affine(1.0, 273.15));
        add("degF", Dimension::TEMP, UnitScale::affine(5.0 / 9.0, 255.372_222_222_222_2));

        // Common named dimension aliases
        add("Length", Dimension::LENGTH, UnitScale::IDENTITY);
        add("Mass", Dimension::MASS, UnitScale::IDENTITY);
        add("Time", Dimension::TIME, UnitScale::IDENTITY);
        add("Temperature", Dimension::TEMP, UnitScale::IDENTITY);
        add("Area", Dimension::from_ints([2, 0, 0, 0, 0, 0, 0, 0]), UnitScale::IDENTITY);
        add("Volume", Dimension::from_ints([3, 0, 0, 0, 0, 0, 0, 0]), UnitScale::IDENTITY);
        add("Velocity", Dimension::from_ints([1, 0, -1, 0, 0, 0, 0, 0]), UnitScale::IDENTITY);
        add("Acceleration", Dimension::from_ints([1, 0, -2, 0, 0, 0, 0, 0]), UnitScale::IDENTITY);
        add("Force", Dimension::from_ints([1, 1, -2, 0, 0, 0, 0, 0]), UnitScale::IDENTITY);
        add("Pressure", Dimension::from_ints([-1, 1, -2, 0, 0, 0, 0, 0]), UnitScale::IDENTITY);
        add("Energy", Dimension::from_ints([2, 1, -2, 0, 0, 0, 0, 0]), UnitScale::IDENTITY);
        add("Power", Dimension::from_ints([2, 1, -3, 0, 0, 0, 0, 0]), UnitScale::IDENTITY);

        r
    }

    pub fn define(&mut self, name: String, resolved: ResolvedUnit) {
        self.units.insert(name, resolved);
    }

    pub fn lookup_atom(&self, sym: &str) -> Option<ResolvedUnit> {
        if let Some(&u) = self.units.get(sym) {
            return Some(u);
        }
        // Try SI prefixes
        const PREFIXES: &[(&str, f64)] = &[
            ("f", 1e-15),
            ("p", 1e-12),
            ("n", 1e-9),
            ("u", 1e-6),
            ("µ", 1e-6),
            ("m", 1e-3),
            ("c", 1e-2),
            ("d", 1e-1),
            ("h", 1e2),
            ("k", 1e3),
            ("M", 1e6),
            ("G", 1e9),
            ("T", 1e12),
            ("P", 1e15),
        ];
        for &(pfx, mult) in PREFIXES {
            if let Some(rest) = sym.strip_prefix(pfx) {
                if let Some(&base) = self.prefixable.get(rest) {
                    return Some(ResolvedUnit {
                        dim: base.dim,
                        scale: UnitScale::linear(base.scale.factor * mult),
                    });
                }
            }
        }
        None
    }

    pub fn resolve(&self, expr: &UnitExpr) -> Result<ResolvedUnit, String> {
        match expr {
            UnitExpr::Atom(sym) => self
                .lookup_atom(sym)
                .ok_or_else(|| format!("unknown physical unit `{sym}`")),
            UnitExpr::Mul(a, b) => {
                let ua = self.resolve(a)?;
                let ub = self.resolve(b)?;
                if ua.scale.is_affine() || ub.scale.is_affine() {
                    return Err("affine temperature units (degC/degF) cannot be multiplied; use Kelvin [K]".into());
                }
                Ok(ResolvedUnit {
                    dim: ua.dim.mul(ub.dim),
                    scale: UnitScale::linear(ua.scale.factor * ub.scale.factor),
                })
            }
            UnitExpr::Div(a, b) => {
                let ua = self.resolve(a)?;
                let ub = self.resolve(b)?;
                if ua.scale.is_affine() || ub.scale.is_affine() {
                    return Err("affine temperature units (degC/degF) cannot be divided; use Kelvin [K]".into());
                }
                Ok(ResolvedUnit {
                    dim: ua.dim.div(ub.dim),
                    scale: UnitScale::linear(ua.scale.factor / ub.scale.factor),
                })
            }
            UnitExpr::Pow(base, num, den) => {
                let u = self.resolve(base)?;
                if u.scale.is_affine() {
                    return Err("affine temperature units cannot be raised to a power; use [K]".into());
                }
                let r = Ratio::new(*num, *den);
                let exp_f = (*num as f64) / (*den as f64);
                Ok(ResolvedUnit {
                    dim: u.dim.pow(r),
                    scale: UnitScale::linear(u.scale.factor.powf(exp_f)),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // Squaring gives V^2 / Hz = V^2 * s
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
}
