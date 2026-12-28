//! Canonical registry of all SciScript builtins, stdlib modules, functions, constants, and type members.
//!
//! This module is the **single source of truth** shared by both the compiler (`sciscript-ty`)
//! and the Language Server (`sciscript-lsp`) so hover documentation, signature help,
//! completions, and static type checking stay completely in sync.

use crate::{CheckedProgram, Ty};

/// Canonical signature and documentation for a builtin or stdlib function.
#[derive(Copy, Clone, Debug)]
pub struct BuiltinSig {
    pub name: &'static str,
    pub params: &'static [&'static str],
    pub ret: &'static str,
    pub doc: &'static str,
    /// True for global builtins (`sin`, `dot`, `print`, ...); false for module-qualified (`ode.solve`, ...).
    pub is_global: bool,
}

impl BuiltinSig {
    /// Format as a canonical SciScript function signature (`fn name(p1, p2) -> ret`).
    pub fn format_signature(&self) -> String {
        if self.ret == "()" {
            format!("fn {}({})", self.name, self.params.join(", "))
        } else {
            format!("fn {}({}) -> {}", self.name, self.params.join(", "), self.ret)
        }
    }
}

/// Canonical metadata for a SciScript standard-library module (`use std.<name>`).
#[derive(Copy, Clone, Debug)]
pub struct ModuleInfo {
    pub name: &'static str,
    pub path: &'static str,
    pub doc: &'static str,
}

/// Canonical metadata for a built-in constant (`PI`, `TAU`, `E`, `consts.G`, ...).
#[derive(Copy, Clone, Debug)]
pub struct BuiltinConst {
    pub name: &'static str,
    pub ty: &'static str,
    pub doc: &'static str,
}

/// Canonical definition for a method or field on a built-in type or stdlib handle.
#[derive(Copy, Clone, Debug)]
pub struct TypeMemberDef {
    pub type_name: &'static str,
    pub name: &'static str,
    pub params: &'static [&'static str],
    pub ret: &'static str,
    pub doc: &'static str,
    pub kind: MemberKind,
}

impl TypeMemberDef {
    /// Short method/field signature for completion `detail`.
    pub fn format_detail(&self) -> String {
        match self.kind {
            MemberKind::Method | MemberKind::Function => {
                if self.ret == "()" {
                    format!("fn({})", self.params.join(", "))
                } else {
                    format!("fn({}) -> {}", self.params.join(", "), self.ret)
                }
            }
            MemberKind::Field | MemberKind::Constant => self.ret.to_string(),
            MemberKind::Module => format!("module {}", self.ret),
        }
    }

    /// Full qualified signature for hover and signature help.
    pub fn format_signature(&self) -> String {
        match self.kind {
            MemberKind::Method | MemberKind::Function => {
                if self.ret == "()" {
                    format!("fn {}.{}({})", self.type_name, self.name, self.params.join(", "))
                } else {
                    format!(
                        "fn {}.{}({}) -> {}",
                        self.type_name,
                        self.name,
                        self.params.join(", "),
                        self.ret
                    )
                }
            }
            MemberKind::Field => format!("(field) {}.{}: {}", self.type_name, self.name, self.ret),
            MemberKind::Constant => {
                format!("const {}.{}: {}", self.type_name, self.name, self.ret)
            }
            MemberKind::Module => format!("module {}", self.ret),
        }
    }
}

/// Canonical completion/documentation entry for a field, method, or module export.
#[derive(Clone, Debug)]
pub struct MemberInfo {
    pub name: String,
    pub detail: String,
    pub doc: Option<String>,
    pub kind: MemberKind,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum MemberKind {
    Function,
    Method,
    Field,
    Constant,
    Module,
}

pub const STD_MODULES: &[ModuleInfo] = &[
    ModuleInfo {
        name: "ad",
        path: "std.ad",
        doc: "Compiler-native forward-mode automatic differentiation (`ad.deriv`, `ad.grad`) preserving SI physical units.",
    },
    ModuleInfo {
        name: "consts",
        path: "std.consts",
        doc: "Physical and fundamental constants with SI units (`G`, `C`, `G_0`, `H`, `HBAR`, `K_B`, `R_GAS`, `E_CHARGE`).",
    },
    ModuleInfo {
        name: "ode",
        path: "std.ode",
        doc: "Ordinary differential equation solvers (`ode.solve`) using adaptive Dormand-Prince RK45 integration.",
    },
    ModuleInfo {
        name: "parallel",
        path: "std.parallel",
        doc: "Data-parallel vector operations (`parallel.map`).",
    },
    ModuleInfo {
        name: "plot",
        path: "std.plot",
        doc: "2D scientific plotting powered by `ruviz` (`plot.figure`), supporting `.svg`, `.png`, `.pdf`, and `.html` export.",
    },
    ModuleInfo {
        name: "signal",
        path: "std.signal",
        doc: "Signal processing primitives (`signal.fft_mag`).",
    },
    ModuleInfo {
        name: "stats",
        path: "std.stats",
        doc: "Descriptive statistics preserving SI physical units (`stats.mean`, `stats.std`).",
    },
];

pub const BUILTIN_CONSTS: &[BuiltinConst] = &[
    BuiltinConst {
        name: "PI",
        ty: "float",
        doc: "Archimedes' constant π ≈ 3.141592653589793.",
    },
    BuiltinConst {
        name: "TAU",
        ty: "float",
        doc: "Full circle constant τ = 2π ≈ 6.283185307179586.",
    },
    BuiltinConst {
        name: "E",
        ty: "float",
        doc: "Euler's number e ≈ 2.718281828459045.",
    },
];

pub const PHYSICAL_CONSTS: &[BuiltinConst] = &[
    BuiltinConst {
        name: "G",
        ty: "float[m^3/(kg*s^2)]",
        doc: "Newtonian constant of gravitation (6.67430e-11 m³/(kg·s²)).",
    },
    BuiltinConst {
        name: "C",
        ty: "float[m/s]",
        doc: "Speed of light in vacuum (299,792,458 m/s).",
    },
    BuiltinConst {
        name: "G_0",
        ty: "float[m/s^2]",
        doc: "Standard acceleration of gravity (9.80665 m/s²).",
    },
    BuiltinConst {
        name: "H",
        ty: "float[J*s]",
        doc: "Planck constant (6.62607015e-34 J·s).",
    },
    BuiltinConst {
        name: "HBAR",
        ty: "float[J*s]",
        doc: "Reduced Planck constant ħ = h / (2π) (1.054571817e-34 J·s).",
    },
    BuiltinConst {
        name: "K_B",
        ty: "float[J/K]",
        doc: "Boltzmann constant (1.380649e-23 J/K).",
    },
    BuiltinConst {
        name: "R_GAS",
        ty: "float[J/(mol*K)]",
        doc: "Molar gas constant (8.314462618 J/(mol·K)).",
    },
    BuiltinConst {
        name: "E_CHARGE",
        ty: "float[A*s]",
        doc: "Elementary charge (1.602176634e-19 C).",
    },
];

pub const BUILTINS: &[BuiltinSig] = &[
    // I/O
    BuiltinSig {
        name: "print",
        params: &["args..."],
        ret: "()",
        doc: "Prints formatted values to standard output followed by a newline.",
        is_global: true,
    },
    BuiltinSig {
        name: "println",
        params: &["args..."],
        ret: "()",
        doc: "Prints formatted values to standard output followed by a newline.",
        is_global: true,
    },
    // Core math & scalar functions
    BuiltinSig {
        name: "abs",
        params: &["x: T"],
        ret: "T",
        doc: "Returns the absolute value (or magnitude for `complex`), preserving physical units.",
        is_global: true,
    },
    BuiltinSig {
        name: "sqrt",
        params: &["x: float[D]"],
        ret: "float[D^(1/2)]",
        doc: "Returns the square root of `x`, halving all physical unit exponents.",
        is_global: true,
    },
    BuiltinSig {
        name: "sin",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the sine of a dimensionless angle `x` in radians.",
        is_global: true,
    },
    BuiltinSig {
        name: "cos",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the cosine of a dimensionless angle `x` in radians.",
        is_global: true,
    },
    BuiltinSig {
        name: "tan",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the tangent of a dimensionless angle `x` in radians.",
        is_global: true,
    },
    BuiltinSig {
        name: "asin",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the inverse sine (arcsin) in radians.",
        is_global: true,
    },
    BuiltinSig {
        name: "acos",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the inverse cosine (arccos) in radians.",
        is_global: true,
    },
    BuiltinSig {
        name: "atan",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the inverse tangent (arctan) in radians.",
        is_global: true,
    },
    BuiltinSig {
        name: "sinh",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the hyperbolic sine of `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "cosh",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the hyperbolic cosine of `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "tanh",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the hyperbolic tangent of `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "exp",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the exponential function `e^x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "ln",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the natural logarithm of `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "log10",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the base-10 logarithm of `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "log2",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the base-2 logarithm of `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "floor",
        params: &["x: float"],
        ret: "float",
        doc: "Returns the largest integer value less than or equal to `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "ceil",
        params: &["x: float"],
        ret: "float",
        doc: "Returns the smallest integer value greater than or equal to `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "round",
        params: &["x: float"],
        ret: "float",
        doc: "Rounds `x` to the nearest integer value.",
        is_global: true,
    },
    BuiltinSig {
        name: "min",
        params: &["v: Vec<T, ?>"],
        ret: "T",
        doc: "Returns the minimum element of vector or matrix `v`.",
        is_global: true,
    },
    BuiltinSig {
        name: "max",
        params: &["v: Vec<T, ?>"],
        ret: "T",
        doc: "Returns the maximum element of vector or matrix `v`.",
        is_global: true,
    },
    // Vector & linear algebra builtins
    BuiltinSig {
        name: "dot",
        params: &["a: Vec<float[D1], N>", "b: Vec<float[D2], N>"],
        ret: "float[D1*D2]",
        doc: "Computes the inner (dot) product of two equal-length vectors.",
        is_global: true,
    },
    BuiltinSig {
        name: "cross",
        params: &["a: Vec<float[D1], 3>", "b: Vec<float[D2], 3>"],
        ret: "Vec<float[D1*D2], 3>",
        doc: "Computes the 3D cross product of two 3-element vectors.",
        is_global: true,
    },
    BuiltinSig {
        name: "norm",
        params: &["v: Vec<float[D], ?>"],
        ret: "float[D]",
        doc: "Computes the Euclidean (L2) norm of vector `v`.",
        is_global: true,
    },
    BuiltinSig {
        name: "sum",
        params: &["v: Vec<T, ?>"],
        ret: "T",
        doc: "Computes the sum of all elements in `v`.",
        is_global: true,
    },
    BuiltinSig {
        name: "linspace",
        params: &["start: float[D]", "stop: float[D]", "n: int"],
        ret: "Vec<float[D], ?>",
        doc: "Returns `n` evenly spaced values between `start` and `stop`.",
        is_global: true,
    },
    BuiltinSig {
        name: "zeros",
        params: &["n: int"],
        ret: "Vec<float, ?>",
        doc: "Allocates a zero-initialized vector of length `n`.",
        is_global: true,
    },
    BuiltinSig {
        name: "ones",
        params: &["n: int"],
        ret: "Vec<float, ?>",
        doc: "Allocates a one-initialized vector of length `n`.",
        is_global: true,
    },
    // Standard library module functions
    BuiltinSig {
        name: "ad.deriv",
        params: &["f: fn(float[X]) -> float[Y]", "x: float[X]"],
        ret: "float[Y/X]",
        doc: "Exact compiler-native forward-mode automatic derivative compiled directly to dual-number MIR.",
        is_global: false,
    },
    BuiltinSig {
        name: "ad.grad",
        params: &["f: fn(Vec<float, N>) -> float", "x: Vec<float, N>"],
        ret: "Vec<float, N>",
        doc: "Vectorized forward-mode gradient of a scalar function with respect to `x`.",
        is_global: false,
    },
    BuiltinSig {
        name: "ode.solve",
        params: &[
            "rhs: fn(float[s], Vec<float, N>) -> Vec<float, N>",
            "y0: Vec<float, N>",
            "t_span: (float[s], float[s])",
        ],
        ret: "OdeSolution",
        doc: "Adaptive Dormand-Prince RK45 ODE integrator returning `OdeSolution` (`sol.t`, `sol.y[i]`).",
        is_global: false,
    },
    BuiltinSig {
        name: "plot.figure",
        params: &["title?: str", "width?: int", "height?: int"],
        ret: "Figure",
        doc: "Creates a 2D scientific figure powered by `ruviz` (exportable to `.svg`, `.png`, `.pdf`, or `.html`).",
        is_global: false,
    },
    BuiltinSig {
        name: "signal.fft_mag",
        params: &["x: Vec<float, ?>"],
        ret: "Vec<float, ?>",
        doc: "Computes the FFT magnitude spectrum of real signal `x`.",
        is_global: false,
    },
    BuiltinSig {
        name: "stats.mean",
        params: &["x: Vec<float[D], ?>"],
        ret: "float[D]",
        doc: "Computes the arithmetic mean of `x`, preserving physical units.",
        is_global: false,
    },
    BuiltinSig {
        name: "stats.std",
        params: &["x: Vec<float[D], ?>"],
        ret: "float[D]",
        doc: "Computes the standard deviation of `x`, preserving physical units.",
        is_global: false,
    },
    BuiltinSig {
        name: "parallel.map",
        params: &["v: Vec<T, ?>", "f: fn(T) -> U"],
        ret: "Vec<U, ?>",
        doc: "Applies `f` to every element of `v` in parallel.",
        is_global: false,
    },
];

pub const TYPE_MEMBERS: &[TypeMemberDef] = &[
    // OdeSolution
    TypeMemberDef {
        type_name: "OdeSolution",
        name: "t",
        params: &[],
        ret: "Vec<float[s], ?>",
        doc: "Adaptive time grid sampled by the ODE solver.",
        kind: MemberKind::Field,
    },
    TypeMemberDef {
        type_name: "OdeSolution",
        name: "y",
        params: &[],
        ret: "Vec<Vec<float, ?>, ?>",
        doc: "State component trajectories; index `sol.y[i]` for state component `i`.",
        kind: MemberKind::Field,
    },
    // Figure
    TypeMemberDef {
        type_name: "Figure",
        name: "line",
        params: &["x: Vec<float, ?>", "y: Vec<float, ?>", "label?: str"],
        ret: "()",
        doc: "Adds a 2D line series to the figure.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "scatter",
        params: &["x: Vec<float, ?>", "y: Vec<float, ?>", "label?: str"],
        ret: "()",
        doc: "Adds a 2D scatter plot series to the figure.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "xlabel",
        params: &["label: str"],
        ret: "()",
        doc: "Sets the x-axis label text.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "ylabel",
        params: &["label: str"],
        ret: "()",
        doc: "Sets the y-axis label text.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "title",
        params: &["title: str"],
        ret: "()",
        doc: "Sets the figure title.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "legend",
        params: &[],
        ret: "()",
        doc: "Displays the plot legend for labeled series.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "size",
        params: &["width: int", "height: int"],
        ret: "()",
        doc: "Sets the output image dimensions in pixels (`width`, `height`, minimum 64×64).",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "show",
        params: &["block?: bool"],
        ret: "()",
        doc: "Opens an interactive plot window (zoom, pan, box-zoom, Esc reset, Cmd/Ctrl+S save PNG) using `sciscript`. Defaults to blocking (`block: true`); pass `false` to return immediately. Open windows are waited on when the script ends and close if the parent process is killed.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "save",
        params: &["path: str"],
        ret: "()",
        doc: "Renders and saves the figure to disk. Output format is chosen by extension: `.svg`, `.png`, `.pdf`, or `.html`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Figure",
        name: "axes",
        params: &[],
        ret: "Axes",
        doc: "Returns the plotting axes handle for this figure.",
        kind: MemberKind::Method,
    },
    // Axes
    TypeMemberDef {
        type_name: "Axes",
        name: "line",
        params: &["x: Vec<float, ?>", "y: Vec<float, ?>", "label?: str"],
        ret: "()",
        doc: "Adds a 2D line series to the axes.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Axes",
        name: "scatter",
        params: &["x: Vec<float, ?>", "y: Vec<float, ?>", "label?: str"],
        ret: "()",
        doc: "Adds a 2D scatter plot series to the axes.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Axes",
        name: "xlabel",
        params: &["label: str"],
        ret: "()",
        doc: "Sets the x-axis label text.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Axes",
        name: "ylabel",
        params: &["label: str"],
        ret: "()",
        doc: "Sets the y-axis label text.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Axes",
        name: "title",
        params: &["title: str"],
        ret: "()",
        doc: "Sets the axes title.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Axes",
        name: "legend",
        params: &[],
        ret: "()",
        doc: "Displays the plot legend for labeled series.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Axes",
        name: "size",
        params: &["width: int", "height: int"],
        ret: "()",
        doc: "Sets the output image dimensions in pixels (`width`, `height`, minimum 64×64).",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Axes",
        name: "show",
        params: &["block?: bool"],
        ret: "()",
        doc: "Opens an interactive plot window (zoom, pan, box-zoom, Esc reset, Cmd/Ctrl+S save PNG) using `sciscript`. Defaults to blocking (`block: true`); pass `false` to return immediately. Open windows are waited on when the script ends and close if the parent process is killed.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Axes",
        name: "save",
        params: &["path: str"],
        ret: "()",
        doc: "Renders and saves the figure to disk. Output format is chosen by extension: `.svg`, `.png`, `.pdf`, or `.html`.",
        kind: MemberKind::Method,
    },
    // Built-in containers & math types
    TypeMemberDef {
        type_name: "Vec",
        name: "len",
        params: &[],
        ret: "int",
        doc: "Returns the number of elements in the vector.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Str",
        name: "len",
        params: &[],
        ret: "int",
        doc: "Returns the length of the string in bytes.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Bytes",
        name: "len",
        params: &[],
        ret: "int",
        doc: "Returns the number of bytes in the buffer.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Mat",
        name: "T",
        params: &[],
        ret: "Mat<T, C, R>",
        doc: "Matrix transpose (swaps rows and columns).",
        kind: MemberKind::Field,
    },
    TypeMemberDef {
        type_name: "Mat",
        name: "H",
        params: &[],
        ret: "Mat<T, C, R>",
        doc: "Hermitian (conjugate) transpose.",
        kind: MemberKind::Field,
    },
    TypeMemberDef {
        type_name: "Mat",
        name: "shape",
        params: &[],
        ret: "(int, int)",
        doc: "Returns the matrix dimensions `(rows, cols)`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Complex",
        name: "re",
        params: &[],
        ret: "float",
        doc: "Real component of the complex number.",
        kind: MemberKind::Field,
    },
    TypeMemberDef {
        type_name: "Complex",
        name: "im",
        params: &[],
        ret: "float",
        doc: "Imaginary component of the complex number.",
        kind: MemberKind::Field,
    },
];

pub fn lookup_builtin(name: &str) -> Option<&'static BuiltinSig> {
    BUILTINS.iter().find(|b| b.name == name)
}

pub fn lookup_module(name: &str) -> Option<&'static ModuleInfo> {
    let canonical = if name == "c" { "consts" } else { name };
    STD_MODULES.iter().find(|m| m.name == canonical)
}

pub fn lookup_const(name: &str) -> Option<&'static BuiltinConst> {
    BUILTIN_CONSTS.iter().find(|c| c.name == name)
}

pub fn lookup_physical_const(name: &str) -> Option<&'static BuiltinConst> {
    PHYSICAL_CONSTS.iter().find(|c| c.name == name)
}

pub fn std_modules() -> &'static [ModuleInfo] {
    STD_MODULES
}

pub fn global_builtins() -> impl Iterator<Item = &'static BuiltinSig> {
    BUILTINS.iter().filter(|b| b.is_global)
}

pub fn builtin_type_key(ty: &Ty) -> Option<&str> {
    match ty {
        Ty::Handle(h) if !h.starts_with("mod:") => Some(h.as_str()),
        Ty::Vec(_, _) => Some("Vec"),
        Ty::Str => Some("Str"),
        Ty::Bytes => Some("Bytes"),
        Ty::Mat(_, _, _) => Some("Mat"),
        Ty::Complex(_) => Some("Complex"),
        _ => None,
    }
}

pub fn lookup_type_member_by_name(type_name: &str, member: &str) -> Option<&'static TypeMemberDef> {
    TYPE_MEMBERS
        .iter()
        .find(|m| m.type_name == type_name && m.name == member)
}

pub fn lookup_type_member(ty: &Ty, member: &str) -> Option<&'static TypeMemberDef> {
    let key = builtin_type_key(ty)?;
    lookup_type_member_by_name(key, member)
}

/// Format markdown hover documentation for any recorded `builtin_refs` key:
/// - Global/module functions (`sin`, `ode.solve`, `plot.figure`, ...)
/// - Type methods & fields (`Figure.save`, `Figure.line`, `OdeSolution.t`, `Vec.len`, ...)
/// - Built-in & physical constants (`PI`, `consts.G`, ...)
/// - Stdlib modules (`mod:plot`, `mod:ode`, ...)
pub fn format_builtin_hover(key: &str) -> String {
    if let Some(sig) = lookup_builtin(key) {
        return format!("```sciscript\n{}\n```\n\n{}", sig.format_signature(), sig.doc);
    }
    if let Some(mod_name) = key.strip_prefix("mod:") {
        if let Some(m) = lookup_module(mod_name) {
            let members = module_members(m.name);
            let mut out = format!("```sciscript\nmodule {}\n```\n\n{}", m.path, m.doc);
            if !members.is_empty() {
                let list: Vec<String> = members.iter().map(|x| format!("`{}`", x.name)).collect();
                out.push_str("\n\nMembers: ");
                out.push_str(&list.join(", "));
            }
            return out;
        }
        return format!("```sciscript\nmodule {mod_name}\n```");
    }
    if let Some(c) = lookup_const(key) {
        return format!("```sciscript\nconst {}: {}\n```\n\n{}", c.name, c.ty, c.doc);
    }
    if let Some(cname) = key
        .strip_prefix("consts.")
        .or_else(|| key.strip_prefix("c."))
    {
        if let Some(c) = lookup_physical_const(cname) {
            return format!(
                "```sciscript\nconst consts.{}: {}\n```\n\n{}",
                c.name, c.ty, c.doc
            );
        }
    }
    if let Some((type_name, member)) = key.split_once('.') {
        if let Some(def) = lookup_type_member_by_name(type_name, member) {
            return format!(
                "```sciscript\n{}\n```\n\n{}",
                def.format_signature(),
                def.doc
            );
        }
    }
    format!("```sciscript\nfn {key}(...)\n```")
}

pub fn module_members(module_name: &str) -> Vec<MemberInfo> {
    if module_name == "std" {
        return STD_MODULES
            .iter()
            .map(|m| MemberInfo {
                name: m.name.to_string(),
                detail: format!("module {}", m.path),
                doc: Some(m.doc.to_string()),
                kind: MemberKind::Module,
            })
            .collect();
    }

    if module_name == "consts" || module_name == "c" {
        return PHYSICAL_CONSTS
            .iter()
            .map(|c| MemberInfo {
                name: c.name.to_string(),
                detail: c.ty.to_string(),
                doc: Some(c.doc.to_string()),
                kind: MemberKind::Constant,
            })
            .collect();
    }

    let prefix = format!("{module_name}.");
    BUILTINS
        .iter()
        .filter_map(|b| {
            let member = b.name.strip_prefix(&prefix)?;
            Some(MemberInfo {
                name: member.to_string(),
                detail: b.format_signature(),
                doc: Some(b.doc.to_string()),
                kind: MemberKind::Function,
            })
        })
        .collect()
}

/// Canonical fields and methods available on a resolved `Ty`.
pub fn type_members(ty: &Ty, checked: &CheckedProgram) -> Vec<MemberInfo> {
    match ty {
        Ty::Struct(sname) => {
            let Some(info) = checked.structs.get(sname) else {
                return Vec::new();
            };
            info.fields
                .iter()
                .map(|(fname, fty)| {
                    let doc = info
                        .field_symbols
                        .get(fname)
                        .and_then(|&sid| checked.symbol(sid).doc.clone());
                    MemberInfo {
                        name: fname.clone(),
                        detail: fty.to_string(),
                        doc,
                        kind: MemberKind::Field,
                    }
                })
                .collect()
        }
        Ty::Handle(h) if h.starts_with("mod:") => {
            let mod_name = h.strip_prefix("mod:").unwrap_or("");
            module_members(mod_name)
        }
        Ty::Complex(d) => {
            let fty = Ty::Float(*d).to_string();
            TYPE_MEMBERS
                .iter()
                .filter(|m| m.type_name == "Complex")
                .map(|m| MemberInfo {
                    name: m.name.to_string(),
                    detail: fty.clone(),
                    doc: Some(m.doc.to_string()),
                    kind: m.kind,
                })
                .collect()
        }
        other => {
            let Some(type_key) = builtin_type_key(other) else {
                return Vec::new();
            };
            TYPE_MEMBERS
                .iter()
                .filter(|m| m.type_name == type_key)
                .map(|m| MemberInfo {
                    name: m.name.to_string(),
                    detail: m.format_detail(),
                    doc: Some(m.doc.to_string()),
                    kind: m.kind,
                })
                .collect()
        }
    }
}
