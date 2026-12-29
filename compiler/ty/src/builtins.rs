//! Registry of core compiler-intrinsic builtins and dynamic query helpers over
//! package-defined modules, types, methods, fields, and constants in `CheckedProgram`.
//!
//! Notice: standard-library packages (`std.plot`, `std.ode`, `std.signal`, `std.stats`,
//! `std.linalg`, `std.rng`, `std.consts`, `std.parallel`, and any user packages) are
//! **NOT** defined here — they live in `.sci` package files and are queried dynamically
//! from `CheckedProgram`.

use crate::{CheckedProgram, Ty};

/// Signature and documentation for a core compiler-intrinsic function.
#[derive(Copy, Clone, Debug)]
pub struct BuiltinSig {
    pub name: &'static str,
    pub params: &'static [&'static str],
    pub ret: &'static str,
    pub doc: &'static str,
    /// True for global builtins (`sin`, `dot`, `print`, ...); false for intrinsic modules (`ad.deriv`).
    pub is_global: bool,
}

impl BuiltinSig {
    pub fn format_signature(&self) -> String {
        if self.ret == "()" {
            format!("fn {}({})", self.name, self.params.join(", "))
        } else {
            format!("fn {}({}) -> {}", self.name, self.params.join(", "), self.ret)
        }
    }
}

/// Owned signature info returned by dynamic lookup (covers both core intrinsics and `.sci` packages).
#[derive(Clone, Debug)]
pub struct ResolvedSig {
    pub label: String,
    pub params: Vec<String>,
    pub doc: String,
}

/// Metadata for a core compiler-intrinsic module (`std.ad`).
#[derive(Copy, Clone, Debug)]
pub struct ModuleInfo {
    pub name: &'static str,
    pub path: &'static str,
    pub doc: &'static str,
}

/// Metadata for a built-in global constant (`PI`, `TAU`, `E`).
#[derive(Copy, Clone, Debug)]
pub struct BuiltinConst {
    pub name: &'static str,
    pub ty: &'static str,
    pub doc: &'static str,
}

/// Definition for a method or field on a primitive built-in type (`Vec`, `Mat`, `Str`, `Bytes`, `Complex`).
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
            MemberKind::Type => format!("type {}", self.ret),
        }
    }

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
            MemberKind::Type => format!("extern type {}.{}", self.type_name, self.name),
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
    Type,
}

/// Compiler-intrinsic modules only (everything else comes from `.sci` package files).
pub const CORE_MODULES: &[ModuleInfo] = &[ModuleInfo {
    name: "ad",
    path: "std.ad",
    doc: "Compiler-native forward-mode automatic differentiation (`ad.deriv`, `ad.grad`) preserving SI physical units.",
}];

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
        name: "hypot",
        params: &["x: float[D]", "y: float[D]"],
        ret: "float[D]",
        doc: "Computes the overflow-safe Euclidean distance `sqrt(x^2 + y^2)`, preserving physical units.",
        is_global: true,
    },
    BuiltinSig {
        name: "atan2",
        params: &["y: float[D]", "x: float[D]"],
        ret: "float",
        doc: "Computes the four-quadrant arctangent of `y / x` in radians (`[-PI, PI]`).",
        is_global: true,
    },
    BuiltinSig {
        name: "cbrt",
        params: &["x: float"],
        ret: "float",
        doc: "Computes the real cube root of `x` (handles negative inputs cleanly).",
        is_global: true,
    },
    BuiltinSig {
        name: "sign",
        params: &["x: float[D]"],
        ret: "float",
        doc: "Returns `-1.0`, `0.0`, or `1.0` indicating the sign of `x`.",
        is_global: true,
    },
    BuiltinSig {
        name: "clamp",
        params: &["x: T", "lo: T", "hi: T"],
        ret: "T",
        doc: "Restricts `x` to the closed interval `[lo, hi]`.",
        is_global: true,
    },
    BuiltinSig {
        name: "min",
        params: &["v: Vec<T, ?>"],
        ret: "T",
        doc: "Returns the minimum element of vector/matrix `v`, or the smaller of two scalars `min(a, b)`.",
        is_global: true,
    },
    BuiltinSig {
        name: "max",
        params: &["v: Vec<T, ?>"],
        ret: "T",
        doc: "Returns the maximum element of vector/matrix `v`, or the larger of two scalars `max(a, b)`.",
        is_global: true,
    },
    BuiltinSig {
        name: "eye",
        params: &["n: int"],
        ret: "Mat<float, ?, ?>",
        doc: "Constructs an `n x n` identity matrix (statically shaped when `n` is a compile-time constant).",
        is_global: true,
    },
    BuiltinSig {
        name: "outer",
        params: &["a: Vec<float[D1], R>", "b: Vec<float[D2], C>"],
        ret: "Mat<float[D1*D2], R, C>",
        doc: "Computes the outer product `M[i, j] = a[i] * b[j]`.",
        is_global: true,
    },
    BuiltinSig {
        name: "diag",
        params: &["x: Vec<T, ?> | Mat<T, ?, ?>"],
        ret: "Mat<T, ?, ?> | Vec<T, ?>",
        doc: "Constructs a diagonal matrix from a vector, or extracts the main diagonal of a matrix as a vector.",
        is_global: true,
    },
    BuiltinSig {
        name: "concat",
        params: &["vecs: Vec<Vec<T, ?>, ?>"],
        ret: "Vec<T, ?>",
        doc: "Concatenates a list of vectors into a single vector.",
        is_global: true,
    },
    BuiltinSig {
        name: "vstack",
        params: &["mats: Vec<Mat<T, ?, ?>, ?>"],
        ret: "Mat<T, ?, ?>",
        doc: "Vertically stacks matrices with matching column counts.",
        is_global: true,
    },
    BuiltinSig {
        name: "hstack",
        params: &["mats: Vec<Mat<T, ?, ?>, ?>"],
        ret: "Mat<T, ?, ?>",
        doc: "Horizontally stacks matrices with matching row counts.",
        is_global: true,
    },
    BuiltinSig {
        name: "block_diag",
        params: &["blocks: Vec<Mat<T, ?, ?>, ?>"],
        ret: "Mat<T, ?, ?>",
        doc: "Assembles a block-diagonal matrix from a list of matrix blocks.",
        is_global: true,
    },
    BuiltinSig {
        name: "enumerate",
        params: &["v: Vec<T, N>"],
        ret: "Vec<(int, T), N>",
        doc: "Pairs each element of `v` with its 0-based index `(i, elem)`.",
        is_global: true,
    },
    BuiltinSig {
        name: "zip",
        params: &["a: Vec<A, ?>", "b: Vec<B, ?>"],
        ret: "Vec<(A, B), ?>",
        doc: "Zips two vectors elementwise up to the shorter length.",
        is_global: true,
    },
    BuiltinSig {
        name: "panic",
        params: &["msg: str = \"\""],
        ret: "!",
        doc: "Aborts execution immediately with a runtime error message (diverging type `!`).",
        is_global: true,
    },
    BuiltinSig {
        name: "Some",
        params: &["value: T"],
        ret: "Option<T>",
        doc: "Wraps a present value in `Option<T>`.",
        is_global: true,
    },
    BuiltinSig {
        name: "Ok",
        params: &["value: T"],
        ret: "Result<T, E>",
        doc: "Wraps a success value in `Result<T, E>`.",
        is_global: true,
    },
    BuiltinSig {
        name: "Err",
        params: &["error: E"],
        ret: "Result<T, E>",
        doc: "Wraps an error value in `Result<T, E>`.",
        is_global: true,
    },
    // Vector & linear algebra intrinsics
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
        doc: "Allocates a zero-initialized vector (`zeros(n)`) or matrix (`zeros(rows, cols)`).",
        is_global: true,
    },
    BuiltinSig {
        name: "ones",
        params: &["n: int"],
        ret: "Vec<float, ?>",
        doc: "Allocates a one-initialized vector (`ones(n)`) or matrix (`ones(rows, cols)`).",
        is_global: true,
    },
    BuiltinSig {
        name: "copy",
        params: &["a: T"],
        ret: "T",
        doc: "Returns a shallow copy of `a`. Allocates a new independent buffer for vectors/matrices, or a new container sharing nested references for structs and tuples.",
        is_global: true,
    },
    BuiltinSig {
        name: "deepcopy",
        params: &["a: T"],
        ret: "T",
        doc: "Returns a deep copy of `a`, recursively duplicating all nested vectors, matrices, tuples, and structs into independent objects.",
        is_global: true,
    },
    // Compiler-intrinsic forward-mode AD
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
        doc: "Exact compiler-native forward-mode gradient of a scalar function with respect to `x`.",
        is_global: false,
    },
    BuiltinSig {
        name: "ad.value_and_deriv",
        params: &["f: fn(float[X]) -> float[Y]", "x: float[X]"],
        ret: "(float[Y], float[Y/X])",
        doc: "Evaluates both `f(x)` and its exact forward-mode derivative `f'(x)` in a single pass.",
        is_global: false,
    },
    BuiltinSig {
        name: "ad.value_and_grad",
        params: &["f: fn(Vec<float, N>) -> float", "x: Vec<float, N>"],
        ret: "(float, Vec<float, N>)",
        doc: "Evaluates both `f(x)` and its exact gradient `grad f(x)`.",
        is_global: false,
    },
    BuiltinSig {
        name: "ad.stop_grad",
        params: &["x: T"],
        ret: "T",
        doc: "Returns `x` unchanged in primal execution while zeroing its tangent during automatic differentiation (useful for implicit differentiation of iterative solvers).",
        is_global: false,
    },
];

/// Members of primitive language types only (package types come from `CheckedProgram`).
pub const TYPE_MEMBERS: &[TypeMemberDef] = &[
    TypeMemberDef {
        type_name: "Vec",
        name: "len",
        params: &[],
        ret: "int",
        doc: "Returns the number of elements in the vector.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Vec",
        name: "is_empty",
        params: &[],
        ret: "bool",
        doc: "Returns `true` if the vector contains zero elements.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Vec",
        name: "push",
        params: &["val: T"],
        ret: "()",
        doc: "Appends `val` to the end of a mutable dynamic-length vector.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Vec",
        name: "pop",
        params: &[],
        ret: "Option<T>",
        doc: "Removes and returns the last element as `Some(val)`, or `None` if empty.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Vec",
        name: "extend",
        params: &["other: Vec<T, ?>"],
        ret: "()",
        doc: "Appends all elements from `other` onto this mutable dynamic-length vector.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Vec",
        name: "clear",
        params: &[],
        ret: "()",
        doc: "Removes all elements from a mutable dynamic-length vector.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Vec",
        name: "insert",
        params: &["idx: int", "val: T"],
        ret: "()",
        doc: "Inserts `val` at index `idx` in a mutable dynamic-length vector.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Vec",
        name: "remove",
        params: &["idx: int"],
        ret: "T",
        doc: "Removes and returns the element at index `idx` from a mutable dynamic-length vector.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Vec",
        name: "reverse",
        params: &[],
        ret: "()",
        doc: "Reverses the elements of a mutable vector in place.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Option",
        name: "is_some",
        params: &[],
        ret: "bool",
        doc: "Returns `true` if the option is `Some(_)`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Option",
        name: "is_none",
        params: &[],
        ret: "bool",
        doc: "Returns `true` if the option is `None`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Option",
        name: "unwrap",
        params: &[],
        ret: "T",
        doc: "Returns the contained `Some` value, or panics if `None`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Option",
        name: "expect",
        params: &["msg: str"],
        ret: "T",
        doc: "Returns the contained `Some` value, or panics with `msg` if `None`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Option",
        name: "unwrap_or",
        params: &["default: T"],
        ret: "T",
        doc: "Returns the contained `Some` value or `default` if `None`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Result",
        name: "is_ok",
        params: &[],
        ret: "bool",
        doc: "Returns `true` if the result is `Ok(_)`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Result",
        name: "is_err",
        params: &[],
        ret: "bool",
        doc: "Returns `true` if the result is `Err(_)`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Result",
        name: "unwrap",
        params: &[],
        ret: "T",
        doc: "Returns the contained `Ok` value, or panics if `Err`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Result",
        name: "expect",
        params: &["msg: str"],
        ret: "T",
        doc: "Returns the contained `Ok` value, or panics with `msg` if `Err`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Result",
        name: "unwrap_or",
        params: &["default: T"],
        ret: "T",
        doc: "Returns the contained `Ok` value or `default` if `Err`.",
        kind: MemberKind::Method,
    },
    TypeMemberDef {
        type_name: "Result",
        name: "unwrap_err",
        params: &[],
        ret: "E",
        doc: "Returns the contained `Err` value, or panics if `Ok`.",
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
        type_name: "Str",
        name: "is_empty",
        params: &[],
        ret: "bool",
        doc: "Returns `true` if the string has length zero.",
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

pub fn lookup_const(name: &str) -> Option<&'static BuiltinConst> {
    BUILTIN_CONSTS.iter().find(|c| c.name == name)
}

pub fn global_builtins() -> impl Iterator<Item = &'static BuiltinSig> {
    BUILTINS.iter().filter(|b| b.is_global)
}

pub fn builtin_type_key(ty: &Ty) -> Option<&str> {
    match ty {
        Ty::Handle(h) if !h.starts_with("mod:") => Some(h.as_str()),
        Ty::Struct(s) | Ty::Enum(s) => Some(s.as_str()),
        Ty::Vec(_, _) => Some("Vec"),
        Ty::Option(_) => Some("Option"),
        Ty::Result(_, _) => Some("Result"),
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

/// Resolve a callable signature from either core intrinsics or loaded `.sci` packages.
pub fn resolve_callable_sig(name: &str, checked: &CheckedProgram) -> Option<ResolvedSig> {
    if let Some(sig) = lookup_builtin(name) {
        return Some(ResolvedSig {
            label: sig.format_signature(),
            params: sig.params.iter().map(|s| s.to_string()).collect(),
            doc: sig.doc.to_string(),
        });
    }
    if let Some((mod_name, fn_name)) = name.split_once('.') {
        if let Some(m) = checked.resolve_module(mod_name) {
            if let Some(c) = m.functions.get(fn_name) {
                let qualified = format!("{}.{}", m.name, fn_name);
                return Some(ResolvedSig {
                    label: c.format_signature(&qualified),
                    params: c.format_params(),
                    doc: c.doc.clone().unwrap_or_default(),
                });
            }
        }
    } else if let Some(c) = checked.extern_fns.get(name) {
        return Some(ResolvedSig {
            label: c.format_signature(name),
            params: c.format_params(),
            doc: c.doc.clone().unwrap_or_default(),
        });
    }
    None
}

/// Resolve a method or enum variant constructor signature on a type from loaded `.sci` packages/user `impl`s or primitive intrinsics.
pub fn resolve_method_sig(ty: &Ty, method: &str, checked: &CheckedProgram) -> Option<ResolvedSig> {
    if let Ty::Handle(h) = ty {
        if let Some(tname) = h.strip_prefix("type:") {
            if let Some(einfo) = checked.enums.get(tname) {
                if let Some(vinfo) = einfo.variants.get(method) {
                    let params: Vec<String> = vinfo
                        .fields
                        .iter()
                        .enumerate()
                        .map(|(i, (fname, fty))| match fname {
                            Some(n) => format!("{n}: {fty}"),
                            None => format!("arg{i}: {fty}"),
                        })
                        .collect();
                    let label = format!("{tname}.{method}({}) -> {tname}", params.join(", "));
                    return Some(ResolvedSig {
                        label,
                        params,
                        doc: vinfo.doc.clone().unwrap_or_default(),
                    });
                }
            }
            if let Some(c) = checked.lookup_method(tname, method) {
                let qualified = format!("{tname}.{method}");
                return Some(ResolvedSig {
                    label: c.format_signature(&qualified),
                    params: c.format_params(),
                    doc: c.doc.clone().unwrap_or_default(),
                });
            }
            return None;
        }
    }
    let key = builtin_type_key(ty)?;
    if let Some(c) = checked.lookup_method(key, method) {
        let qualified = format!("{key}.{method}");
        return Some(ResolvedSig {
            label: c.format_signature(&qualified),
            params: c.format_params(),
            doc: c.doc.clone().unwrap_or_default(),
        });
    }
    let def = lookup_type_member_by_name(key, method)?;
    Some(ResolvedSig {
        label: def.format_signature(),
        params: def.params.iter().map(|s| s.to_string()).collect(),
        doc: def.doc.to_string(),
    })
}

/// Check whether `name` is a known module (either a core intrinsic module or a loaded `.sci` package).
pub fn is_known_module(name: &str, checked: &CheckedProgram) -> bool {
    CORE_MODULES.iter().any(|m| m.name == name) || checked.resolve_module(name).is_some()
}

/// All modules available in the program (core intrinsic modules + all loaded `.sci` packages).
pub fn all_modules(checked: &CheckedProgram) -> Vec<MemberInfo> {
    let mut out: Vec<MemberInfo> = CORE_MODULES
        .iter()
        .map(|m| MemberInfo {
            name: m.name.to_string(),
            detail: format!("module {}", m.path),
            doc: Some(m.doc.to_string()),
            kind: MemberKind::Module,
        })
        .collect();
    for m in checked.modules.values() {
        out.push(MemberInfo {
            name: m.name.clone(),
            detail: format!("module {}", m.full_path()),
            doc: m.doc.clone(),
            kind: MemberKind::Module,
        });
    }
    out
}

/// Format markdown hover documentation for any recorded `builtin_refs` key:
/// - Global/module functions (`sin`, `ad.deriv`, `ode.solve`, `plot.figure`, ...)
/// - Type methods & fields (`Figure.save`, `OdeSolution.t`, `Vec.len`, ...)
/// - Built-in & package constants (`PI`, `consts.G`, ...)
/// - Modules (`mod:plot`, `mod:ode`, `mod:ad`, ...)
pub fn format_hover(key: &str, checked: &CheckedProgram) -> String {
    if let Some(sig) = lookup_builtin(key) {
        return format!("```sciscript\n{}\n```\n\n{}", sig.format_signature(), sig.doc);
    }
    if let Some(mod_name) = key.strip_prefix("mod:") {
        if let Some(m) = CORE_MODULES.iter().find(|m| m.name == mod_name) {
            let members = module_members(m.name, checked);
            let mut out = format!("```sciscript\nmodule {}\n```\n\n{}", m.path, m.doc);
            if !members.is_empty() {
                let list: Vec<String> = members.iter().map(|x| format!("`{}`", x.name)).collect();
                out.push_str("\n\nMembers: ");
                out.push_str(&list.join(", "));
            }
            return out;
        }
        if let Some(m) = checked.resolve_module(mod_name) {
            let members = module_members(&m.name, checked);
            let doc = m.doc.as_deref().unwrap_or("");
            let mut out = if doc.is_empty() {
                format!("```sciscript\nmodule {}\n```", m.full_path())
            } else {
                format!("```sciscript\nmodule {}\n```\n\n{doc}", m.full_path())
            };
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
    if let Some((prefix, member)) = key.split_once('.') {
        // 1. Loaded package module function or constant (`plot.figure`, `consts.G`, ...)
        if let Some(m) = checked.resolve_module(prefix) {
            if let Some(f) = m.functions.get(member) {
                let sig = f.format_signature(&format!("{}.{}", m.name, member));
                return match &f.doc {
                    Some(d) if !d.is_empty() => format!("```sciscript\n{sig}\n```\n\n{d}"),
                    _ => format!("```sciscript\n{sig}\n```"),
                };
            }
            if let Some(c) = m.consts.get(member) {
                let head = format!("const {}.{}: {}", m.name, c.name, c.ty);
                return match &c.doc {
                    Some(d) if !d.is_empty() => format!("```sciscript\n{head}\n```\n\n{d}"),
                    _ => format!("```sciscript\n{head}\n```"),
                };
            }
            if m.exported_types.iter().any(|t| t == member) {
                let (kind_kw, doc) = if let Some(sinfo) = checked.structs.get(member) {
                    ("struct", checked.symbol(sinfo.symbol_id).doc.as_deref())
                } else if let Some(einfo) = checked.enums.get(member) {
                    ("enum", checked.symbol(einfo.symbol_id).doc.as_deref())
                } else if let Some((_, asym)) = m.type_aliases.get(member) {
                    ("type", checked.symbol(*asym).doc.as_deref())
                } else {
                    (
                        "extern type",
                        checked.extern_types.get(member).and_then(|et| et.doc.as_deref()),
                    )
                };
                let head = format!("{kind_kw} {}.{}", m.name, member);
                return match doc {
                    Some(d) if !d.is_empty() => format!("```sciscript\n{head}\n```\n\n{d}"),
                    _ => format!("```sciscript\n{head}\n```"),
                };
            }
        }
        // 2. Package / user `impl` method (`Figure.save`, `Axes.show`, ...)
        if let Some(c) = checked.lookup_method(prefix, member) {
            let sig = c.format_signature(&format!("{prefix}.{member}"));
            return match &c.doc {
                Some(d) if !d.is_empty() => format!("```sciscript\n{sig}\n```\n\n{d}"),
                _ => format!("```sciscript\n{sig}\n```"),
            };
        }
        // 3. `extern type` field (`OdeSolution.t`, `OdeSolution.y`, ...)
        if let Some(f) = checked.lookup_extern_field(prefix, member) {
            let head = format!("(field) {prefix}.{}: {}", f.name, f.ty);
            return match &f.doc {
                Some(d) if !d.is_empty() => format!("```sciscript\n{head}\n```\n\n{d}"),
                _ => format!("```sciscript\n{head}\n```"),
            };
        }
        // 4. Primitive intrinsic type member (`Vec.len`, `Mat.T`, ...)
        if let Some(def) = lookup_type_member_by_name(prefix, member) {
            return format!(
                "```sciscript\n{}\n```\n\n{}",
                def.format_signature(),
                def.doc
            );
        }
    }
    format!("```sciscript\nfn {key}(...)\n```")
}

pub fn module_members(module_name: &str, checked: &CheckedProgram) -> Vec<MemberInfo> {
    if module_name == "std" {
        let mut out: Vec<MemberInfo> = CORE_MODULES
            .iter()
            .map(|m| MemberInfo {
                name: m.name.to_string(),
                detail: format!("module {}", m.path),
                doc: Some(m.doc.to_string()),
                kind: MemberKind::Module,
            })
            .collect();
        for m in checked.modules.values() {
            if m.path.first().map(String::as_str) == Some("std") {
                out.push(MemberInfo {
                    name: m.name.clone(),
                    detail: format!("module {}", m.full_path()),
                    doc: m.doc.clone(),
                    kind: MemberKind::Module,
                });
            }
        }
        return out;
    }

    if let Some(m) = checked.resolve_module(module_name) {
        let mut out = Vec::new();
        for (fname, f) in &m.functions {
            out.push(MemberInfo {
                name: fname.clone(),
                detail: f.format_signature(&format!("{}.{}", m.name, fname)),
                doc: f.doc.clone(),
                kind: MemberKind::Function,
            });
        }
        for (cname, c) in &m.consts {
            out.push(MemberInfo {
                name: cname.clone(),
                detail: c.ty.to_string(),
                doc: c.doc.clone(),
                kind: MemberKind::Constant,
            });
        }
        for tname in &m.exported_types {
            let (detail, doc) = if let Some(sinfo) = checked.structs.get(tname) {
                (
                    format!("struct {}.{}", m.name, tname),
                    checked.symbol(sinfo.symbol_id).doc.clone(),
                )
            } else if let Some(einfo) = checked.enums.get(tname) {
                (
                    format!("enum {}.{}", m.name, tname),
                    checked.symbol(einfo.symbol_id).doc.clone(),
                )
            } else if let Some((aty, asym)) = m.type_aliases.get(tname) {
                (
                    format!("type {}.{} = {aty}", m.name, tname),
                    checked.symbol(*asym).doc.clone(),
                )
            } else {
                (
                    format!("extern type {}.{}", m.name, tname),
                    checked.extern_types.get(tname).and_then(|et| et.doc.clone()),
                )
            };
            out.push(MemberInfo {
                name: tname.clone(),
                detail,
                doc,
                kind: MemberKind::Type,
            });
        }
        return out;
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
            let mut out = Vec::new();
            if let Some(info) = checked.structs.get(sname) {
                for (fname, fty) in &info.fields {
                    let doc = info
                        .field_symbols
                        .get(fname)
                        .and_then(|&sid| checked.symbol(sid).doc.clone());
                    out.push(MemberInfo {
                        name: fname.clone(),
                        detail: fty.to_string(),
                        doc,
                        kind: MemberKind::Field,
                    });
                }
            }
            if let Some(methods) = checked.methods.get(sname) {
                for (mname, m) in methods {
                    if m.is_static {
                        continue;
                    }
                    out.push(MemberInfo {
                        name: mname.clone(),
                        detail: m.format_detail(),
                        doc: m.doc.clone(),
                        kind: MemberKind::Method,
                    });
                }
            }
            out
        }
        Ty::Enum(ename) => {
            let mut out = Vec::new();
            if let Some(methods) = checked.methods.get(ename) {
                for (mname, m) in methods {
                    if m.is_static {
                        continue;
                    }
                    out.push(MemberInfo {
                        name: mname.clone(),
                        detail: m.format_detail(),
                        doc: m.doc.clone(),
                        kind: MemberKind::Method,
                    });
                }
            }
            out
        }
        Ty::Handle(h) if h.starts_with("mod:") => {
            let mod_name = h.strip_prefix("mod:").unwrap_or("");
            module_members(mod_name, checked)
        }
        Ty::Handle(h) if h.starts_with("type:") => {
            let tname = h.strip_prefix("type:").unwrap_or("");
            let mut out = Vec::new();
            if let Some(einfo) = checked.enums.get(tname) {
                for (vname, vinfo) in &einfo.variants {
                    let detail = if vinfo.fields.is_empty() {
                        tname.to_string()
                    } else {
                        let fs: Vec<String> = vinfo
                            .fields
                            .iter()
                            .map(|(fn_, ft)| match fn_ {
                                Some(n) => format!("{n}: {ft}"),
                                None => ft.to_string(),
                            })
                            .collect();
                        format!("({}) -> {tname}", fs.join(", "))
                    };
                    out.push(MemberInfo {
                        name: vname.clone(),
                        detail,
                        doc: vinfo.doc.clone(),
                        kind: MemberKind::Constant,
                    });
                }
            }
            if let Some(methods) = checked.methods.get(tname) {
                for (mname, m) in methods {
                    if m.is_static {
                        out.push(MemberInfo {
                            name: mname.clone(),
                            detail: m.format_detail(),
                            doc: m.doc.clone(),
                            kind: MemberKind::Function,
                        });
                    }
                }
            }
            out
        }
        Ty::Handle(h) => {
            let mut out = Vec::new();
            if let Some(et) = checked.extern_types.get(h) {
                for (fname, f) in &et.fields {
                    out.push(MemberInfo {
                        name: fname.clone(),
                        detail: f.ty.to_string(),
                        doc: f.doc.clone(),
                        kind: MemberKind::Field,
                    });
                }
            }
            if let Some(methods) = checked.methods.get(h) {
                for (mname, m) in methods {
                    if m.is_static {
                        continue;
                    }
                    out.push(MemberInfo {
                        name: mname.clone(),
                        detail: m.format_detail(),
                        doc: m.doc.clone(),
                        kind: MemberKind::Method,
                    });
                }
            }
            out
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
