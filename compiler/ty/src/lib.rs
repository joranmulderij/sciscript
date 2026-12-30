//! Strict static typechecker, bidirectional type inference, compile-time physical
//! dimension checker, exact static shape checker (no dependent shape arithmetic),
//! canonical builtin/stdlib registry, and full lexical symbol/reference index for LSP.

pub mod builtins;

use indexmap::IndexMap;
use sciscript_ast::*;
use sciscript_diag::{DiagBag, Diagnostic};
use sciscript_span::Span;
use sciscript_units::{Dimension, Ratio, ResolvedUnit, UnitRegistry, UnitScale};
use std::collections::HashSet;
use std::fmt;
use std::path::PathBuf;

/// Copyable short identifier for generic const-dimension parameters (e.g. `N`, `M`, `R`, `C`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct DimParamName {
    bytes: [u8; 16],
    len: u8,
}

impl DimParamName {
    pub fn new(s: &str) -> Self {
        let mut bytes = [0u8; 16];
        let n = s.len().min(16);
        bytes[..n].copy_from_slice(&s.as_bytes()[..n]);
        Self {
            bytes,
            len: n as u8,
        }
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("N")
    }
}

/// Static or dynamic axis size (exact identity only; no type-level arithmetic).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum ShapeDim {
    Const(usize),
    Dynamic,
    Param(DimParamName),
}

impl ShapeDim {
    /// Symmetric compatibility check for binary operators (e.g. `Vec<float, 3> + Vec<float, ?>`):
    /// two fixed dimensions must match; dynamic `?` is checked at runtime.
    pub fn compatible(self, other: Self) -> bool {
        match (self, other) {
            (ShapeDim::Const(a), ShapeDim::Const(b)) => a == b,
            (ShapeDim::Param(a), ShapeDim::Param(b)) => a == b,
            _ => true,
        }
    }

    /// Directional shape assignability: can a value of axis `got` be passed where `self` is expected?
    /// - `Dynamic` (`?`) accepts any axis (widening: `Vec<float, 3>` -> `Vec<float, ?>`).
    /// - `Const(a)` accepts ONLY `Const(a)` (narrowing `?` -> `Const(a)` is rejected statically!).
    /// - `Param(a)` accepts ONLY `Param(a)`.
    pub fn accepts(self, got: Self) -> bool {
        match (self, got) {
            (ShapeDim::Dynamic, _) => true,
            (ShapeDim::Const(a), ShapeDim::Const(b)) => a == b,
            (ShapeDim::Param(a), ShapeDim::Param(b)) => a == b,
            _ => false,
        }
    }

    /// Join two compatible dimensions (e.g. across `if`/`else` or `match` branches).
    /// Widens to `Dynamic` if either side is `Dynamic`.
    pub fn join(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            ShapeDim::Dynamic
        }
    }

    pub fn refine(self, other: Self) -> Self {
        match (self, other) {
            (ShapeDim::Const(a), ShapeDim::Const(b)) if a == b => ShapeDim::Const(a),
            (ShapeDim::Param(a), ShapeDim::Param(b)) if a == b => ShapeDim::Param(a),
            _ => ShapeDim::Dynamic,
        }
    }
}

impl fmt::Display for ShapeDim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShapeDim::Const(n) => write!(f, "{n}"),
            ShapeDim::Dynamic => write!(f, "?"),
            ShapeDim::Param(p) => write!(f, "{}", p.as_str()),
        }
    }
}

/// Core SciScript static types (`int`, `float`, `complex`, `bool`, `str`, `bytes`).
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum Ty {
    Int,
    Float(Dimension),
    Complex(Dimension),
    /// Generic dimension-polymorphic float (`float[D]` from `<dim D>`).
    DimFloat(String),
    /// Generic type parameter (`T`, `U`, ...).
    TypeParam(String),
    Bool,
    Str,
    Bytes,
    Unit,
    Never,
    Option(Box<Ty>),
    Result(Box<Ty>, Box<Ty>),
    Vec(Box<Ty>, ShapeDim),
    Mat(Box<Ty>, ShapeDim, ShapeDim),
    Tuple(Vec<Ty>),
    Struct(String),
    Enum(String),
    Fn {
        params: Vec<Ty>,
        param_muts: Vec<bool>,
        ret: Box<Ty>,
    },
    /// Opaque `extern type` handles (defined in SciScript packages) or module handles (`mod:<name>`).
    Handle(String),
    /// Poison type to suppress cascading diagnostics after an earlier error
    Error,
}

impl Ty {
    pub fn float_dimless() -> Self {
        Ty::Float(Dimension::DIMENSIONLESS)
    }

    pub fn complex_dimless() -> Self {
        Ty::Complex(Dimension::DIMENSIONLESS)
    }

    pub fn is_numeric(&self) -> bool {
        matches!(self, Ty::Int | Ty::Float(_) | Ty::Complex(_))
    }

    pub fn is_float_or_complex(&self) -> bool {
        matches!(self, Ty::Float(_) | Ty::Complex(_))
    }

    pub fn elem_dim(&self) -> Option<Dimension> {
        match self {
            Ty::Float(d) | Ty::Complex(d) => Some(*d),
            Ty::Vec(inner, _) | Ty::Mat(inner, _, _) => inner.elem_dim(),
            _ => None,
        }
    }

    pub fn is_numeric_container(&self) -> bool {
        match self {
            Ty::Vec(e, _) | Ty::Mat(e, _, _) => e.is_numeric(),
            _ => false,
        }
    }

    /// True for heap-backed reference types whose interior can be mutated in place.
    pub fn is_mutable_ref(&self) -> bool {
        match self {
            Ty::Vec(_, _) | Ty::Mat(_, _, _) | Ty::Struct(_) => true,
            Ty::Tuple(ts) => ts.iter().any(Ty::is_mutable_ref),
            Ty::Option(inner) => inner.is_mutable_ref(),
            Ty::Result(ok, err) => ok.is_mutable_ref() || err.is_mutable_ref(),
            _ => false,
        }
    }

    pub fn with_dim(&self, d: Dimension) -> Self {
        match self {
            Ty::Float(_) => Ty::Float(d),
            Ty::Complex(_) => Ty::Complex(d),
            Ty::Int => Ty::Float(d),
            Ty::Vec(inner, n) => Ty::Vec(Box::new(inner.with_dim(d)), *n),
            Ty::Mat(inner, r, c) => Ty::Mat(Box::new(inner.with_dim(d)), *r, *c),
            other => other.clone(),
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::Int => write!(f, "int"),
            Ty::Float(d) if d.is_dimensionless() => write!(f, "float"),
            Ty::Float(d) => write!(f, "float[{d}]"),
            Ty::Complex(d) if d.is_dimensionless() => write!(f, "complex"),
            Ty::Complex(d) => write!(f, "complex[{d}]"),
            Ty::DimFloat(d) => write!(f, "float[{d}]"),
            Ty::TypeParam(n) => write!(f, "{n}"),
            Ty::Bool => write!(f, "bool"),
            Ty::Str => write!(f, "str"),
            Ty::Bytes => write!(f, "bytes"),
            Ty::Unit => write!(f, "()"),
            Ty::Never => write!(f, "!"),
            Ty::Option(inner) => write!(f, "Option<{inner}>"),
            Ty::Result(ok, err) => write!(f, "Result<{ok}, {err}>"),
            Ty::Vec(e, n) => write!(f, "Vec<{e}, {n}>"),
            Ty::Mat(e, r, c) => write!(f, "Mat<{e}, {r}, {c}>"),
            Ty::Tuple(ts) => {
                write!(f, "(")?;
                for (i, t) in ts.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{t}")?;
                }
                write!(f, ")")
            }
            Ty::Struct(name) | Ty::Enum(name) => write!(f, "{name}"),
            Ty::Fn {
                params,
                param_muts,
                ret,
            } => {
                write!(f, "fn(")?;
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    if param_muts.get(i).copied().unwrap_or(false) {
                        write!(f, "mut ")?;
                    }
                    write!(f, "{p}")?;
                }
                write!(f, ") -> {ret}")
            }
            Ty::Handle(name) => write!(f, "{name}"),
            Ty::Error => write!(f, "<error>"),
        }
    }
}

// ============================================================================
// Symbol & Reference Index (Powers Rename, Go-to-Def, References, Outline, Inlay Hints)
// ============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct SymbolId(pub u32);

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum SymbolKind {
    Function,
    Method,
    Struct,
    Enum,
    EnumVariant,
    Variable,
    Parameter,
    Field,
    Const,
    Unit,
    TypeAlias,
    Module,
}

/// Cross-file definition origin for symbols imported from another `.sci` package/module.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct SymbolOrigin {
    /// Canonical module name (e.g. `"model"`, `"elements"`, `"plot"`).
    pub module: String,
    /// Filesystem path of the defining `.sci` file when loaded from disk (`None` for embedded stdlib).
    pub file_path: Option<PathBuf>,
    /// Exact byte span of the symbol's identifier name in its defining file (`Span::DUMMY` for modules).
    pub def_span: Span,
}

#[derive(Clone, Debug)]
pub struct SymbolDef {
    pub id: SymbolId,
    pub name: String,
    pub kind: SymbolKind,
    /// Exact span of the identifier name in the current file (`Span::DUMMY` if imported).
    pub def_span: Span,
    /// Full span of the enclosing declaration in the current file (`Span::DUMMY` if imported).
    pub full_span: Span,
    /// Cross-file definition origin when this symbol comes from an imported package.
    pub origin: Option<SymbolOrigin>,
    pub ty: Ty,
    pub mutable: bool,
    pub is_test: bool,
    pub container: Option<String>,
    pub doc: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SymbolRef {
    pub symbol: SymbolId,
    pub span: Span,
    pub is_write: bool,
}

#[derive(Clone, Debug)]
pub struct CallEdge {
    pub caller: SymbolId,
    pub callee: SymbolId,
    pub call_span: Span,
}

#[derive(Clone, Debug)]
pub struct InlayHintInfo {
    /// Byte offset right after the bound identifier where `: Type` appears.
    pub offset: u32,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct StructInfo {
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub base_name: Option<String>,
    pub type_args: Vec<Ty>,
    pub fields: IndexMap<String, Ty>,
    pub field_symbols: IndexMap<String, SymbolId>,
    pub required_fields: Vec<String>,
    pub symbol_id: SymbolId,
}

#[derive(Clone, Debug)]
pub struct EnumVariantInfo {
    pub name: String,
    pub index: usize,
    pub fields: Vec<(Option<String>, Ty)>,
    pub span: Span,
    pub symbol_id: SymbolId,
    pub doc: Option<String>,
}

#[derive(Clone, Debug)]
pub struct EnumInfo {
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub base_name: Option<String>,
    pub type_args: Vec<Ty>,
    pub variants: IndexMap<String, EnumVariantInfo>,
    pub symbol_id: SymbolId,
}

#[derive(Clone, Debug)]
pub struct FnInfo {
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub params: Vec<(String, Ty)>,
    pub param_muts: Vec<bool>,
    pub required_params: usize,
    pub ret: Ty,
    pub symbol_id: Option<SymbolId>,
    pub doc: Option<String>,
}

/// ABI-backed field metadata on an `extern type` (e.g. `@get("sym")` or `@index_get("sym")`).
#[derive(Clone, Debug)]
pub struct ExternFieldInfo {
    pub name: String,
    pub ty: Ty,
    pub doc: Option<String>,
    pub getter_sym: Option<String>,
    pub index_getter_sym: Option<String>,
    pub symbol_id: Option<SymbolId>,
}

/// Opaque type declared via `extern type Name` in a SciScript package or program.
#[derive(Clone, Debug)]
pub struct ExternTypeInfo {
    pub name: String,
    pub doc: Option<String>,
    pub fields: IndexMap<String, ExternFieldInfo>,
    /// Optional C-ABI destructor symbol specified via `@drop("sym")`.
    pub drop_sym: Option<String>,
    pub symbol_id: Option<SymbolId>,
}

/// Parameter metadata for package functions, `extern fn`s, and `impl` methods.
#[derive(Clone, Debug)]
pub struct ParamInfo {
    pub name: String,
    pub name_span: Span,
    pub ty: Ty,
    pub is_mut: bool,
    pub has_default: bool,
}

impl ParamInfo {
    pub fn format_param(&self) -> String {
        let m = if self.is_mut { "mut " } else { "" };
        if self.has_default {
            format!("{m}{}?: {}", self.name, self.ty)
        } else {
            format!("{m}{}: {}", self.name, self.ty)
        }
    }
}

/// Signature & documentation metadata for a package function, `extern fn`, or `impl` method.
#[derive(Clone, Debug)]
pub struct CallableInfo {
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub params: Vec<ParamInfo>,
    pub required_params: usize,
    pub ret: Ty,
    pub doc: Option<String>,
    pub extern_symbol: Option<String>,
    /// True for associated/static `impl` methods that do not take `self` (e.g. `Counter.new`).
    pub is_static: bool,
    /// True when the `self` receiver parameter is declared `mut self`.
    pub self_is_mut: bool,
    pub symbol_id: Option<SymbolId>,
}

impl CallableInfo {
    pub fn format_params(&self) -> Vec<String> {
        self.params.iter().map(|p| p.format_param()).collect()
    }

    pub fn format_signature(&self, qualified_name: &str) -> String {
        let ps = self.format_params().join(", ");
        if self.ret == Ty::Unit {
            format!("fn {qualified_name}({ps})")
        } else {
            format!("fn {qualified_name}({ps}) -> {}", self.ret)
        }
    }

    pub fn format_detail(&self) -> String {
        let ps = self.format_params().join(", ");
        if self.ret == Ty::Unit {
            format!("fn({ps})")
        } else {
            format!("fn({ps}) -> {}", self.ret)
        }
    }
}

/// Exported constant defined in a SciScript package (`pub const`).
#[derive(Clone, Debug)]
pub struct ModuleConstInfo {
    pub name: String,
    pub ty: Ty,
    pub doc: Option<String>,
}

/// Static-dispatch trait declaration (`trait Foo { fn bar(self, ...) -> ... }`).
#[derive(Clone, Debug)]
pub struct TraitInfo {
    pub name: String,
    pub methods: IndexMap<String, CallableInfo>,
    pub doc: Option<String>,
    pub span: Span,
}

/// Loaded SciScript package/module metadata (populated purely from `.sci` package ASTs).
#[derive(Clone, Debug)]
pub struct ModuleDefInfo {
    pub path: Vec<String>,
    pub name: String,
    pub doc: Option<String>,
    pub source_path: Option<PathBuf>,
    pub symbol_id: SymbolId,
    pub functions: IndexMap<String, CallableInfo>,
    pub fn_symbols: IndexMap<String, SymbolId>,
    pub consts: IndexMap<String, ModuleConstInfo>,
    pub const_symbols: IndexMap<String, SymbolId>,
    pub exported_types: Vec<String>,
    pub type_symbols: IndexMap<String, SymbolId>,
    pub type_aliases: IndexMap<String, (Ty, SymbolId)>,
}

impl ModuleDefInfo {
    pub fn full_path(&self) -> String {
        self.path.join(".")
    }
}

/// Complete result of static analysis: symbol tables, per-span inferred types,
/// lexical definitions/references, inlay hints, loaded package metadata, and unit scales.
#[derive(Clone, Debug)]
pub struct CheckedProgram {
    pub structs: IndexMap<String, StructInfo>,
    pub enums: IndexMap<String, EnumInfo>,
    pub traits: IndexMap<String, TraitInfo>,
    pub trait_impls: HashSet<(String, String)>,
    pub functions: IndexMap<String, FnInfo>,
    pub extern_types: IndexMap<String, ExternTypeInfo>,
    pub extern_fns: IndexMap<String, CallableInfo>,
    pub methods: IndexMap<String, IndexMap<String, CallableInfo>>,
    pub modules: IndexMap<String, ModuleDefInfo>,
    pub module_aliases: IndexMap<String, String>,
    pub units: UnitRegistry,
    pub expr_types: IndexMap<(u32, u32), Ty>,
    pub unit_scales: IndexMap<(u32, u32), UnitScale>,
    pub pkg_expr_types: IndexMap<String, IndexMap<(u32, u32), Ty>>,
    pub pkg_unit_scales: IndexMap<String, IndexMap<(u32, u32), UnitScale>>,
    pub symbols: Vec<SymbolDef>,
    pub refs: Vec<SymbolRef>,
    pub inlay_hints: Vec<InlayHintInfo>,
    pub calls: Vec<CallEdge>,
    /// Spans of builtin or package functions / methods / fields (e.g. `print`, `cos`, `ode.solve`)
    pub builtin_refs: Vec<(Span, String)>,
    /// Spans of string literals (so hover skips plain prose text outside `${...}` interpolations)
    pub string_spans: Vec<Span>,
}

impl CheckedProgram {
    pub fn resolve_module(&self, name: &str) -> Option<&ModuleDefInfo> {
        let canonical = self
            .module_aliases
            .get(name)
            .map(String::as_str)
            .unwrap_or(name);
        self.modules.get(canonical)
    }

    pub fn lookup_method(&self, type_name: &str, method: &str) -> Option<&CallableInfo> {
        self.methods.get(type_name)?.get(method)
    }

    pub fn lookup_extern_field(&self, type_name: &str, field: &str) -> Option<&ExternFieldInfo> {
        self.extern_types.get(type_name)?.fields.get(field)
    }

    /// Find the `SymbolId` at a given byte offset (either on its local definition or on any reference).
    pub fn symbol_at(&self, offset: u32) -> Option<SymbolId> {
        if let Some(sym) = self
            .symbols
            .iter()
            .filter(|sym| {
                sym.origin.is_none()
                    && !sym.def_span.is_empty()
                    && sym.def_span.start <= offset
                    && offset <= sym.def_span.end
            })
            .min_by_key(|sym| sym.def_span.len())
        {
            return Some(sym.id);
        }
        // Prefer narrowest reference containing `offset`
        self.refs
            .iter()
            .filter(|r| !r.span.is_empty() && r.span.start <= offset && offset <= r.span.end)
            .min_by_key(|r| r.span.len())
            .map(|r| r.symbol)
    }

    pub fn symbol(&self, id: SymbolId) -> &SymbolDef {
        &self.symbols[id.0 as usize]
    }

    pub fn references_of(&self, id: SymbolId) -> Vec<Span> {
        self.refs
            .iter()
            .filter(|r| r.symbol == id)
            .map(|r| r.span)
            .collect()
    }
}

/// Type-check a program with no external packages loaded (pure core language only).
pub fn check(program: &Program) -> (CheckedProgram, DiagBag) {
    check_with_packages(program, &[])
}

/// Type-check a program with the given SciScript packages available.
pub fn check_with_packages(
    program: &Program,
    packages: &[PackageSource],
) -> (CheckedProgram, DiagBag) {
    let mut tc = TypeChecker::new();
    tc.load_packages(packages);
    tc.check_program(program);
    let out = CheckedProgram {
        structs: tc.structs,
        enums: tc.enums,
        traits: tc.traits,
        trait_impls: tc.trait_impls,
        functions: tc.functions,
        extern_types: tc.extern_types,
        extern_fns: tc.extern_fns,
        methods: tc.methods,
        modules: tc.modules,
        module_aliases: tc.module_aliases,
        units: tc.units,
        expr_types: tc.expr_types,
        unit_scales: tc.unit_scales,
        pkg_expr_types: tc.pkg_expr_types,
        pkg_unit_scales: tc.pkg_unit_scales,
        symbols: tc.symbols,
        refs: tc.refs,
        inlay_hints: tc.inlay_hints,
        calls: tc.calls,
        builtin_refs: tc.builtin_refs,
        string_spans: tc.string_spans,
    };
    (out, tc.diags)
}

#[derive(Clone)]
struct VarBinding {
    ty: Ty,
    mutable: bool,
    sym: Option<SymbolId>,
}

struct TypeChecker {
    units: UnitRegistry,
    structs: IndexMap<String, StructInfo>,
    enums: IndexMap<String, EnumInfo>,
    traits: IndexMap<String, TraitInfo>,
    trait_impls: HashSet<(String, String)>,
    type_aliases: IndexMap<String, (Ty, SymbolId)>,
    extern_types: IndexMap<String, ExternTypeInfo>,
    extern_fns: IndexMap<String, CallableInfo>,
    methods: IndexMap<String, IndexMap<String, CallableInfo>>,
    /// All loaded packages by canonical module name (e.g. `"plot"`, `"ode"`, `"mypkg"`).
    modules: IndexMap<String, ModuleDefInfo>,
    /// Modules visible in the current program's scope (std.* prelude + `use` imports).
    visible_modules: IndexMap<String, String>,
    /// Types visible in the current program's scope (std.* prelude + `use` imports).
    visible_extern_types: IndexMap<String, String>,
    /// Struct types visible in the current program's bare lexical scope.
    visible_structs: IndexMap<String, String>,
    /// Enum types visible in the current program's bare lexical scope.
    visible_enums: IndexMap<String, String>,
    /// Traits visible in the current program's bare lexical scope (`local_name -> canonical_name`).
    visible_traits: IndexMap<String, String>,
    /// Explicit aliases created via `use a.b as alias`.
    module_aliases: IndexMap<String, String>,
    functions: IndexMap<String, FnInfo>,
    consts: IndexMap<String, (Ty, Option<SymbolId>)>,
    const_ints: IndexMap<String, i64>,
    scopes: Vec<IndexMap<String, VarBinding>>,
    expr_types: IndexMap<(u32, u32), Ty>,
    unit_scales: IndexMap<(u32, u32), UnitScale>,
    pkg_expr_types: IndexMap<String, IndexMap<(u32, u32), Ty>>,
    pkg_unit_scales: IndexMap<String, IndexMap<(u32, u32), UnitScale>>,
    active_pkg: Option<String>,
    symbols: Vec<SymbolDef>,
    refs: Vec<SymbolRef>,
    seen_refs: HashSet<(SymbolId, u32, u32)>,
    inlay_hints: Vec<InlayHintInfo>,
    calls: Vec<CallEdge>,
    builtin_refs: Vec<(Span, String)>,
    string_spans: Vec<Span>,
    diags: DiagBag,
    current_ret: Option<Ty>,
    current_fn_name: Option<String>,
    current_fn_sym: Option<SymbolId>,
    saw_return: bool,
    loop_depth: usize,
    active_const_params: Vec<String>,
    active_dim_params: Vec<String>,
    active_type_params: Vec<String>,
    active_type_bounds: IndexMap<String, String>,
    active_self_ty: Option<Ty>,
    /// Deferred `(fn_name, call_span)` pairs from `ad.deriv(fn_name, x)` calls,
    /// validated for analytical differentiability once all function bodies are type-checked.
    ad_deriv_requests: Vec<(String, Span)>,
}

impl TypeChecker {
    fn new() -> Self {
        let mut tc = Self {
            units: UnitRegistry::new(),
            structs: IndexMap::new(),
            enums: IndexMap::new(),
            traits: IndexMap::new(),
            trait_impls: HashSet::new(),
            type_aliases: IndexMap::new(),
            extern_types: IndexMap::new(),
            extern_fns: IndexMap::new(),
            methods: IndexMap::new(),
            modules: IndexMap::new(),
            visible_modules: IndexMap::new(),
            visible_extern_types: IndexMap::new(),
            visible_structs: IndexMap::new(),
            visible_enums: IndexMap::new(),
            visible_traits: IndexMap::new(),
            module_aliases: IndexMap::new(),
            functions: IndexMap::new(),
            consts: IndexMap::new(),
            const_ints: IndexMap::new(),
            scopes: vec![IndexMap::new()],
            expr_types: IndexMap::new(),
            unit_scales: IndexMap::new(),
            pkg_expr_types: IndexMap::new(),
            pkg_unit_scales: IndexMap::new(),
            active_pkg: None,
            symbols: Vec::new(),
            refs: Vec::new(),
            seen_refs: HashSet::new(),
            inlay_hints: Vec::new(),
            calls: Vec::new(),
            builtin_refs: Vec::new(),
            string_spans: Vec::new(),
            diags: DiagBag::new(),
            current_ret: None,
            current_fn_name: None,
            current_fn_sym: None,
            saw_return: false,
            loop_depth: 0,
            active_const_params: Vec::new(),
            active_dim_params: Vec::new(),
            active_type_params: Vec::new(),
            active_type_bounds: IndexMap::new(),
            active_self_ty: None,
            ad_deriv_requests: Vec::new(),
        };
        tc.register_builtins();
        tc
    }

    fn push_generics(&mut self, generics: &[GenericParam]) {
        for g in generics {
            match g.kind {
                GenericParamKind::ConstInt => self.active_const_params.push(g.name.clone()),
                GenericParamKind::Dim => self.active_dim_params.push(g.name.clone()),
                GenericParamKind::Type => {
                    self.active_type_params.push(g.name.clone());
                    if let Some(bound) = &g.bound {
                        let resolved_bound = self
                            .visible_traits
                            .get(bound)
                            .cloned()
                            .filter(|c| self.traits.contains_key(c));
                        if let Some(canonical_bound) = resolved_bound {
                            self.active_type_bounds
                                .insert(g.name.clone(), canonical_bound);
                        } else {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "unknown trait `{bound}` in bound on type parameter `{}`",
                                    g.name
                                ))
                                .with_code("E0216")
                                .with_label(g.span, "trait not found in scope"),
                            );
                        }
                    }
                }
            }
        }
    }

    fn pop_generics(&mut self, generics: &[GenericParam]) {
        for g in generics {
            match g.kind {
                GenericParamKind::ConstInt => {
                    self.active_const_params.pop();
                }
                GenericParamKind::Dim => {
                    self.active_dim_params.pop();
                }
                GenericParamKind::Type => {
                    self.active_type_params.pop();
                    self.active_type_bounds.shift_remove(&g.name);
                }
            }
        }
    }

    fn ty_impl_key(ty: &Ty) -> Option<String> {
        match ty {
            Ty::Struct(s) | Ty::Enum(s) => Some(s.clone()),
            Ty::Handle(h) if !h.starts_with("mod:") && !h.starts_with("type:") => Some(h.clone()),
            Ty::Float(_) => Some("float".into()),
            Ty::Int => Some("int".into()),
            Ty::Bool => Some("bool".into()),
            Ty::Str => Some("str".into()),
            _ => None,
        }
    }

    fn impl_target_key(self_ty: &Ty, base_name: &str, impl_generics: &[GenericParam]) -> String {
        if impl_generics
            .iter()
            .any(|g| g.kind == GenericParamKind::Type)
        {
            base_name.to_string()
        } else {
            Self::ty_impl_key(self_ty).unwrap_or_else(|| base_name.to_string())
        }
    }

    fn format_generic_inst_name(base: &str, args: &[Ty]) -> String {
        if args.is_empty() {
            base.to_string()
        } else {
            let parts: Vec<String> = args.iter().map(|t| t.to_string()).collect();
            format!("{base}<{}>", parts.join(", "))
        }
    }

    /// Returns `(base_name, type_args)` if `name` is an instantiated generic struct/enum.
    fn generic_origin_of(&self, ty: &Ty) -> (Option<String>, Vec<Ty>) {
        match ty {
            Ty::Struct(s) => {
                if let Some(info) = self.structs.get(s) {
                    (info.base_name.clone(), info.type_args.clone())
                } else {
                    (None, Vec::new())
                }
            }
            Ty::Enum(e) => {
                if let Some(info) = self.enums.get(e) {
                    (info.base_name.clone(), info.type_args.clone())
                } else {
                    (None, Vec::new())
                }
            }
            _ => (None, Vec::new()),
        }
    }

    fn subst_ty_inst(&mut self, ty: &Ty, ty_env: &IndexMap<String, Ty>) -> Ty {
        if ty_env.is_empty() {
            return ty.clone();
        }
        match ty {
            Ty::TypeParam(name) => ty_env.get(name).cloned().unwrap_or_else(|| ty.clone()),
            Ty::Vec(e, n) => Ty::Vec(Box::new(self.subst_ty_inst(e, ty_env)), *n),
            Ty::Mat(e, r, c) => Ty::Mat(Box::new(self.subst_ty_inst(e, ty_env)), *r, *c),
            Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| self.subst_ty_inst(t, ty_env)).collect()),
            Ty::Option(inner) => Ty::Option(Box::new(self.subst_ty_inst(inner, ty_env))),
            Ty::Result(ok, err) => Ty::Result(
                Box::new(self.subst_ty_inst(ok, ty_env)),
                Box::new(self.subst_ty_inst(err, ty_env)),
            ),
            Ty::Fn {
                params,
                param_muts,
                ret,
            } => Ty::Fn {
                params: params.iter().map(|p| self.subst_ty_inst(p, ty_env)).collect(),
                param_muts: param_muts.clone(),
                ret: Box::new(self.subst_ty_inst(ret, ty_env)),
            },
            Ty::Struct(sname) => {
                let origin = self
                    .structs
                    .get(sname)
                    .and_then(|i| i.base_name.clone().map(|b| (b, i.type_args.clone())));
                if let Some((base, args)) = origin {
                    let new_args: Vec<Ty> = args.iter().map(|a| self.subst_ty_inst(a, ty_env)).collect();
                    if new_args == args {
                        ty.clone()
                    } else {
                        self.instantiate_struct(&base, &new_args, Span::DUMMY)
                    }
                } else {
                    ty.clone()
                }
            }
            Ty::Enum(ename) => {
                let origin = self
                    .enums
                    .get(ename)
                    .and_then(|i| i.base_name.clone().map(|b| (b, i.type_args.clone())));
                if let Some((base, args)) = origin {
                    let new_args: Vec<Ty> = args.iter().map(|a| self.subst_ty_inst(a, ty_env)).collect();
                    if new_args == args {
                        ty.clone()
                    } else {
                        self.instantiate_enum(&base, &new_args, Span::DUMMY)
                    }
                } else {
                    ty.clone()
                }
            }
            other => other.clone(),
        }
    }

    fn instantiate_struct(&mut self, base: &str, type_args: &[Ty], span: Span) -> Ty {
        let Some(tmpl) = self.structs.get(base).cloned() else {
            return Ty::Struct(base.to_string());
        };
        if tmpl.generics.is_empty() {
            if !type_args.is_empty() {
                self.diags.push(
                    Diagnostic::error(format!(
                        "struct `{base}` does not take type arguments, found {}",
                        type_args.len()
                    ))
                    .with_code("E0208")
                    .with_label(span, "unexpected type arguments"),
                );
            }
            return Ty::Struct(base.to_string());
        }
        if type_args.len() != tmpl.generics.len() {
            self.diags.push(
                Diagnostic::error(format!(
                    "struct `{base}` expects {} type argument(s), found {}",
                    tmpl.generics.len(),
                    type_args.len()
                ))
                .with_code("E0208")
                .with_label(span, "wrong number of type arguments"),
            );
            return Ty::Error;
        }
        let mut ty_env = IndexMap::new();
        for (gp, arg) in tmpl.generics.iter().zip(type_args.iter()) {
            ty_env.insert(gp.name.clone(), arg.clone());
        }
        if span != Span::DUMMY {
            self.check_trait_bounds(&tmpl.generics, &ty_env, base, span);
        }
        let inst_name = Self::format_generic_inst_name(base, type_args);
        if self.structs.contains_key(&inst_name) {
            return Ty::Struct(inst_name);
        }
        // Pre-insert placeholder to allow recursive generic structs.
        self.structs.insert(
            inst_name.clone(),
            StructInfo {
                name: inst_name.clone(),
                generics: Vec::new(),
                base_name: Some(base.to_string()),
                type_args: type_args.to_vec(),
                fields: IndexMap::new(),
                field_symbols: tmpl.field_symbols.clone(),
                required_fields: tmpl.required_fields.clone(),
                symbol_id: tmpl.symbol_id,
            },
        );
        let mut fields = IndexMap::new();
        for (fname, fty) in &tmpl.fields {
            fields.insert(fname.clone(), self.subst_ty_inst(fty, &ty_env));
        }
        self.structs.insert(
            inst_name.clone(),
            StructInfo {
                name: inst_name.clone(),
                generics: Vec::new(),
                base_name: Some(base.to_string()),
                type_args: type_args.to_vec(),
                fields,
                field_symbols: tmpl.field_symbols.clone(),
                required_fields: tmpl.required_fields.clone(),
                symbol_id: tmpl.symbol_id,
            },
        );
        Ty::Struct(inst_name)
    }

    fn instantiate_enum(&mut self, base: &str, type_args: &[Ty], span: Span) -> Ty {
        let Some(tmpl) = self.enums.get(base).cloned() else {
            return Ty::Enum(base.to_string());
        };
        if tmpl.generics.is_empty() {
            if !type_args.is_empty() {
                self.diags.push(
                    Diagnostic::error(format!(
                        "enum `{base}` does not take type arguments, found {}",
                        type_args.len()
                    ))
                    .with_code("E0208")
                    .with_label(span, "unexpected type arguments"),
                );
            }
            return Ty::Enum(base.to_string());
        }
        if type_args.len() != tmpl.generics.len() {
            self.diags.push(
                Diagnostic::error(format!(
                    "enum `{base}` expects {} type argument(s), found {}",
                    tmpl.generics.len(),
                    type_args.len()
                ))
                .with_code("E0208")
                .with_label(span, "wrong number of type arguments"),
            );
            return Ty::Error;
        }
        let mut ty_env = IndexMap::new();
        for (gp, arg) in tmpl.generics.iter().zip(type_args.iter()) {
            ty_env.insert(gp.name.clone(), arg.clone());
        }
        if span != Span::DUMMY {
            self.check_trait_bounds(&tmpl.generics, &ty_env, base, span);
        }
        let inst_name = Self::format_generic_inst_name(base, type_args);
        if self.enums.contains_key(&inst_name) {
            return Ty::Enum(inst_name);
        }
        self.enums.insert(
            inst_name.clone(),
            EnumInfo {
                name: inst_name.clone(),
                generics: Vec::new(),
                base_name: Some(base.to_string()),
                type_args: type_args.to_vec(),
                variants: IndexMap::new(),
                symbol_id: tmpl.symbol_id,
            },
        );
        let mut variants = IndexMap::new();
        for (vname, vinfo) in &tmpl.variants {
            let fields = vinfo
                .fields
                .iter()
                .map(|(fnm, fty)| (fnm.clone(), self.subst_ty_inst(fty, &ty_env)))
                .collect();
            variants.insert(
                vname.clone(),
                EnumVariantInfo {
                    name: vinfo.name.clone(),
                    index: vinfo.index,
                    fields,
                    span: vinfo.span,
                    symbol_id: vinfo.symbol_id,
                    doc: vinfo.doc.clone(),
                },
            );
        }
        self.enums.insert(
            inst_name.clone(),
            EnumInfo {
                name: inst_name.clone(),
                generics: Vec::new(),
                base_name: Some(base.to_string()),
                type_args: type_args.to_vec(),
                variants,
                symbol_id: tmpl.symbol_id,
            },
        );
        Ty::Enum(inst_name)
    }

    fn resolve_type_args_list(&mut self, args: &[TypeArg]) -> Vec<Ty> {
        args.iter()
            .filter_map(|a| match a {
                TypeArg::Type(t) => Some(self.resolve_type(t)),
                _ => None,
            })
            .collect()
    }

    /// Ensures that any substituted generic `Ty::Struct("Box<S>")` / `Ty::Enum("Opt<S>")`
    /// has a corresponding instantiated `StructInfo` / `EnumInfo` entry in `self.structs` / `self.enums`.
    fn ensure_generic_instantiated(&mut self, ty: &Ty, span: Span) -> Ty {
        match ty {
            Ty::Struct(name) => {
                if self.structs.contains_key(name) {
                    return ty.clone();
                }
                if let Some((base, arg_strs)) = split_generic_name(name) {
                    if self.structs.contains_key(base) {
                        let args: Vec<Ty> = arg_strs
                            .iter()
                            .map(|a| self.parse_and_instantiate_ty_str(a, span))
                            .collect();
                        return self.instantiate_struct(base, &args, span);
                    }
                }
                ty.clone()
            }
            Ty::Enum(name) => {
                if self.enums.contains_key(name) {
                    return ty.clone();
                }
                if let Some((base, arg_strs)) = split_generic_name(name) {
                    if self.enums.contains_key(base) {
                        let args: Vec<Ty> = arg_strs
                            .iter()
                            .map(|a| self.parse_and_instantiate_ty_str(a, span))
                            .collect();
                        return self.instantiate_enum(base, &args, span);
                    }
                }
                ty.clone()
            }
            Ty::Vec(e, n) => Ty::Vec(Box::new(self.ensure_generic_instantiated(e, span)), *n),
            Ty::Mat(e, r, c) => {
                Ty::Mat(Box::new(self.ensure_generic_instantiated(e, span)), *r, *c)
            }
            Ty::Option(e) => Ty::Option(Box::new(self.ensure_generic_instantiated(e, span))),
            Ty::Result(ok, err) => Ty::Result(
                Box::new(self.ensure_generic_instantiated(ok, span)),
                Box::new(self.ensure_generic_instantiated(err, span)),
            ),
            Ty::Tuple(es) => Ty::Tuple(
                es.iter()
                    .map(|e| self.ensure_generic_instantiated(e, span))
                    .collect(),
            ),
            _ => ty.clone(),
        }
    }

    fn parse_and_instantiate_ty_str(&mut self, s: &str, span: Span) -> Ty {
        let trimmed = s.trim();
        match trimmed {
            "int" => Ty::Int,
            "float" => Ty::float_dimless(),
            "bool" => Ty::Bool,
            "str" => Ty::Str,
            "bytes" => Ty::Bytes,
            "()" => Ty::Unit,
            other => {
                if let Some((base, arg_strs)) = split_generic_name(other) {
                    let args: Vec<Ty> = arg_strs
                        .iter()
                        .map(|a| self.parse_and_instantiate_ty_str(a, span))
                        .collect();
                    if self.structs.contains_key(base) {
                        return self.instantiate_struct(base, &args, span);
                    }
                    if self.enums.contains_key(base) {
                        return self.instantiate_enum(base, &args, span);
                    }
                }
                if self.structs.contains_key(other) {
                    Ty::Struct(other.to_string())
                } else if self.enums.contains_key(other) {
                    Ty::Enum(other.to_string())
                } else if self.active_type_params.iter().any(|p| p == other) {
                    Ty::TypeParam(other.to_string())
                } else {
                    parse_simple_ty_name(other, false)
                }
            }
        }
    }

    fn subst_self_in_callable(callable: &CallableInfo, self_ty: &Ty) -> CallableInfo {
        let const_env = IndexMap::new();
        let dim_env = IndexMap::new();
        let mut ty_env = IndexMap::new();
        ty_env.insert("Self".to_string(), self_ty.clone());
        let mut out = callable.clone();
        for p in &mut out.params {
            p.ty = Self::subst_ty(&p.ty, &const_env, &dim_env, &ty_env);
        }
        out.ret = Self::subst_ty(&out.ret, &const_env, &dim_env, &ty_env);
        out
    }

    fn register_trait(&mut self, td: &TraitDecl, doc: Option<String>, span: Span) {
        let prev_self = self
            .active_self_ty
            .replace(Ty::TypeParam("Self".to_string()));
        self.push_generics(&td.generics);
        let mut methods = IndexMap::new();
        for sig in &td.methods {
            let has_self = sig.params.first().is_some_and(|p| p.name == "self");
            let self_is_mut = has_self && sig.params.first().is_some_and(|p| p.is_mut);
            let mut params = Vec::new();
            let mut required_params = 0;
            for (idx, p) in sig.params.iter().enumerate() {
                if has_self && idx == 0 {
                    continue;
                }
                let ty = self.resolve_type(&p.ty);
                let has_default = p.default.is_some();
                if !has_default {
                    required_params += 1;
                }
                params.push(ParamInfo {
                    name: p.name.clone(),
                    name_span: p.name_span,
                    ty,
                    is_mut: p.is_mut,
                    has_default,
                });
            }
            let ret = sig
                .ret_ty
                .as_ref()
                .map(|t| self.resolve_type(t))
                .unwrap_or(Ty::Unit);
            methods.insert(
                sig.name.clone(),
                CallableInfo {
                    name: sig.name.clone(),
                    generics: Vec::new(),
                    params,
                    required_params,
                    ret,
                    doc: None,
                    extern_symbol: None,
                    is_static: !has_self,
                    self_is_mut,
                    symbol_id: None,
                },
            );
        }
        self.pop_generics(&td.generics);
        self.active_self_ty = prev_self;

        self.visible_traits
            .insert(td.name.clone(), td.name.clone());
        self.traits.insert(
            td.name.clone(),
            TraitInfo {
                name: td.name.clone(),
                methods,
                doc,
                span,
            },
        );
    }

    fn validate_trait_impl(
        &mut self,
        trait_name: &str,
        target_name: &str,
        self_ty: &Ty,
        impl_methods: &[(&FnDecl, &CallableInfo)],
        impl_span: Span,
    ) {
        let canonical_trait = self
            .visible_traits
            .get(trait_name)
            .cloned()
            .unwrap_or_else(|| trait_name.to_string());
        let Some(tinfo) = self.traits.get(&canonical_trait).cloned() else {
            self.diags.push(
                Diagnostic::error(format!(
                    "cannot implement unknown trait `{trait_name}` for `{target_name}`"
                ))
                .with_code("E0216")
                .with_label(impl_span, "trait not found in scope"),
            );
            return;
        };

        let key = (canonical_trait.clone(), target_name.to_string());
        if !self.trait_impls.insert(key) {
            self.diags.push(
                Diagnostic::error(format!(
                    "duplicate implementation of trait `{canonical_trait}` for `{target_name}`"
                ))
                .with_code("E0216")
                .with_label(impl_span, "duplicate trait impl"),
            );
            return;
        }

        let mut implemented: HashSet<String> = HashSet::new();
        for &(m_ast, m_call) in impl_methods {
            implemented.insert(m_ast.name.clone());
            let Some(req_raw) = tinfo.methods.get(&m_ast.name) else {
                self.diags.push(
                    Diagnostic::error(format!(
                        "method `{}` is not a member of trait `{trait_name}`",
                        m_ast.name
                    ))
                    .with_code("E0216")
                    .with_label(m_ast.name_span, "not declared in trait"),
                );
                continue;
            };
            let req = Self::subst_self_in_callable(req_raw, self_ty);
            if m_call.is_static != req.is_static || m_call.self_is_mut != req.self_is_mut {
                self.diags.push(
                    Diagnostic::error(format!(
                        "method `{target_name}.{}` receiver does not match trait `{trait_name}`",
                        m_ast.name
                    ))
                    .with_code("E0216")
                    .with_label(m_ast.name_span, "receiver mismatch with trait signature"),
                );
            }
            if m_call.params.len() != req.params.len() {
                self.diags.push(
                    Diagnostic::error(format!(
                        "method `{target_name}.{}` has {} parameter(s), but trait `{trait_name}` requires {}",
                        m_ast.name,
                        m_call.params.len(),
                        req.params.len()
                    ))
                    .with_code("E0216")
                    .with_label(m_ast.name_span, "parameter count mismatch with trait"),
                );
            } else {
                for (mp, rp) in m_call.params.iter().zip(req.params.iter()) {
                    if mp.ty != rp.ty || mp.is_mut != rp.is_mut {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "method `{target_name}.{}` parameter `{}` has type `{}`, but trait `{trait_name}` requires `{}`",
                                m_ast.name, mp.name, mp.ty, rp.ty
                            ))
                            .with_code("E0216")
                            .with_label(mp.name_span, "parameter type mismatch with trait"),
                        );
                    }
                }
            }
            if m_call.ret != req.ret {
                self.diags.push(
                    Diagnostic::error(format!(
                        "method `{target_name}.{}` returns `{}`, but trait `{trait_name}` requires `{}`",
                        m_ast.name, m_call.ret, req.ret
                    ))
                    .with_code("E0216")
                    .with_label(m_ast.name_span, "return type mismatch with trait"),
                );
            }
        }

        for req_name in tinfo.methods.keys() {
            if !implemented.contains(req_name) {
                self.diags.push(
                    Diagnostic::error(format!(
                        "missing trait method `{req_name}` in `impl {trait_name} for {target_name}`"
                    ))
                    .with_code("E0216")
                    .with_label(impl_span, format!("missing `{req_name}`")),
                );
            }
        }
    }

    fn build_callable_from_fn(
        &mut self,
        f: &FnDecl,
        skip_self: bool,
        doc: Option<String>,
    ) -> CallableInfo {
        self.push_generics(&f.generics);
        let mut params = Vec::new();
        let mut required_params = 0;
        let has_self = skip_self && f.params.first().is_some_and(|p| p.name == "self");
        let self_is_mut = has_self && f.params.first().is_some_and(|p| p.is_mut);
        for (idx, p) in f.params.iter().enumerate() {
            if has_self && idx == 0 {
                continue;
            }
            let ty = self.resolve_type(&p.ty);
            let has_default = p.default.is_some();
            if !has_default {
                required_params += 1;
            }
            params.push(ParamInfo {
                name: p.name.clone(),
                name_span: p.name_span,
                ty,
                is_mut: p.is_mut,
                has_default,
            });
        }
        let ret = f
            .ret_ty
            .as_ref()
            .map(|t| self.resolve_type(t))
            .unwrap_or(Ty::Unit);
        self.pop_generics(&f.generics);
        CallableInfo {
            name: f.name.clone(),
            generics: f.generics.clone(),
            params,
            required_params,
            ret,
            doc: doc.or_else(|| f.doc.clone()),
            extern_symbol: None,
            is_static: skip_self && !has_self,
            self_is_mut,
            symbol_id: None,
        }
    }

    fn build_callable_from_extern_fn(
        &mut self,
        ef: &ExternFnDecl,
        doc: Option<String>,
    ) -> CallableInfo {
        self.push_generics(&ef.generics);
        let mut params = Vec::new();
        let mut required_params = 0;
        for p in &ef.params {
            let ty = self.resolve_type(&p.ty);
            let has_default = p.default.is_some();
            if !has_default {
                required_params += 1;
            }
            params.push(ParamInfo {
                name: p.name.clone(),
                name_span: p.name_span,
                ty,
                is_mut: p.is_mut,
                has_default,
            });
        }
        let ret = ef
            .ret_ty
            .as_ref()
            .map(|t| self.resolve_type(t))
            .unwrap_or(Ty::Unit);
        self.pop_generics(&ef.generics);
        CallableInfo {
            name: ef.name.clone(),
            generics: ef.generics.clone(),
            params,
            required_params,
            ret,
            doc,
            extern_symbol: Some(ef.symbol.clone()),
            is_static: false,
            self_is_mut: false,
            symbol_id: None,
        }
    }

    fn register_extern_type(
        &mut self,
        et: &ExternTypeDecl,
        attrs: &[Attribute],
        doc: Option<String>,
        item_span: Span,
        visible: bool,
        origin_pkg: Option<(&str, Option<PathBuf>)>,
    ) -> SymbolId {
        let drop_sym = attrs
            .iter()
            .find(|a| a.name == "drop")
            .and_then(|a| a.args.first().cloned());
        // Pre-insert name so self-referential fields resolve cleanly.
        if visible {
            self.visible_extern_types
                .insert(et.name.clone(), et.name.clone());
        }
        let et_sym = match &origin_pkg {
            Some((mod_name, file_path)) => self.alloc_external_symbol(
                et.name.clone(),
                SymbolKind::Struct,
                SymbolOrigin {
                    module: (*mod_name).to_string(),
                    file_path: file_path.clone(),
                    def_span: et.name_span,
                },
                Ty::Handle(et.name.clone()),
                None,
            ),
            None => self.alloc_symbol(
                et.name.clone(),
                SymbolKind::Struct,
                et.name_span,
                item_span,
                Ty::Handle(et.name.clone()),
                false,
                None,
            ),
        };
        self.set_symbol_doc(et_sym, doc.clone());
        self.extern_types.entry(et.name.clone()).or_insert_with(|| {
            ExternTypeInfo {
                name: et.name.clone(),
                doc: doc.clone(),
                fields: IndexMap::new(),
                drop_sym: drop_sym.clone(),
                symbol_id: Some(et_sym),
            }
        });
        let mut fields = IndexMap::new();
        for f in &et.fields {
            let ty = self.resolve_type(&f.ty);
            let getter_sym = f
                .attrs
                .iter()
                .find(|a| a.name == "get")
                .and_then(|a| a.args.first().cloned());
            let index_getter_sym = f
                .attrs
                .iter()
                .find(|a| a.name == "index_get")
                .and_then(|a| a.args.first().cloned());
            let fsym = match &origin_pkg {
                Some((mod_name, file_path)) => self.alloc_external_symbol(
                    f.name.clone(),
                    SymbolKind::Field,
                    SymbolOrigin {
                        module: (*mod_name).to_string(),
                        file_path: file_path.clone(),
                        def_span: f.name_span,
                    },
                    ty.clone(),
                    Some(et.name.clone()),
                ),
                None => self.alloc_symbol(
                    f.name.clone(),
                    SymbolKind::Field,
                    f.name_span,
                    f.span,
                    ty.clone(),
                    false,
                    Some(et.name.clone()),
                ),
            };
            self.set_symbol_doc(fsym, f.doc.clone());
            fields.insert(
                f.name.clone(),
                ExternFieldInfo {
                    name: f.name.clone(),
                    ty,
                    doc: f.doc.clone(),
                    getter_sym,
                    index_getter_sym,
                    symbol_id: Some(fsym),
                },
            );
        }
        self.extern_types.insert(
            et.name.clone(),
            ExternTypeInfo {
                name: et.name.clone(),
                doc,
                fields,
                drop_sym,
                symbol_id: Some(et_sym),
            },
        );
        et_sym
    }

    /// Load parsed SciScript packages (e.g., `std.*` and any user packages) without
    /// hardcoding any package names, types, or functions in the type checker.
    fn load_packages(&mut self, packages: &[PackageSource]) {
        // Pass A1: register all package module entries, extern type names, and placeholder structs
        // (all packages, including `std.*`, require explicit `use` imports to enter lexical scope).
        for pkg in packages {
            let mod_sym = self.alloc_external_symbol(
                pkg.name.clone(),
                SymbolKind::Module,
                SymbolOrigin {
                    module: pkg.name.clone(),
                    file_path: pkg.source_path.clone(),
                    def_span: Span::DUMMY,
                },
                Ty::Handle(format!("mod:{}", pkg.name)),
                None,
            );
            self.set_symbol_doc(mod_sym, pkg.doc.clone());
            let mut exported_types = Vec::new();
            let mut type_symbols = IndexMap::new();
            for item in &pkg.program.items {
                match &item.kind {
                    ItemKind::ExternType(et) => {
                        let et_sym = self.register_extern_type(
                            et,
                            &item.attrs,
                            item.doc.clone(),
                            item.span,
                            false,
                            Some((&pkg.name, pkg.source_path.clone())),
                        );
                        if item.is_pub {
                            exported_types.push(et.name.clone());
                            type_symbols.insert(et.name.clone(), et_sym);
                        }
                    }
                    ItemKind::Struct(s) => {
                        let s_sym = self.alloc_external_symbol(
                            s.name.clone(),
                            SymbolKind::Struct,
                            SymbolOrigin {
                                module: pkg.name.clone(),
                                file_path: pkg.source_path.clone(),
                                def_span: s.name_span,
                            },
                            Ty::Struct(s.name.clone()),
                            None,
                        );
                        self.set_symbol_doc(s_sym, item.doc.clone());
                        self.structs.insert(
                            s.name.clone(),
                            StructInfo {
                                name: s.name.clone(),
                                generics: s.generics.clone(),
                                base_name: None,
                                type_args: Vec::new(),
                                fields: IndexMap::new(),
                                field_symbols: IndexMap::new(),
                                required_fields: Vec::new(),
                                symbol_id: s_sym,
                            },
                        );
                        if item.is_pub {
                            exported_types.push(s.name.clone());
                            type_symbols.insert(s.name.clone(), s_sym);
                        }
                    }
                    ItemKind::Enum(e) => {
                        let e_sym = self.alloc_external_symbol(
                            e.name.clone(),
                            SymbolKind::Enum,
                            SymbolOrigin {
                                module: pkg.name.clone(),
                                file_path: pkg.source_path.clone(),
                                def_span: e.name_span,
                            },
                            Ty::Enum(e.name.clone()),
                            None,
                        );
                        self.set_symbol_doc(e_sym, item.doc.clone());
                        self.enums.insert(
                            e.name.clone(),
                            EnumInfo {
                                name: e.name.clone(),
                                generics: e.generics.clone(),
                                base_name: None,
                                type_args: Vec::new(),
                                variants: IndexMap::new(),
                                symbol_id: e_sym,
                            },
                        );
                        if item.is_pub {
                            exported_types.push(e.name.clone());
                            type_symbols.insert(e.name.clone(), e_sym);
                        }
                    }
                    ItemKind::Trait(td) => {
                        let t_sym = self.alloc_external_symbol(
                            td.name.clone(),
                            SymbolKind::TypeAlias,
                            SymbolOrigin {
                                module: pkg.name.clone(),
                                file_path: pkg.source_path.clone(),
                                def_span: item.span,
                            },
                            Ty::Handle(format!("trait:{}", td.name)),
                            None,
                        );
                        self.set_symbol_doc(t_sym, item.doc.clone());
                        self.traits.insert(
                            td.name.clone(),
                            TraitInfo {
                                name: td.name.clone(),
                                methods: IndexMap::new(),
                                doc: item.doc.clone(),
                                span: item.span,
                            },
                        );
                        if item.is_pub {
                            exported_types.push(td.name.clone());
                            type_symbols.insert(td.name.clone(), t_sym);
                        }
                    }
                    _ => {}
                }
            }
            let mod_info = ModuleDefInfo {
                path: pkg.path.clone(),
                name: pkg.name.clone(),
                doc: pkg.doc.clone(),
                source_path: pkg.source_path.clone(),
                symbol_id: mod_sym,
                functions: IndexMap::new(),
                fn_symbols: IndexMap::new(),
                consts: IndexMap::new(),
                const_symbols: IndexMap::new(),
                exported_types,
                type_symbols,
                type_aliases: IndexMap::new(),
            };
            self.modules.insert(pkg.name.clone(), mod_info);
        }

        // Pass A2: resolve package `type` aliases and `struct` field types (with each package's
        // own `use` imports and local types visible).
        for pkg in packages {
            let prev_vis_mods = self.visible_modules.clone();
            let prev_vis_ext = self.visible_extern_types.clone();
            let prev_vis_structs = self.visible_structs.clone();
            let prev_vis_enums = self.visible_enums.clone();
            let prev_vis_traits = self.visible_traits.clone();
            let prev_mod_aliases = self.module_aliases.clone();
            let prev_type_aliases = self.type_aliases.clone();
            let prev_diags = std::mem::take(&mut self.diags);
            let prev_refs = std::mem::take(&mut self.refs);
            let prev_seen_refs = std::mem::take(&mut self.seen_refs);
            let prev_brefs = std::mem::take(&mut self.builtin_refs);

            for item in &pkg.program.items {
                match &item.kind {
                    ItemKind::Use(u) => self.apply_use_item(u, item.span, false),
                    ItemKind::ExternType(et) => {
                        self.visible_extern_types
                            .insert(et.name.clone(), et.name.clone());
                    }
                    ItemKind::Struct(s) => {
                        self.visible_structs
                            .insert(s.name.clone(), s.name.clone());
                    }
                    ItemKind::Enum(e) => {
                        self.visible_enums
                            .insert(e.name.clone(), e.name.clone());
                    }
                    ItemKind::Trait(t) => {
                        self.visible_traits
                            .insert(t.name.clone(), t.name.clone());
                    }
                    _ => {}
                }
            }
            let mut exported_aliases = IndexMap::new();
            for item in &pkg.program.items {
                if let ItemKind::TypeAlias(a) = &item.kind {
                    let resolved = self.resolve_type(&a.ty);
                    let sym = self.alloc_external_symbol(
                        a.name.clone(),
                        SymbolKind::TypeAlias,
                        SymbolOrigin {
                            module: pkg.name.clone(),
                            file_path: pkg.source_path.clone(),
                            def_span: a.name_span,
                        },
                        resolved.clone(),
                        None,
                    );
                    self.set_symbol_doc(sym, item.doc.clone());
                    self.type_aliases.insert(a.name.clone(), (resolved.clone(), sym));
                    if item.is_pub {
                        exported_aliases.insert(a.name.clone(), (resolved, sym));
                    }
                }
            }
            if !exported_aliases.is_empty() {
                if let Some(m) = self.modules.get_mut(&pkg.name) {
                    for (aname, (_, asym)) in &exported_aliases {
                        if !m.exported_types.contains(aname) {
                            m.exported_types.push(aname.clone());
                        }
                        m.type_symbols.insert(aname.clone(), *asym);
                    }
                    m.type_aliases = exported_aliases;
                }
            }
            for item in &pkg.program.items {
                match &item.kind {
                    ItemKind::Struct(s) => {
                        let s_sym = self
                            .structs
                            .get(&s.name)
                            .map(|i| i.symbol_id)
                            .unwrap_or_else(|| {
                                self.alloc_external_symbol(
                                    s.name.clone(),
                                    SymbolKind::Struct,
                                    SymbolOrigin {
                                        module: pkg.name.clone(),
                                        file_path: pkg.source_path.clone(),
                                        def_span: s.name_span,
                                    },
                                    Ty::Struct(s.name.clone()),
                                    None,
                                )
                            });
                        let mut fields = IndexMap::new();
                        let mut field_symbols = IndexMap::new();
                        let mut required_fields = Vec::new();
                        self.push_generics(&s.generics);
                        for f in &s.fields {
                            let fty = self.resolve_type(&f.ty);
                            let fsym = self.alloc_external_symbol(
                                f.name.clone(),
                                SymbolKind::Field,
                                SymbolOrigin {
                                    module: pkg.name.clone(),
                                    file_path: pkg.source_path.clone(),
                                    def_span: f.name_span,
                                },
                                fty.clone(),
                                Some(s.name.clone()),
                            );
                            self.set_symbol_doc(fsym, f.doc.clone());
                            if f.default.is_none() {
                                required_fields.push(f.name.clone());
                            }
                            fields.insert(f.name.clone(), fty);
                            field_symbols.insert(f.name.clone(), fsym);
                        }
                        self.pop_generics(&s.generics);
                        self.structs.insert(
                            s.name.clone(),
                            StructInfo {
                                name: s.name.clone(),
                                generics: s.generics.clone(),
                                base_name: None,
                                type_args: Vec::new(),
                                fields,
                                field_symbols,
                                required_fields,
                                symbol_id: s_sym,
                            },
                        );
                    }
                    ItemKind::Enum(e) => {
                        let e_sym = self
                            .enums
                            .get(&e.name)
                            .map(|i| i.symbol_id)
                            .unwrap_or_else(|| {
                                self.alloc_external_symbol(
                                    e.name.clone(),
                                    SymbolKind::Enum,
                                    SymbolOrigin {
                                        module: pkg.name.clone(),
                                        file_path: pkg.source_path.clone(),
                                        def_span: e.name_span,
                                    },
                                    Ty::Enum(e.name.clone()),
                                    None,
                                )
                            });
                        self.push_generics(&e.generics);
                        let mut variants = IndexMap::new();
                        for (idx, v) in e.variants.iter().enumerate() {
                            let fields: Vec<(Option<String>, Ty)> = v
                                .fields
                                .iter()
                                .map(|(fname, fty)| (fname.clone(), self.resolve_type(fty)))
                                .collect();
                            let vsym = self.alloc_external_symbol(
                                v.name.clone(),
                                SymbolKind::EnumVariant,
                                SymbolOrigin {
                                    module: pkg.name.clone(),
                                    file_path: pkg.source_path.clone(),
                                    def_span: v.name_span,
                                },
                                Ty::Enum(e.name.clone()),
                                Some(e.name.clone()),
                            );
                            self.set_symbol_doc(vsym, v.doc.clone());
                            variants.insert(
                                v.name.clone(),
                                EnumVariantInfo {
                                    name: v.name.clone(),
                                    index: idx,
                                    fields,
                                    span: v.span,
                                    symbol_id: vsym,
                                    doc: v.doc.clone(),
                                },
                            );
                        }
                        self.pop_generics(&e.generics);
                        self.enums.insert(
                            e.name.clone(),
                            EnumInfo {
                                name: e.name.clone(),
                                generics: e.generics.clone(),
                                base_name: None,
                                type_args: Vec::new(),
                                variants,
                                symbol_id: e_sym,
                            },
                        );
                    }
                    _ => {}
                }
            }

            self.visible_modules = prev_vis_mods;
            self.visible_extern_types = prev_vis_ext;
            self.visible_structs = prev_vis_structs;
            self.visible_enums = prev_vis_enums;
            self.visible_traits = prev_vis_traits;
            self.module_aliases = prev_mod_aliases;
            self.type_aliases = prev_type_aliases;
            self.diags = prev_diags;
            self.refs = prev_refs;
            self.seen_refs = prev_seen_refs;
            self.builtin_refs = prev_brefs;
        }

        // Pass B: register package functions, constants, and `impl` methods.
        for pkg in packages {
            let mut mod_fns = IndexMap::new();
            let mut mod_fn_symbols = IndexMap::new();
            let mut mod_consts = IndexMap::new();
            let mut mod_const_symbols = IndexMap::new();

            let prev_vis_mods = self.visible_modules.clone();
            let prev_vis_ext = self.visible_extern_types.clone();
            let prev_vis_structs = self.visible_structs.clone();
            let prev_vis_enums = self.visible_enums.clone();
            let prev_vis_traits = self.visible_traits.clone();
            let prev_mod_aliases = self.module_aliases.clone();
            let prev_type_aliases = self.type_aliases.clone();
            let prev_diags = std::mem::take(&mut self.diags);
            let prev_refs = std::mem::take(&mut self.refs);
            let prev_seen_refs = std::mem::take(&mut self.seen_refs);
            let prev_brefs = std::mem::take(&mut self.builtin_refs);

            for item in &pkg.program.items {
                match &item.kind {
                    ItemKind::Use(u) => self.apply_use_item(u, item.span, false),
                    ItemKind::ExternType(et) => {
                        self.visible_extern_types
                            .insert(et.name.clone(), et.name.clone());
                    }
                    ItemKind::Struct(s) => {
                        self.visible_structs
                            .insert(s.name.clone(), s.name.clone());
                    }
                    ItemKind::Enum(e) => {
                        self.visible_enums
                            .insert(e.name.clone(), e.name.clone());
                    }
                    ItemKind::Trait(t) => {
                        self.visible_traits
                            .insert(t.name.clone(), t.name.clone());
                    }
                    _ => {}
                }
            }
            for item in &pkg.program.items {
                if let ItemKind::TypeAlias(a) = &item.kind {
                    let resolved = self.resolve_type(&a.ty);
                    let sym = self
                        .modules
                        .get(&pkg.name)
                        .and_then(|m| m.type_aliases.get(&a.name).map(|(_, s)| *s))
                        .unwrap_or_else(|| {
                            self.alloc_external_symbol(
                                a.name.clone(),
                                SymbolKind::TypeAlias,
                                SymbolOrigin {
                                    module: pkg.name.clone(),
                                    file_path: pkg.source_path.clone(),
                                    def_span: a.name_span,
                                },
                                resolved.clone(),
                                None,
                            )
                        });
                    self.type_aliases.insert(a.name.clone(), (resolved, sym));
                }
            }

            for item in &pkg.program.items {
                match &item.kind {
                    ItemKind::Fn(f)
                        if item.is_pub && !item.attrs.iter().any(|a| a.name == "test") =>
                    {
                        let mut callable = self.build_callable_from_fn(f, false, item.doc.clone());
                        let fn_ty = Ty::Fn {
                            params: callable.params.iter().map(|p| p.ty.clone()).collect(),
                            param_muts: callable.params.iter().map(|p| p.is_mut).collect(),
                            ret: Box::new(callable.ret.clone()),
                        };
                        let fsym = self.alloc_external_symbol(
                            f.name.clone(),
                            SymbolKind::Function,
                            SymbolOrigin {
                                module: pkg.name.clone(),
                                file_path: pkg.source_path.clone(),
                                def_span: f.name_span,
                            },
                            fn_ty,
                            None,
                        );
                        self.set_symbol_doc(fsym, callable.doc.clone());
                        callable.symbol_id = Some(fsym);
                        mod_fn_symbols.insert(f.name.clone(), fsym);
                        mod_fns.insert(f.name.clone(), callable);
                    }
                    ItemKind::ExternFn(ef) if item.is_pub => {
                        let mut callable = self.build_callable_from_extern_fn(ef, item.doc.clone());
                        let fn_ty = Ty::Fn {
                            params: callable.params.iter().map(|p| p.ty.clone()).collect(),
                            param_muts: callable.params.iter().map(|p| p.is_mut).collect(),
                            ret: Box::new(callable.ret.clone()),
                        };
                        let fsym = self.alloc_external_symbol(
                            ef.name.clone(),
                            SymbolKind::Function,
                            SymbolOrigin {
                                module: pkg.name.clone(),
                                file_path: pkg.source_path.clone(),
                                def_span: ef.name_span,
                            },
                            fn_ty,
                            None,
                        );
                        self.set_symbol_doc(fsym, callable.doc.clone());
                        callable.symbol_id = Some(fsym);
                        mod_fn_symbols.insert(ef.name.clone(), fsym);
                        mod_fns.insert(ef.name.clone(), callable);
                    }
                    ItemKind::Const(c) if item.is_pub => {
                        let ty = self.resolve_type(&c.ty);
                        let csym = self.alloc_external_symbol(
                            c.name.clone(),
                            SymbolKind::Const,
                            SymbolOrigin {
                                module: pkg.name.clone(),
                                file_path: pkg.source_path.clone(),
                                def_span: c.name_span,
                            },
                            ty.clone(),
                            None,
                        );
                        self.set_symbol_doc(csym, item.doc.clone());
                        mod_const_symbols.insert(c.name.clone(), csym);
                        mod_consts.insert(
                            c.name.clone(),
                            ModuleConstInfo {
                                name: c.name.clone(),
                                ty,
                                doc: item.doc.clone(),
                            },
                        );
                    }
                    ItemKind::Trait(td) => {
                        self.register_trait(td, item.doc.clone(), item.span);
                    }
                    ItemKind::Impl(imp) => {
                        let target_name = match &imp.target_ty.kind {
                            TypeKind::Path { name, .. } => name.clone(),
                            _ => continue,
                        };
                        self.push_generics(&imp.generics);
                        let self_ty = self.resolve_type(&imp.target_ty);
                        let impl_key = Self::impl_target_key(&self_ty, &target_name, &imp.generics);
                        let prev_self = self.active_self_ty.replace(self_ty.clone());
                        let mut impl_callables = Vec::new();
                        for m in &imp.methods {
                            let mut callable = self.build_callable_from_fn(m, true, m.doc.clone());
                            if !imp.generics.is_empty() {
                                let mut combined = imp.generics.clone();
                                combined.extend(callable.generics.clone());
                                callable.generics = combined;
                            }
                            let m_ty = Ty::Fn {
                                params: callable.params.iter().map(|p| p.ty.clone()).collect(),
                                param_muts: callable.params.iter().map(|p| p.is_mut).collect(),
                                ret: Box::new(callable.ret.clone()),
                            };
                            let msym = self.alloc_external_symbol(
                                m.name.clone(),
                                SymbolKind::Method,
                                SymbolOrigin {
                                    module: pkg.name.clone(),
                                    file_path: pkg.source_path.clone(),
                                    def_span: m.name_span,
                                },
                                m_ty,
                                Some(impl_key.clone()),
                            );
                            self.set_symbol_doc(msym, callable.doc.clone());
                            callable.symbol_id = Some(msym);
                            impl_callables.push((m, callable.clone()));
                            self.methods
                                .entry(impl_key.clone())
                                .or_default()
                                .insert(m.name.clone(), callable);
                        }
                        if let Some(tname) = &imp.trait_name {
                            let pairs: Vec<(&FnDecl, &CallableInfo)> =
                                impl_callables.iter().map(|(m, c)| (*m, c)).collect();
                            self.validate_trait_impl(tname, &impl_key, &self_ty, &pairs, item.span);
                        }
                        self.pop_generics(&imp.generics);
                        self.active_self_ty = prev_self;
                    }
                    _ => {}
                }
            }

            self.visible_modules = prev_vis_mods;
            self.visible_extern_types = prev_vis_ext;
            self.visible_structs = prev_vis_structs;
            self.visible_enums = prev_vis_enums;
            self.visible_traits = prev_vis_traits;
            self.module_aliases = prev_mod_aliases;
            self.type_aliases = prev_type_aliases;
            self.diags = prev_diags;
            self.refs = prev_refs;
            self.seen_refs = prev_seen_refs;
            self.builtin_refs = prev_brefs;

            if let Some(m) = self.modules.get_mut(&pkg.name) {
                m.functions = mod_fns;
                m.fn_symbols = mod_fn_symbols;
                m.consts = mod_consts;
                m.const_symbols = mod_const_symbols;
            }
        }

        // Pass C: type-check every package's function bodies, `impl` methods, consts, and
        // struct field defaults into per-package `pkg_expr_types` / `pkg_unit_scales` so
        // MIR lowering of imported `.sci` packages has exact expression types without span collisions.
        for pkg in packages {
            let prev_vis_mods = self.visible_modules.clone();
            let prev_vis_ext = self.visible_extern_types.clone();
            let prev_vis_structs = self.visible_structs.clone();
            let prev_vis_enums = self.visible_enums.clone();
            let prev_vis_traits = self.visible_traits.clone();
            let prev_mod_aliases = self.module_aliases.clone();
            let prev_type_aliases = self.type_aliases.clone();
            let prev_functions = self.functions.clone();
            let prev_extern_fns = self.extern_fns.clone();
            let prev_consts = self.consts.clone();
            let prev_const_ints = self.const_ints.clone();
            let prev_diags = std::mem::take(&mut self.diags);
            let prev_inlay = std::mem::take(&mut self.inlay_hints);
            let prev_refs = std::mem::take(&mut self.refs);
            let prev_seen_refs = std::mem::take(&mut self.seen_refs);
            let prev_calls = std::mem::take(&mut self.calls);
            let prev_brefs = std::mem::take(&mut self.builtin_refs);
            let prev_str_spans = std::mem::take(&mut self.string_spans);
            let prev_ad = std::mem::take(&mut self.ad_deriv_requests);
            let prev_symbols_len = self.symbols.len();

            self.active_pkg = Some(pkg.name.clone());

            for item in &pkg.program.items {
                match &item.kind {
                    ItemKind::Use(u) => self.apply_use_item(u, item.span, false),
                    ItemKind::ExternType(et) => {
                        self.visible_extern_types
                            .insert(et.name.clone(), et.name.clone());
                    }
                    ItemKind::Struct(s) => {
                        self.visible_structs
                            .insert(s.name.clone(), s.name.clone());
                    }
                    ItemKind::Enum(e) => {
                        self.visible_enums
                            .insert(e.name.clone(), e.name.clone());
                    }
                    ItemKind::Trait(t) => {
                        self.visible_traits
                            .insert(t.name.clone(), t.name.clone());
                    }
                    _ => {}
                }
            }
            for item in &pkg.program.items {
                if let ItemKind::TypeAlias(a) = &item.kind {
                    let resolved = self.resolve_type(&a.ty);
                    let sym = self.alloc_symbol(
                        a.name.clone(),
                        SymbolKind::TypeAlias,
                        Span::DUMMY,
                        Span::DUMMY,
                        resolved.clone(),
                        false,
                        None,
                    );
                    self.type_aliases.insert(a.name.clone(), (resolved, sym));
                }
            }
            for item in &pkg.program.items {
                match &item.kind {
                    ItemKind::Fn(f) if !item.attrs.iter().any(|a| a.name == "test") => {
                        self.push_generics(&f.generics);
                        let params: Vec<(String, Ty)> = f
                            .params
                            .iter()
                            .map(|p| (p.name.clone(), self.resolve_type(&p.ty)))
                            .collect();
                        let param_muts: Vec<bool> = f.params.iter().map(|p| p.is_mut).collect();
                        let required_params =
                            f.params.iter().filter(|p| p.default.is_none()).count();
                        let ret = f
                            .ret_ty
                            .as_ref()
                            .map(|t| self.resolve_type(t))
                            .unwrap_or(Ty::Unit);
                        self.pop_generics(&f.generics);
                        self.functions.insert(
                            f.name.clone(),
                            FnInfo {
                                name: f.name.clone(),
                                generics: f.generics.clone(),
                                params,
                                param_muts,
                                required_params,
                                ret,
                                symbol_id: None,
                                doc: item.doc.clone(),
                            },
                        );
                    }
                    ItemKind::ExternFn(ef) => {
                        let callable = self.build_callable_from_extern_fn(ef, item.doc.clone());
                        self.extern_fns.insert(ef.name.clone(), callable);
                    }
                    ItemKind::Const(c) => {
                        let ty = self.resolve_type(&c.ty);
                        if let Some(v) = self.eval_const_int(&c.value) {
                            self.const_ints.insert(c.name.clone(), v);
                        }
                        self.consts.insert(c.name.clone(), (ty, None));
                    }
                    _ => {}
                }
            }

            for item in &pkg.program.items {
                match &item.kind {
                    ItemKind::Fn(f) if !item.attrs.iter().any(|a| a.name == "test") => {
                        self.check_fn(f);
                    }
                    ItemKind::Impl(imp) => {
                        self.push_generics(&imp.generics);
                        let self_ty = self.resolve_type(&imp.target_ty);
                        let prev_self = self.active_self_ty.replace(self_ty);
                        for m in &imp.methods {
                            self.check_fn(m);
                        }
                        self.pop_generics(&imp.generics);
                        self.active_self_ty = prev_self;
                    }
                    ItemKind::Const(c) => {
                        let expected = self.resolve_type(&c.ty);
                        let got = self.check_expr_expected(&c.value, Some(&expected));
                        self.expect_compatible(&expected, &got, c.value.span);
                    }
                    ItemKind::Struct(s) => {
                        for f in &s.fields {
                            if let Some(def) = &f.default {
                                let expected = self.resolve_type(&f.ty);
                                let got = self.check_expr_expected(def, Some(&expected));
                                self.expect_compatible(&expected, &got, def.span);
                            }
                        }
                    }
                    _ => {}
                }
            }

            self.active_pkg = None;
            self.visible_modules = prev_vis_mods;
            self.visible_extern_types = prev_vis_ext;
            self.visible_structs = prev_vis_structs;
            self.visible_enums = prev_vis_enums;
            self.visible_traits = prev_vis_traits;
            self.module_aliases = prev_mod_aliases;
            self.type_aliases = prev_type_aliases;
            self.functions = prev_functions;
            self.extern_fns = prev_extern_fns;
            self.consts = prev_consts;
            self.const_ints = prev_const_ints;
            let pkg_diags = std::mem::replace(&mut self.diags, prev_diags);
            if pkg_diags.has_errors() && pkg.source_path.is_some() {
                let pkg_display = pkg.path.join(".");
                let file_hint = pkg
                    .source_path
                    .as_ref()
                    .map(|p| format!(" ({})", p.display()))
                    .unwrap_or_default();
                for d in pkg_diags.items() {
                    if d.severity == sciscript_diag::Severity::Error {
                        let mut err = Diagnostic::error(format!(
                            "in imported package `{pkg_display}`{file_hint}: {}",
                            d.message
                        ));
                        if let Some(code) = d.code {
                            err = err.with_code(code);
                        }
                        self.diags.push(err);
                    }
                }
            }
            self.inlay_hints = prev_inlay;
            self.refs = prev_refs;
            self.seen_refs = prev_seen_refs;
            self.calls = prev_calls;
            self.builtin_refs = prev_brefs;
            self.string_spans = prev_str_spans;
            self.ad_deriv_requests = prev_ad;
            self.symbols.truncate(prev_symbols_len);
        }
    }

    fn alloc_symbol(
        &mut self,
        name: String,
        kind: SymbolKind,
        def_span: Span,
        full_span: Span,
        ty: Ty,
        mutable: bool,
        container: Option<String>,
    ) -> SymbolId {
        let id = SymbolId(self.symbols.len() as u32);
        self.symbols.push(SymbolDef {
            id,
            name,
            kind,
            def_span,
            full_span,
            origin: None,
            ty,
            mutable,
            is_test: false,
            container,
            doc: None,
        });
        id
    }

    fn alloc_external_symbol(
        &mut self,
        name: String,
        kind: SymbolKind,
        origin: SymbolOrigin,
        ty: Ty,
        container: Option<String>,
    ) -> SymbolId {
        let id = SymbolId(self.symbols.len() as u32);
        self.symbols.push(SymbolDef {
            id,
            name,
            kind,
            def_span: Span::DUMMY,
            full_span: Span::DUMMY,
            origin: Some(origin),
            ty,
            mutable: false,
            is_test: false,
            container,
            doc: None,
        });
        id
    }

    fn set_symbol_doc(&mut self, id: SymbolId, doc: Option<String>) {
        self.symbols[id.0 as usize].doc = doc;
    }

    fn record_ref(&mut self, symbol: SymbolId, span: Span) {
        if !span.is_empty() && self.seen_refs.insert((symbol, span.start, span.end)) {
            self.refs.push(SymbolRef {
                symbol,
                span,
                is_write: false,
            });
        }
    }

    fn mark_ref_write(&mut self, span: Span) {
        for r in self.refs.iter_mut().rev() {
            if r.span == span {
                r.is_write = true;
                break;
            }
        }
    }

    fn register_builtins(&mut self) {
        self.consts
            .insert("PI".into(), (Ty::float_dimless(), None));
        self.consts
            .insert("TAU".into(), (Ty::float_dimless(), None));
        self.consts
            .insert("E".into(), (Ty::float_dimless(), None));

        for name in [
            "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "ln",
            "log10", "log2", "floor", "ceil", "round", "cbrt",
        ] {
            self.functions.insert(
                name.into(),
                FnInfo {
                    name: name.into(),
                    generics: Vec::new(),
                    params: vec![("x".into(), Ty::float_dimless())],
                    param_muts: vec![false],
                    required_params: 1,
                    ret: Ty::float_dimless(),
                    symbol_id: None,
                    doc: None,
                },
            );
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(IndexMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn define_var(&mut self, name: String, ty: Ty, mutable: bool, sym: Option<SymbolId>) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, VarBinding { ty, mutable, sym });
        }
    }

    fn lookup_var(&self, name: &str) -> Option<VarBinding> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    fn record_ty(&mut self, span: Span, ty: &Ty) {
        if !span.is_empty() {
            if let Some(pkg) = &self.active_pkg {
                self.pkg_expr_types
                    .entry(pkg.clone())
                    .or_default()
                    .insert((span.start, span.end), ty.clone());
            } else {
                self.expr_types.insert((span.start, span.end), ty.clone());
            }
        }
    }

    fn record_unit_scale(&mut self, span: Span, scale: UnitScale) {
        if !span.is_empty() {
            if let Some(pkg) = &self.active_pkg {
                self.pkg_unit_scales
                    .entry(pkg.clone())
                    .or_default()
                    .insert((span.start, span.end), scale);
            } else {
                self.unit_scales.insert((span.start, span.end), scale);
            }
        }
    }

    fn apply_use_item(&mut self, u: &UseDecl, span: Span, report_errors: bool) {
        if u.path.is_empty() || u.path.iter().any(|s| s.is_empty() || s == "<error>") {
            return;
        }
        // Resolve `use a.b`, `use a.b as alias`, `use a.b.{x, y}`, or `use a.b.item`
        let mut matched_mod: Option<(String, Option<String>)> = None;
        for (mname, minfo) in &self.modules {
            if minfo.path == u.path {
                matched_mod = Some((mname.clone(), None));
                break;
            }
            if u.imports.is_none()
                && u.path.len() == minfo.path.len() + 1
                && u.path[..minfo.path.len()] == minfo.path[..]
            {
                matched_mod = Some((mname.clone(), Some(u.path.last().unwrap().clone())));
                break;
            }
        }
        // Fallback for sibling/relative imports (e.g. `use beam_elements` inside `elements/elements.sci`
        // when the module was already discovered as `elements.beam_elements`).
        if matched_mod.is_none() {
            if u.path.len() == 1 {
                if let Some((mname, _)) = self
                    .modules
                    .iter()
                    .find(|(_, mi)| mi.name == u.path[0] && mi.path.first().map(String::as_str) != Some("std"))
                {
                    matched_mod = Some((mname.clone(), None));
                }
            } else if u.imports.is_none() && u.path.len() == 2 {
                if let Some((mname, _)) = self
                    .modules
                    .iter()
                    .find(|(_, mi)| mi.name == u.path[0] && mi.path.first().map(String::as_str) != Some("std"))
                {
                    matched_mod = Some((mname.clone(), Some(u.path[1].clone())));
                }
            }
        }
        if let Some((canonical, single_member)) = matched_mod {
            if let Some(minfo) = self.modules.get(&canonical).cloned() {
                if let Some(list) = &u.imports {
                    if let Some(&mod_span) = u.path_spans.last() {
                        self.record_ref(minfo.symbol_id, mod_span);
                    }
                    for (idx, item_name) in list.iter().enumerate() {
                        if item_name.is_empty() || item_name == "<error>" {
                            continue;
                        }
                        let ispan = u.import_spans.get(idx).copied().unwrap_or(Span::DUMMY);
                        if item_name == "self" {
                            let local_name = u.alias.clone().unwrap_or_else(|| canonical.clone());
                            self.visible_modules
                                .insert(local_name.clone(), canonical.clone());
                            if local_name != canonical {
                                self.module_aliases.insert(local_name, canonical.clone());
                            }
                            self.record_ref(minfo.symbol_id, ispan);
                            if let Some(aspan) = u.alias_span {
                                self.record_ref(minfo.symbol_id, aspan);
                            }
                        } else if let Some(cinfo) = minfo.consts.get(item_name) {
                            let csym = minfo.const_symbols.get(item_name).copied();
                            if let Some(s) = csym {
                                self.record_ref(s, ispan);
                            }
                            self.consts
                                .insert(item_name.clone(), (cinfo.ty.clone(), csym));
                        } else if let Some(finfo) = minfo.functions.get(item_name) {
                            if let Some(s) = finfo.symbol_id {
                                self.record_ref(s, ispan);
                            }
                            self.extern_fns.insert(item_name.clone(), finfo.clone());
                        } else if let Some((aty, asym)) = minfo.type_aliases.get(item_name) {
                            self.record_ref(*asym, ispan);
                            self.type_aliases
                                .insert(item_name.clone(), (aty.clone(), *asym));
                        } else if minfo.exported_types.contains(item_name) {
                            if let Some(&tsym) = minfo.type_symbols.get(item_name) {
                                self.record_ref(tsym, ispan);
                            }
                            if self.structs.contains_key(item_name) {
                                self.visible_structs
                                    .insert(item_name.clone(), item_name.clone());
                            } else if self.enums.contains_key(item_name) {
                                self.visible_enums
                                    .insert(item_name.clone(), item_name.clone());
                            } else if self.traits.contains_key(item_name) {
                                self.visible_traits
                                    .insert(item_name.clone(), item_name.clone());
                            } else {
                                self.visible_extern_types
                                    .insert(item_name.clone(), item_name.clone());
                            }
                        } else if report_errors {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "module `{}` has no exported item `{item_name}`",
                                    minfo.path.join(".")
                                ))
                                .with_code("E0202")
                                .with_label(
                                    if ispan.is_empty() { span } else { ispan },
                                    "unknown imported item",
                                ),
                            );
                        }
                    }
                } else if let Some(item_name) = single_member {
                    if u.path_spans.len() >= 2 {
                        self.record_ref(minfo.symbol_id, u.path_spans[u.path_spans.len() - 2]);
                    }
                    let ispan = u.path_spans.last().copied().unwrap_or(Span::DUMMY);
                    let local_item = u.alias.clone().unwrap_or_else(|| item_name.clone());
                    if let Some(cinfo) = minfo.consts.get(&item_name) {
                        let csym = minfo.const_symbols.get(&item_name).copied();
                        if let Some(s) = csym {
                            self.record_ref(s, ispan);
                            if let Some(aspan) = u.alias_span {
                                self.record_ref(s, aspan);
                            }
                        }
                        self.consts.insert(local_item, (cinfo.ty.clone(), csym));
                    } else if let Some(finfo) = minfo.functions.get(&item_name) {
                        if let Some(s) = finfo.symbol_id {
                            self.record_ref(s, ispan);
                            if let Some(aspan) = u.alias_span {
                                self.record_ref(s, aspan);
                            }
                        }
                        self.extern_fns.insert(local_item, finfo.clone());
                    } else if let Some((aty, asym)) = minfo.type_aliases.get(&item_name) {
                        self.record_ref(*asym, ispan);
                        if let Some(aspan) = u.alias_span {
                            self.record_ref(*asym, aspan);
                        }
                        self.type_aliases.insert(local_item, (aty.clone(), *asym));
                    } else if minfo.exported_types.contains(&item_name) {
                        if let Some(&tsym) = minfo.type_symbols.get(&item_name) {
                            self.record_ref(tsym, ispan);
                            if let Some(aspan) = u.alias_span {
                                self.record_ref(tsym, aspan);
                            }
                        }
                        if self.structs.contains_key(&item_name) {
                            self.visible_structs.insert(local_item, item_name);
                        } else if self.enums.contains_key(&item_name) {
                            self.visible_enums.insert(local_item, item_name);
                        } else if self.traits.contains_key(&item_name) {
                            self.visible_traits.insert(local_item, item_name);
                        } else {
                            self.visible_extern_types.insert(local_item, item_name);
                        }
                    } else if report_errors {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "module `{}` has no exported item `{item_name}`",
                                minfo.path.join(".")
                            ))
                            .with_code("E0202")
                            .with_label(
                                if ispan.is_empty() { span } else { ispan },
                                "unknown imported item",
                            ),
                        );
                    }
                } else {
                    if let Some(&mod_span) = u.path_spans.last() {
                        self.record_ref(minfo.symbol_id, mod_span);
                    }
                    if let Some(aspan) = u.alias_span {
                        self.record_ref(minfo.symbol_id, aspan);
                    }
                    let local_name = u.alias.clone().unwrap_or_else(|| canonical.clone());
                    self.visible_modules
                        .insert(local_name.clone(), canonical.clone());
                    if local_name != canonical {
                        self.module_aliases.insert(local_name, canonical.clone());
                    }
                }
            } else {
                let target_span = u.path_spans.last().copied().unwrap_or(span);
                self.builtin_refs
                    .push((target_span, format!("mod:{canonical}")));
            }
        } else if u.path.len() >= 2 && u.path[0] == "std" && u.path[1] == "ad" {
            const AD_EXPORTS: &[&str] = &[
                "deriv",
                "grad",
                "value_and_deriv",
                "value_and_grad",
                "stop_grad",
            ];
            let mod_span = u.path_spans.get(1).copied().unwrap_or(span);
            if u.path.len() == 2 {
                if let Some(list) = &u.imports {
                    self.builtin_refs.push((mod_span, "mod:ad".into()));
                    for (idx, item_name) in list.iter().enumerate() {
                        if item_name.is_empty() || item_name == "<error>" {
                            continue;
                        }
                        let ispan = u.import_spans.get(idx).copied().unwrap_or(Span::DUMMY);
                        if item_name == "self" {
                            let local_name = u.alias.clone().unwrap_or_else(|| "ad".into());
                            self.visible_modules.insert(local_name.clone(), "ad".into());
                            if let Some(alias) = &u.alias {
                                self.module_aliases.insert(alias.clone(), "ad".into());
                            }
                            self.builtin_refs.push((ispan, "mod:ad".into()));
                        } else if AD_EXPORTS.contains(&item_name.as_str()) {
                            self.builtin_refs.push((ispan, format!("ad.{item_name}")));
                        } else if report_errors {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "module `std.ad` has no exported item `{item_name}`"
                                ))
                                .with_code("E0202")
                                .with_label(
                                    if ispan.is_empty() { span } else { ispan },
                                    "unknown imported item",
                                ),
                            );
                        }
                    }
                } else {
                    let local_name = u.alias.clone().unwrap_or_else(|| "ad".into());
                    self.visible_modules.insert(local_name.clone(), "ad".into());
                    if let Some(alias) = &u.alias {
                        self.module_aliases.insert(alias.clone(), "ad".into());
                    }
                    self.builtin_refs.push((mod_span, "mod:ad".into()));
                    if let Some(aspan) = u.alias_span {
                        self.builtin_refs.push((aspan, "mod:ad".into()));
                    }
                }
            } else if u.path.len() == 3 && u.imports.is_none() {
                let item_name = &u.path[2];
                let ispan = u.path_spans.get(2).copied().unwrap_or(span);
                self.builtin_refs.push((mod_span, "mod:ad".into()));
                if AD_EXPORTS.contains(&item_name.as_str()) {
                    self.builtin_refs.push((ispan, format!("ad.{item_name}")));
                } else if report_errors {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "module `std.ad` has no exported item `{item_name}`"
                        ))
                        .with_code("E0202")
                        .with_label(ispan, "unknown imported item"),
                    );
                }
            } else if report_errors {
                let err_span = u
                    .path_spans
                    .first()
                    .zip(u.path_spans.last())
                    .map(|(a, b)| a.merge(*b))
                    .unwrap_or(span);
                self.diags.push(
                    Diagnostic::error(format!("unknown module `{}`", u.path.join(".")))
                        .with_code("E0215")
                        .with_label(err_span, "module not found"),
                );
            }
        } else if report_errors {
            let err_span = u
                .path_spans
                .first()
                .zip(u.path_spans.last())
                .map(|(a, b)| a.merge(*b))
                .unwrap_or(span);
            let msg = if u.path == ["std"] && u.imports.is_none() {
                "cannot import bare namespace `std`; specify a standard-library module such as `use std.ode` or `use std.plot`"
                    .to_string()
            } else if u.path[0] == "std" {
                format!("unknown standard-library module `{}`", u.path.join("."))
            } else {
                format!(
                    "unknown module `{}` (no matching `.sci` file found)",
                    u.path.join(".")
                )
            };
            self.diags.push(
                Diagnostic::error(msg)
                    .with_code("E0215")
                    .with_label(err_span, "module not found"),
            );
        }
    }

    fn check_program(&mut self, prog: &Program) {
        // Pass 1: register units, dims, type aliases, enums, structs
        for item in &prog.items {
            match &item.kind {
                ItemKind::Use(u) => {
                    self.apply_use_item(u, item.span, true);
                }
                ItemKind::ExternType(et) => {
                    self.register_extern_type(et, &item.attrs, item.doc.clone(), item.span, true, None);
                }
                ItemKind::DimDecl(d) => match self.units.resolve(&d.unit_expr) {
                    Ok(u) => {
                        self.units.define(d.name.clone(), u);
                        let sid = self.alloc_symbol(
                            d.name.clone(),
                            SymbolKind::Unit,
                            d.name_span,
                            item.span,
                            Ty::Float(u.dim),
                            false,
                            None,
                        );
                        self.set_symbol_doc(sid, item.doc.clone());
                    }
                    Err(msg) => self.diags.push(
                        Diagnostic::error(msg)
                            .with_code("E0200")
                            .with_label(item.span, "invalid dimension definition"),
                    ),
                },
                ItemKind::UnitDecl(u) => {
                    if let Some(res) = self.eval_const_unit_expr(&u.expr) {
                        self.units.define(u.name.clone(), res);
                        let sid = self.alloc_symbol(
                            u.name.clone(),
                            SymbolKind::Unit,
                            u.name_span,
                            item.span,
                            Ty::Float(res.dim),
                            false,
                            None,
                        );
                        self.set_symbol_doc(sid, item.doc.clone());
                    }
                }
                ItemKind::TypeAlias(a) => {
                    let ty = self.resolve_type(&a.ty);
                    let sym = self.alloc_symbol(
                        a.name.clone(),
                        SymbolKind::TypeAlias,
                        a.name_span,
                        item.span,
                        ty.clone(),
                        false,
                        None,
                    );
                    self.set_symbol_doc(sym, item.doc.clone());
                    self.type_aliases.insert(a.name.clone(), (ty, sym));
                }
                ItemKind::Enum(e) => {
                    let sym = self.alloc_symbol(
                        e.name.clone(),
                        SymbolKind::Enum,
                        e.name_span,
                        item.span,
                        Ty::Enum(e.name.clone()),
                        false,
                        None,
                    );
                    self.set_symbol_doc(sym, item.doc.clone());
                    self.visible_enums.insert(e.name.clone(), e.name.clone());
                    // Pre-register so self-referential / mutually recursive fields resolve.
                    self.enums.insert(
                        e.name.clone(),
                        EnumInfo {
                            name: e.name.clone(),
                            generics: e.generics.clone(),
                            base_name: None,
                            type_args: Vec::new(),
                            variants: IndexMap::new(),
                            symbol_id: sym,
                        },
                    );
                    self.push_generics(&e.generics);
                    let mut variants = IndexMap::new();
                    for (idx, v) in e.variants.iter().enumerate() {
                        let fields = v
                            .fields
                            .iter()
                            .map(|(fname, fty)| (fname.clone(), self.resolve_type(fty)))
                            .collect();
                        let vsym = self.alloc_symbol(
                            v.name.clone(),
                            SymbolKind::EnumVariant,
                            v.name_span,
                            v.span,
                            Ty::Enum(e.name.clone()),
                            false,
                            Some(e.name.clone()),
                        );
                        self.set_symbol_doc(vsym, v.doc.clone());
                        variants.insert(
                            v.name.clone(),
                            EnumVariantInfo {
                                name: v.name.clone(),
                                index: idx,
                                fields,
                                span: v.span,
                                symbol_id: vsym,
                                doc: v.doc.clone(),
                            },
                        );
                    }
                    self.pop_generics(&e.generics);
                    self.enums.insert(
                        e.name.clone(),
                        EnumInfo {
                            name: e.name.clone(),
                            generics: e.generics.clone(),
                            base_name: None,
                            type_args: Vec::new(),
                            variants,
                            symbol_id: sym,
                        },
                    );
                }
                ItemKind::Trait(td) => {
                    self.register_trait(td, item.doc.clone(), item.span);
                }
                ItemKind::Struct(s) => {
                    let s_sym = self.alloc_symbol(
                        s.name.clone(),
                        SymbolKind::Struct,
                        s.name_span,
                        item.span,
                        Ty::Struct(s.name.clone()),
                        false,
                        None,
                    );
                    self.set_symbol_doc(s_sym, item.doc.clone());
                    self.push_generics(&s.generics);
                    let mut fields = IndexMap::new();
                    let mut field_symbols = IndexMap::new();
                    let mut required_fields = Vec::new();
                    for f in &s.fields {
                        let fty = self.resolve_type(&f.ty);
                        let fsym = self.alloc_symbol(
                            f.name.clone(),
                            SymbolKind::Field,
                            f.name_span,
                            f.span,
                            fty.clone(),
                            false,
                            Some(s.name.clone()),
                        );
                        self.set_symbol_doc(fsym, f.doc.clone());
                        if f.default.is_none() {
                            required_fields.push(f.name.clone());
                        }
                        fields.insert(f.name.clone(), fty);
                        field_symbols.insert(f.name.clone(), fsym);
                    }
                    self.pop_generics(&s.generics);
                    self.visible_structs
                        .insert(s.name.clone(), s.name.clone());
                    self.structs.insert(
                        s.name.clone(),
                        StructInfo {
                            name: s.name.clone(),
                            generics: s.generics.clone(),
                            base_name: None,
                            type_args: Vec::new(),
                            fields,
                            field_symbols,
                            required_fields,
                            symbol_id: s_sym,
                        },
                    );
                }
                _ => {}
            }
        }

        // Pass 2: collect function & const signatures
        for item in &prog.items {
            match &item.kind {
                ItemKind::Fn(f) => {
                    self.push_generics(&f.generics);
                    let params: Vec<(String, Ty)> = f
                        .params
                        .iter()
                        .map(|p| (p.name.clone(), self.resolve_type(&p.ty)))
                        .collect();
                    let param_muts: Vec<bool> = f.params.iter().map(|p| p.is_mut).collect();
                    let required_params = f.params.iter().filter(|p| p.default.is_none()).count();
                    let ret = f
                        .ret_ty
                        .as_ref()
                        .map(|t| self.resolve_type(t))
                        .unwrap_or(Ty::Unit);
                    self.pop_generics(&f.generics);
                    let fn_ty = Ty::Fn {
                        params: params.iter().map(|(_, t)| t.clone()).collect(),
                        param_muts: param_muts.clone(),
                        ret: Box::new(ret.clone()),
                    };
                    let is_test = item.attrs.iter().any(|a| a.name == "test");
                    let sym = self.alloc_symbol(
                        f.name.clone(),
                        SymbolKind::Function,
                        f.name_span,
                        item.span,
                        fn_ty,
                        false,
                        None,
                    );
                    self.symbols[sym.0 as usize].is_test = is_test;
                    self.set_symbol_doc(sym, item.doc.clone());
                    self.functions.insert(
                        f.name.clone(),
                        FnInfo {
                            name: f.name.clone(),
                            generics: f.generics.clone(),
                            params,
                            param_muts,
                            required_params,
                            ret,
                            symbol_id: Some(sym),
                            doc: item.doc.clone(),
                        },
                    );
                }
                ItemKind::ExternFn(ef) => {
                    let mut callable = self.build_callable_from_extern_fn(ef, item.doc.clone());
                    let fn_ty = Ty::Fn {
                        params: callable.params.iter().map(|p| p.ty.clone()).collect(),
                        param_muts: callable.params.iter().map(|p| p.is_mut).collect(),
                        ret: Box::new(callable.ret.clone()),
                    };
                    let sym = self.alloc_symbol(
                        ef.name.clone(),
                        SymbolKind::Function,
                        ef.name_span,
                        item.span,
                        fn_ty,
                        false,
                        None,
                    );
                    self.set_symbol_doc(sym, item.doc.clone());
                    callable.symbol_id = Some(sym);
                    self.extern_fns.insert(ef.name.clone(), callable);
                }
                ItemKind::Impl(imp) => {
                    let target_name = match &imp.target_ty.kind {
                        TypeKind::Path { name, .. } => name.clone(),
                        _ => continue,
                    };
                    self.push_generics(&imp.generics);
                    let self_ty = self.resolve_type(&imp.target_ty);
                    let impl_key = Self::impl_target_key(&self_ty, &target_name, &imp.generics);
                    let prev_self = self.active_self_ty.replace(self_ty.clone());
                    let mut impl_callables = Vec::new();
                    for m in &imp.methods {
                        let mut callable = self.build_callable_from_fn(m, true, m.doc.clone());
                        if !imp.generics.is_empty() {
                            let mut combined = imp.generics.clone();
                            combined.extend(callable.generics.clone());
                            callable.generics = combined;
                        }
                        let fn_ty = Ty::Fn {
                            params: callable.params.iter().map(|p| p.ty.clone()).collect(),
                            param_muts: callable.params.iter().map(|p| p.is_mut).collect(),
                            ret: Box::new(callable.ret.clone()),
                        };
                        let sym = self.alloc_symbol(
                            m.name.clone(),
                            SymbolKind::Method,
                            m.name_span,
                            m.name_span.merge(m.body.span),
                            fn_ty,
                            false,
                            Some(impl_key.clone()),
                        );
                        self.set_symbol_doc(sym, callable.doc.clone());
                        callable.symbol_id = Some(sym);
                        impl_callables.push((m, callable.clone()));
                        self.methods
                            .entry(impl_key.clone())
                            .or_default()
                            .insert(m.name.clone(), callable);
                    }
                    if let Some(tname) = &imp.trait_name {
                        let pairs: Vec<(&FnDecl, &CallableInfo)> =
                            impl_callables.iter().map(|(m, c)| (*m, c)).collect();
                        self.validate_trait_impl(tname, &impl_key, &self_ty, &pairs, item.span);
                    }
                    self.pop_generics(&imp.generics);
                    self.active_self_ty = prev_self;
                }
                ItemKind::Const(c) => {
                    let ty = self.resolve_type(&c.ty);
                    let sym = self.alloc_symbol(
                        c.name.clone(),
                        SymbolKind::Const,
                        c.name_span,
                        item.span,
                        ty.clone(),
                        false,
                        None,
                    );
                    self.set_symbol_doc(sym, item.doc.clone());
                    if let Some(v) = self.eval_const_int(&c.value) {
                        self.const_ints.insert(c.name.clone(), v);
                    }
                    self.consts.insert(c.name.clone(), (ty, Some(sym)));
                }
                _ => {}
            }
        }

        // Pass 3: typecheck function bodies, impl methods & consts
        for item in &prog.items {
            match &item.kind {
                ItemKind::Fn(f) => self.check_fn(f),
                ItemKind::Impl(imp) => {
                    let target_name = match &imp.target_ty.kind {
                        TypeKind::Path { name, .. } => name.clone(),
                        _ => String::new(),
                    };
                    self.push_generics(&imp.generics);
                    let self_ty = self.resolve_type(&imp.target_ty);
                    let impl_key = Self::impl_target_key(&self_ty, &target_name, &imp.generics);
                    let prev_self = self.active_self_ty.replace(self_ty);
                    for m in &imp.methods {
                        let m_sym = self
                            .methods
                            .get(&impl_key)
                            .and_then(|ms| ms.get(&m.name))
                            .and_then(|c| c.symbol_id);
                        let scope_name = if impl_key.is_empty() {
                            m.name.clone()
                        } else {
                            format!("{impl_key}.{}", m.name)
                        };
                        self.check_fn_with_meta(m, m_sym, scope_name);
                    }
                    self.pop_generics(&imp.generics);
                    self.active_self_ty = prev_self;
                }
                ItemKind::Const(c) => {
                    let expected = self.resolve_type(&c.ty);
                    let got = self.check_expr_expected(&c.value, Some(&expected));
                    self.expect_compatible(&expected, &got, c.value.span);
                }
                ItemKind::Struct(s) => {
                    for f in &s.fields {
                        if let Some(def) = &f.default {
                            let expected = self.resolve_type(&f.ty);
                            let got = self.check_expr_expected(def, Some(&expected));
                            self.expect_compatible(&expected, &got, def.span);
                        }
                    }
                }
                _ => {}
            }
        }

        // Pass 4: verify analytical differentiability for every `ad.deriv(f, x)` target
        self.validate_ad_requests(prog);
    }

    fn eval_const_unit_expr(&self, expr: &Expr) -> Option<ResolvedUnit> {
        match &expr.kind {
            ExprKind::UnitAttach { expr, unit } => {
                let u = self.units.resolve(unit).ok()?;
                let val = self.eval_const_float(expr)?;
                Some(ResolvedUnit {
                    dim: u.dim,
                    scale: UnitScale::linear(val * u.scale.factor),
                })
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_const_unit_expr(lhs)?;
                let r = self.eval_const_unit_expr(rhs)?;
                match op {
                    BinaryOp::Mul => Some(ResolvedUnit {
                        dim: l.dim.mul(r.dim),
                        scale: UnitScale::linear(l.scale.factor * r.scale.factor),
                    }),
                    BinaryOp::Div => Some(ResolvedUnit {
                        dim: l.dim.div(r.dim),
                        scale: UnitScale::linear(l.scale.factor / r.scale.factor),
                    }),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_const_float(&self, expr: &Expr) -> Option<f64> {
        match &expr.kind {
            ExprKind::Float(x) => Some(*x),
            ExprKind::Int(n) => Some(*n as f64),
            ExprKind::Ident(s) if s == "PI" => Some(std::f64::consts::PI),
            ExprKind::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
            } => Some(self.eval_const_float(lhs)? * self.eval_const_float(rhs)?),
            ExprKind::Binary {
                op: BinaryOp::Div,
                lhs,
                rhs,
            } => Some(self.eval_const_float(lhs)? / self.eval_const_float(rhs)?),
            _ => None,
        }
    }

    fn eval_const_int(&self, expr: &Expr) -> Option<i64> {
        match &expr.kind {
            ExprKind::Int(n) => Some(*n),
            ExprKind::Ident(name) => self.const_ints.get(name).copied(),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.eval_const_int(inner)?.checked_neg(),
            ExprKind::Unary {
                op: UnaryOp::Pos,
                expr: inner,
            } => self.eval_const_int(inner),
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_const_int(lhs)?;
                let r = self.eval_const_int(rhs)?;
                match op {
                    BinaryOp::Add => l.checked_add(r),
                    BinaryOp::Sub => l.checked_sub(r),
                    BinaryOp::Mul => l.checked_mul(r),
                    BinaryOp::Rem if r != 0 => l.checked_rem(r),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn resolve_shape_arg(&mut self, arg: &TypeArg, span: Span) -> ShapeDim {
        match arg {
            TypeArg::ConstInt(n) if *n >= 0 => ShapeDim::Const(*n as usize),
            TypeArg::ConstInt(n) => {
                self.diags.push(
                    Diagnostic::error(format!("tensor dimension cannot be negative: `{n}`"))
                        .with_code("E0301")
                        .with_label(span, "expected non-negative integer dimension or `?`"),
                );
                ShapeDim::Dynamic
            }
            TypeArg::Dynamic => ShapeDim::Dynamic,
            TypeArg::Type(TypeExpr {
                kind: TypeKind::Path { name, args },
                span: tspan,
            }) if args.is_empty() => {
                if self.active_const_params.contains(name) {
                    ShapeDim::Param(DimParamName::new(name))
                } else if let Some(&v) = self.const_ints.get(name) {
                    if let Some((_, Some(csym))) = self.consts.get(name) {
                        self.record_ref(*csym, *tspan);
                    }
                    if v >= 0 {
                        ShapeDim::Const(v as usize)
                    } else {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "tensor dimension constant `{name}` cannot be negative: `{v}`"
                            ))
                            .with_code("E0301")
                            .with_label(*tspan, "expected non-negative integer dimension"),
                        );
                        ShapeDim::Dynamic
                    }
                } else {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "unknown shape dimension `{name}` (use an integer literal, `?`, or `<const {name}: int>`)"
                        ))
                        .with_code("E0301")
                        .with_label(*tspan, "unknown dimension"),
                    );
                    ShapeDim::Dynamic
                }
            }
            _ => {
                self.diags.push(
                    Diagnostic::error("invalid tensor shape argument")
                        .with_code("E0301")
                        .with_label(span, "expected integer literal, `?`, or `const` generic parameter"),
                );
                ShapeDim::Dynamic
            }
        }
    }

    fn resolve_type(&mut self, ty: &TypeExpr) -> Ty {
        match &ty.kind {
            TypeKind::Unit { inner, unit } => {
                if let UnitExpr::Atom(dname) = unit {
                    if self.active_dim_params.contains(dname) {
                        return Ty::DimFloat(dname.clone());
                    }
                }
                let base = self.resolve_type(inner);
                if !base.is_numeric() && !base.is_numeric_container() && base != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "physical unit cannot be attached to non-numeric type `{base}`"
                        ))
                        .with_code("E0200")
                        .with_label(ty.span, "expected numeric type"),
                    );
                    return Ty::Error;
                }
                match self.units.resolve(unit) {
                    Ok(u) => base.with_dim(u.dim),
                    Err(msg) => {
                        self.diags.push(
                            Diagnostic::error(msg)
                                .with_code("E0200")
                                .with_label(ty.span, "invalid unit"),
                        );
                        Ty::Error
                    }
                }
            }
            TypeKind::Tuple(elems) => {
                if elems.is_empty() {
                    Ty::Unit
                } else {
                    Ty::Tuple(elems.iter().map(|t| self.resolve_type(t)).collect())
                }
            }
            TypeKind::Fn { params, ret } => {
                let p_tys: Vec<Ty> = params.iter().map(|t| self.resolve_type(t)).collect();
                let p_muts = vec![false; p_tys.len()];
                Ty::Fn {
                    params: p_tys,
                    param_muts: p_muts,
                    ret: Box::new(self.resolve_type(ret)),
                }
            }
            TypeKind::Path { name, args } => match name.as_str() {
                "Self" => {
                    let self_ty = self.active_self_ty.clone().unwrap_or(Ty::Error);
                    if !ty.span.is_empty() {
                        match &self_ty {
                            Ty::Struct(sname) => {
                                if let Some(info) = self.structs.get(sname) {
                                    self.record_ref(info.symbol_id, ty.span);
                                }
                            }
                            Ty::Enum(ename) => {
                                if let Some(info) = self.enums.get(ename) {
                                    self.record_ref(info.symbol_id, ty.span);
                                }
                            }
                            Ty::Handle(h) => {
                                if let Some(sym) = self.extern_types.get(h).and_then(|e| e.symbol_id)
                                {
                                    self.record_ref(sym, ty.span);
                                }
                            }
                            _ => {}
                        }
                    }
                    self_ty
                }
                "int" => Ty::Int,
                "float" => Ty::float_dimless(),
                "complex" => Ty::complex_dimless(),
                "bool" => Ty::Bool,
                "str" => Ty::Str,
                "bytes" => Ty::Bytes,
                "Vec" => {
                    if args.is_empty() || args.len() > 2 {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`Vec` expects 1 or 2 type arguments `Vec<T, N>`, found {}",
                                args.len()
                            ))
                            .with_code("E0301")
                            .with_label(ty.span, "expected `Vec<T>` or `Vec<T, N>`"),
                        );
                    }
                    let elem = args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.resolve_type(t)),
                            _ => None,
                        })
                        .unwrap_or_else(Ty::float_dimless);
                    let len = args
                        .get(1)
                        .map(|a| self.resolve_shape_arg(a, ty.span))
                        .unwrap_or(ShapeDim::Dynamic);
                    Ty::Vec(Box::new(elem), len)
                }
                "Mat" => {
                    if args.len() != 1 && args.len() != 3 {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`Mat` expects 1 or 3 type arguments `Mat<T, R, C>`, found {}",
                                args.len()
                            ))
                            .with_code("E0301")
                            .with_label(ty.span, "expected `Mat<T>` or `Mat<T, R, C>`"),
                        );
                    }
                    let elem = args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.resolve_type(t)),
                            _ => None,
                        })
                        .unwrap_or_else(Ty::float_dimless);
                    let r = args
                        .get(1)
                        .map(|a| self.resolve_shape_arg(a, ty.span))
                        .unwrap_or(ShapeDim::Dynamic);
                    let c = args
                        .get(2)
                        .map(|a| self.resolve_shape_arg(a, ty.span))
                        .unwrap_or(ShapeDim::Dynamic);
                    Ty::Mat(Box::new(elem), r, c)
                }
                "Tensor" => {
                    let elem = args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.resolve_type(t)),
                            _ => None,
                        })
                        .unwrap_or_else(Ty::float_dimless);
                    Ty::Vec(Box::new(elem), ShapeDim::Dynamic)
                }
                "Option" => {
                    let inner = args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.resolve_type(t)),
                            _ => None,
                        })
                        .unwrap_or_else(|| {
                            self.diags.push(
                                Diagnostic::error("`Option` requires 1 type argument `Option<T>`")
                                    .with_code("E0204")
                                    .with_label(ty.span, "missing type argument"),
                            );
                            Ty::Error
                        });
                    Ty::Option(Box::new(inner))
                }
                "Result" => {
                    let ok = args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.resolve_type(t)),
                            _ => None,
                        })
                        .unwrap_or_else(|| {
                            self.diags.push(
                                Diagnostic::error("`Result` requires 2 type arguments `Result<T, E>`")
                                    .with_code("E0204")
                                    .with_label(ty.span, "missing `Ok` type argument"),
                            );
                            Ty::Error
                        });
                    let err = args
                        .get(1)
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.resolve_type(t)),
                            _ => None,
                        })
                        .unwrap_or(Ty::Str);
                    Ty::Result(Box::new(ok), Box::new(err))
                }
                other => {
                    if args.is_empty() && self.active_type_params.iter().any(|p| p == other) {
                        Ty::TypeParam(other.to_string())
                    } else if let Some((aliased, sym)) = self.type_aliases.get(other).cloned() {
                        self.record_ref(sym, ty.span);
                        aliased
                    } else if let Some(canonical) = self.visible_structs.get(other).cloned() {
                        if let Some(info) = self.structs.get(&canonical) {
                            let sym = info.symbol_id;
                            self.record_ref(sym, ty.span);
                        }
                        if !args.is_empty()
                            || self
                                .structs
                                .get(&canonical)
                                .is_some_and(|i| !i.generics.is_empty())
                        {
                            let resolved_args = self.resolve_type_args_list(args);
                            self.instantiate_struct(&canonical, &resolved_args, ty.span)
                        } else {
                            Ty::Struct(canonical)
                        }
                    } else if let Some(canonical) = self.visible_enums.get(other).cloned() {
                        if let Some(info) = self.enums.get(&canonical) {
                            let sym = info.symbol_id;
                            self.record_ref(sym, ty.span);
                        }
                        if !args.is_empty()
                            || self
                                .enums
                                .get(&canonical)
                                .is_some_and(|i| !i.generics.is_empty())
                        {
                            let resolved_args = self.resolve_type_args_list(args);
                            self.instantiate_enum(&canonical, &resolved_args, ty.span)
                        } else {
                            Ty::Enum(canonical)
                        }
                    } else if let Some((mod_name, type_name)) = other.split_once('.') {
                        if let Some(canonical) = self.visible_modules.get(mod_name).cloned() {
                            if let Some(minfo) = self.modules.get(&canonical).cloned() {
                                if minfo.exported_types.iter().any(|t| t == type_name) {
                                    let mod_len = mod_name.len() as u32;
                                    let type_len = type_name.len() as u32;
                                    if ty.span.len() >= mod_len + 1 + type_len {
                                        let mspan = Span::new(
                                            ty.span.file,
                                            ty.span.start,
                                            ty.span.start + mod_len,
                                        );
                                        let tspan = Span::new(
                                            ty.span.file,
                                            ty.span.end - type_len,
                                            ty.span.end,
                                        );
                                        self.record_ref(minfo.symbol_id, mspan);
                                        if let Some(&tsym) = minfo.type_symbols.get(type_name) {
                                            self.record_ref(tsym, tspan);
                                        }
                                    } else if let Some(&tsym) = minfo.type_symbols.get(type_name) {
                                        self.record_ref(tsym, ty.span);
                                    }
                                    if let Some((aty, _)) = minfo.type_aliases.get(type_name) {
                                        return aty.clone();
                                    }
                                    if self.structs.contains_key(type_name) {
                                        if !args.is_empty()
                                            || self
                                                .structs
                                                .get(type_name)
                                                .is_some_and(|i| !i.generics.is_empty())
                                        {
                                            let resolved_args = self.resolve_type_args_list(args);
                                            return self.instantiate_struct(
                                                type_name,
                                                &resolved_args,
                                                ty.span,
                                            );
                                        }
                                        return Ty::Struct(type_name.to_string());
                                    }
                                    if self.enums.contains_key(type_name) {
                                        if !args.is_empty()
                                            || self
                                                .enums
                                                .get(type_name)
                                                .is_some_and(|i| !i.generics.is_empty())
                                        {
                                            let resolved_args = self.resolve_type_args_list(args);
                                            return self.instantiate_enum(
                                                type_name,
                                                &resolved_args,
                                                ty.span,
                                            );
                                        }
                                        return Ty::Enum(type_name.to_string());
                                    }
                                    return Ty::Handle(type_name.to_string());
                                }
                            }
                        }
                        self.diags.push(
                            Diagnostic::error(format!("unknown type `{other}`"))
                                .with_code("E0208")
                                .with_label(ty.span, "type not found in scope"),
                        );
                        Ty::Error
                    } else if let Some(canonical) = self.visible_extern_types.get(other).cloned() {
                        if let Some(sym) = self.extern_types.get(&canonical).and_then(|e| e.symbol_id)
                        {
                            self.record_ref(sym, ty.span);
                        }
                        Ty::Handle(canonical)
                    } else {
                        self.diags.push(
                            Diagnostic::error(format!("unknown type `{other}`"))
                                .with_code("E0208")
                                .with_label(ty.span, "type not found in scope"),
                        );
                        Ty::Error
                    }
                }
            },
        }
    }

    fn check_fn(&mut self, f: &FnDecl) {
        let fn_sym = self.functions.get(&f.name).and_then(|fi| fi.symbol_id);
        self.check_fn_with_meta(f, fn_sym, f.name.clone());
    }

    fn check_fn_with_meta(
        &mut self,
        f: &FnDecl,
        fn_sym: Option<SymbolId>,
        scope_name: String,
    ) {
        self.push_scope();
        self.push_generics(&f.generics);
        let ret_ty = f
            .ret_ty
            .as_ref()
            .map(|t| self.resolve_type(t))
            .unwrap_or(Ty::Unit);
        let prev_ret = self.current_ret.replace(ret_ty.clone());
        let prev_fn = self.current_fn_name.replace(scope_name.clone());
        let prev_fn_sym = std::mem::replace(&mut self.current_fn_sym, fn_sym);
        let prev_saw = self.saw_return;
        self.saw_return = false;

        for p in &f.params {
            let pty = self.resolve_type(&p.ty);
            if let Some(def_expr) = &p.default {
                let dt = self.check_expr_expected(def_expr, Some(&pty));
                self.expect_compatible(&pty, &dt, def_expr.span);
            }
            let sym = self.alloc_symbol(
                p.name.clone(),
                SymbolKind::Parameter,
                p.name_span,
                p.span,
                pty.clone(),
                p.is_mut,
                Some(scope_name.clone()),
            );
            self.record_ty(p.name_span, &pty);
            self.define_var(p.name.clone(), pty, p.is_mut, Some(sym));
        }

        let expected_body = if ret_ty != Ty::Unit && ret_ty != Ty::Error {
            Some(&ret_ty)
        } else {
            None
        };
        let body_ty = self.check_block_expected(&f.body, expected_body);
        if ret_ty != Ty::Unit && ret_ty != Ty::Error {
            if block_always_returns(&f.body) {
                // Every path explicitly returns; individual `return` statements were already checked.
            } else if let Some(tail) = &f.body.tail {
                if matches!(tail.kind, ExprKind::If { else_branch: None, .. }) {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "not all control-flow paths in `{}` return `{ret_ty}`",
                            f.name
                        ))
                        .with_code("E0204")
                        .with_label(
                            tail.span,
                            format!("missing `else` branch or trailing return value of type `{ret_ty}`"),
                        ),
                    );
                } else {
                    self.expect_compatible(&ret_ty, &body_ty, tail.span);
                }
            } else {
                self.diags.push(
                    Diagnostic::error(format!(
                        "function `{}` must return `{ret_ty}`, but not all paths return a value",
                        f.name
                    ))
                    .with_code("E0204")
                    .with_label(f.body.span, format!("expected return value of type `{ret_ty}`")),
                );
            }
        }

        self.current_ret = prev_ret;
        self.current_fn_name = prev_fn;
        self.current_fn_sym = prev_fn_sym;
        self.saw_return = prev_saw;
        self.pop_generics(&f.generics);
        self.pop_scope();
    }

    fn check_block(&mut self, blk: &Block) -> Ty {
        self.check_block_expected(blk, None)
    }

    fn check_block_expected(&mut self, blk: &Block, expected: Option<&Ty>) -> Ty {
        self.push_scope();
        for stmt in &blk.stmts {
            self.check_stmt(stmt);
        }
        let ty = match &blk.tail {
            Some(expr) => self.check_expr_expected(expr, expected),
            None => {
                if block_always_returns(blk) {
                    Ty::Never
                } else {
                    Ty::Unit
                }
            }
        };
        self.pop_scope();
        ty
    }

    fn check_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Let { pat, ty, value } => {
                let final_ty = if let Some(ann) = ty {
                    let expected = self.resolve_type(ann);
                    let val_ty = self.check_expr_expected(value, Some(&expected));
                    self.expect_compatible(&expected, &val_ty, value.span);
                    expected
                } else {
                    self.check_expr(value)
                };
                self.bind_pattern(pat, final_ty, false, stmt.span, ty.is_none());
            }
            StmtKind::Var {
                name,
                name_span,
                ty,
                value,
            } => {
                let final_ty = if let Some(ann) = ty {
                    let expected = self.resolve_type(ann);
                    let val_ty = self.check_expr_expected(value, Some(&expected));
                    self.expect_compatible(&expected, &val_ty, value.span);
                    expected
                } else {
                    self.check_expr(value)
                };
                if final_ty.is_mutable_ref() {
                    self.check_not_immutable_ref_alias(value, name);
                }
                let sym = self.alloc_symbol(
                    name.clone(),
                    SymbolKind::Variable,
                    *name_span,
                    stmt.span,
                    final_ty.clone(),
                    true,
                    self.current_fn_name.clone(),
                );
                self.record_ty(*name_span, &final_ty);
                if ty.is_none()
                    && final_ty != Ty::Error
                    && !matches!(&final_ty, Ty::Handle(h) if h.starts_with("mod:"))
                {
                    self.inlay_hints.push(InlayHintInfo {
                        offset: name_span.end,
                        label: format!(": {final_ty}"),
                    });
                }
                self.define_var(name.clone(), final_ty, true, Some(sym));
            }
            StmtKind::Return(opt) => {
                self.saw_return = true;
                let expected = self.current_ret.clone();
                let got = opt
                    .as_ref()
                    .map(|e| self.check_expr_expected(e, expected.as_ref()))
                    .unwrap_or(Ty::Unit);
                if let Some(expected) = expected {
                    self.expect_compatible(&expected, &got, stmt.span);
                }
            }
            StmtKind::Break => {
                if self.loop_depth == 0 {
                    self.diags.push(
                        Diagnostic::error("`break` can only be used inside a loop")
                            .with_code("E0210")
                            .with_label(stmt.span, "outside of any `for` or `while` loop"),
                    );
                }
            }
            StmtKind::Continue => {
                if self.loop_depth == 0 {
                    self.diags.push(
                        Diagnostic::error("`continue` can only be used inside a loop")
                            .with_code("E0210")
                            .with_label(stmt.span, "outside of any `for` or `while` loop"),
                    );
                }
            }
            StmtKind::Assert { cond, message } => {
                let ct = self.check_expr(cond);
                if ct != Ty::Bool && ct != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "`assert` condition must be `bool`, found `{ct}`"
                        ))
                        .with_code("E0205")
                        .with_label(cond.span, "expected `bool`"),
                    );
                }
                if let Some(m) = message {
                    let mt = self.check_expr(m);
                    if mt != Ty::Str && mt != Ty::Error {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`assert` message must be `str`, found `{mt}`"
                            ))
                            .with_code("E0204")
                            .with_label(m.span, "expected `str`"),
                        );
                    }
                }
            }
            StmtKind::For { pat, iter, body } => {
                let iter_ty = self.check_expr(iter);
                let elem_ty = match iter_ty {
                    Ty::Vec(inner, _) => *inner,
                    Ty::Error => Ty::Error,
                    other => {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot iterate over `{other}` in `for` loop"
                            ))
                            .with_code("E0204")
                            .with_label(iter.span, "expected a range (`0..n`) or `Vec`"),
                        );
                        Ty::Error
                    }
                };
                self.push_scope();
                self.bind_pattern(pat, elem_ty, false, stmt.span, false);
                self.loop_depth += 1;
                self.check_block(body);
                self.loop_depth -= 1;
                self.pop_scope();
            }
            StmtKind::While { cond, body } => {
                let ct = self.check_expr(cond);
                if ct != Ty::Bool && ct != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "`while` condition must be `bool`, found `{ct}`"
                        ))
                        .with_code("E0205")
                        .with_label(cond.span, "expected `bool`"),
                    );
                }
                self.loop_depth += 1;
                self.check_block(body);
                self.loop_depth -= 1;
            }
            StmtKind::Expr(e) => {
                self.check_expr(e);
            }
        }
    }

    fn bind_pattern(
        &mut self,
        pat: &Pattern,
        ty: Ty,
        mutable: bool,
        full_span: Span,
        emit_hint: bool,
    ) {
        match pat {
            Pattern::Wildcard(_) => {}
            Pattern::IntLit(_, span) => {
                if ty != Ty::Int
                    && ty != Ty::Error
                    && !matches!(ty, Ty::Float(d) if d.is_dimensionless())
                {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "integer literal pattern cannot match type `{ty}`"
                        ))
                        .with_code("E0204")
                        .with_label(*span, "expected `int` or dimensionless `float`"),
                    );
                }
            }
            Pattern::FloatLit(_, span) => {
                if ty != Ty::Error && !matches!(ty, Ty::Float(d) if d.is_dimensionless()) {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "float literal pattern cannot match type `{ty}`"
                        ))
                        .with_code("E0204")
                        .with_label(*span, "expected dimensionless `float`"),
                    );
                }
            }
            Pattern::BoolLit(_, span) => {
                if ty != Ty::Bool && ty != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "boolean literal pattern cannot match type `{ty}`"
                        ))
                        .with_code("E0204")
                        .with_label(*span, "expected `bool`"),
                    );
                }
            }
            Pattern::StrLit(_, span) => {
                if ty != Ty::Str && ty != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "string literal pattern cannot match type `{ty}`"
                        ))
                        .with_code("E0204")
                        .with_label(*span, "expected `str`"),
                    );
                }
            }
            Pattern::Range {
                start,
                end,
                inclusive,
                span,
            } => {
                let is_int = ty == Ty::Int;
                let is_float = matches!(ty, Ty::Float(d) if d.is_dimensionless());
                if !is_int && !is_float && ty != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "range pattern cannot match type `{ty}`"
                        ))
                        .with_code("E0204")
                        .with_label(*span, "expected `int` or dimensionless `float`"),
                    );
                    return;
                }
                if is_int {
                    if let Some(PatternBound::Float(_, sp)) = start {
                        self.diags.push(
                            Diagnostic::error("float range bound cannot match `int`")
                                .with_code("E0204")
                                .with_label(*sp, "expected integer bound"),
                        );
                    }
                    if let Some(PatternBound::Float(_, sp)) = end {
                        self.diags.push(
                            Diagnostic::error("float range bound cannot match `int`")
                                .with_code("E0204")
                                .with_label(*sp, "expected integer bound"),
                        );
                    }
                }
                if let (Some(s), Some(e)) = (start, end) {
                    let sv = match s {
                        PatternBound::Int(n, _) => *n as f64,
                        PatternBound::Float(f, _) => *f,
                    };
                    let ev = match e {
                        PatternBound::Int(n, _) => *n as f64,
                        PatternBound::Float(f, _) => *f,
                    };
                    if (*inclusive && sv > ev) || (!*inclusive && sv >= ev) {
                        self.diags.push(
                            Diagnostic::error("empty or inverted range pattern (lower bound exceeds upper bound)")
                                .with_code("E0204")
                                .with_label(*span, "invalid range pattern"),
                        );
                    }
                }
            }
            Pattern::Ident(name, span) => {
                if matches!(ty, Ty::Option(_)) {
                    if name == "None" || name == "Option.None" {
                        self.record_ty(*span, &ty);
                        return;
                    }
                    if name == "Some" || name == "Option.Some" {
                        self.diags.push(
                            Diagnostic::error("`Option.Some` expects 1 payload pattern")
                                .with_code("E0204")
                                .with_label(*span, "missing payload pattern `Some(...)`"),
                        );
                        return;
                    }
                    if name.contains('.') {
                        self.diags.push(
                            Diagnostic::error(format!("unknown variant `{name}` on `Option`"))
                                .with_code("E0207")
                                .with_label(*span, "expected `Option.Some(...)` or `Option.None`"),
                        );
                        return;
                    }
                }
                if matches!(ty, Ty::Result(_, _)) {
                    if matches!(name.as_str(), "Ok" | "Err" | "Result.Ok" | "Result.Err") {
                        self.diags.push(
                            Diagnostic::error(format!("`{name}` expects 1 payload pattern"))
                                .with_code("E0204")
                                .with_label(*span, "missing payload pattern"),
                        );
                        return;
                    }
                    if name.contains('.') {
                        self.diags.push(
                            Diagnostic::error(format!("unknown variant `{name}` on `Result`"))
                                .with_code("E0207")
                                .with_label(*span, "expected `Ok(...)` or `Err(...)`"),
                        );
                        return;
                    }
                }
                if let Ty::Enum(ref ename) = ty {
                    if let Some(einfo) = self.enums.get(ename).cloned() {
                        let vname = name.rsplit('.').next().unwrap_or(name.as_str());
                        if let Some(vinfo) = einfo.variants.get(vname) {
                            if let Some((prefix, _)) = name.rsplit_once('.') {
                                let plen = prefix.len() as u32;
                                let vlen = vname.len() as u32;
                                if span.len() >= plen + 1 + vlen {
                                    self.record_ref(
                                        einfo.symbol_id,
                                        Span::new(span.file, span.start, span.start + plen),
                                    );
                                    self.record_ref(
                                        vinfo.symbol_id,
                                        Span::new(span.file, span.end - vlen, span.end),
                                    );
                                } else {
                                    self.record_ref(vinfo.symbol_id, *span);
                                }
                            } else {
                                self.record_ref(vinfo.symbol_id, *span);
                            }
                            if !vinfo.fields.is_empty() {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "enum variant `{ename}.{vname}` expects {} field(s)",
                                        vinfo.fields.len()
                                    ))
                                    .with_code("E0204")
                                    .with_label(*span, "missing variant payload pattern"),
                                );
                            }
                            self.record_ty(*span, &ty);
                            return;
                        } else if name.contains('.') {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "unknown variant `{name}` on enum `{ename}`"
                                ))
                                .with_code("E0207")
                                .with_label(*span, "unknown enum variant"),
                            );
                            return;
                        }
                    }
                }
                let sym = self.alloc_symbol(
                    name.clone(),
                    SymbolKind::Variable,
                    *span,
                    full_span,
                    ty.clone(),
                    mutable,
                    self.current_fn_name.clone(),
                );
                self.record_ty(*span, &ty);
                if emit_hint
                    && ty != Ty::Error
                    && !matches!(&ty, Ty::Handle(h) if h.starts_with("mod:"))
                {
                    self.inlay_hints.push(InlayHintInfo {
                        offset: span.end,
                        label: format!(": {ty}"),
                    });
                }
                self.define_var(name.clone(), ty, mutable, Some(sym));
            }
            Pattern::Binding {
                name,
                name_span,
                subpat,
                ..
            } => {
                self.bind_pattern(subpat, ty.clone(), mutable, full_span, emit_hint);
                let sym = self.alloc_symbol(
                    name.clone(),
                    SymbolKind::Variable,
                    *name_span,
                    full_span,
                    ty.clone(),
                    mutable,
                    self.current_fn_name.clone(),
                );
                self.record_ty(*name_span, &ty);
                self.define_var(name.clone(), ty, mutable, Some(sym));
            }
            Pattern::Or(alts, span) => {
                let mut alt_bindings: Vec<IndexMap<String, VarBinding>> = Vec::with_capacity(alts.len());
                for alt in alts {
                    self.push_scope();
                    self.bind_pattern(alt, ty.clone(), mutable, full_span, false);
                    let scope = self.scopes.pop().unwrap_or_default();
                    alt_bindings.push(scope);
                }
                if let Some(first) = alt_bindings.first() {
                    let mut merged: IndexMap<String, VarBinding> = first.clone();
                    for other in &alt_bindings[1..] {
                        for k in first.keys() {
                            if !other.contains_key(k) {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "variable `{k}` is not bound in all `|` pattern alternatives"
                                    ))
                                    .with_code("E0204")
                                    .with_label(*span, format!("`{k}` missing in an alternative")),
                                );
                            }
                        }
                        for (k, vb) in other {
                            if let Some(existing) = merged.get_mut(k) {
                                let joined = self.join_types(&existing.ty, &vb.ty, *span);
                                existing.ty = joined;
                            } else {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "variable `{k}` is not bound in all `|` pattern alternatives"
                                    ))
                                    .with_code("E0204")
                                    .with_label(*span, format!("`{k}` not bound in first alternative")),
                                );
                            }
                        }
                    }
                    for (k, vb) in merged {
                        self.define_var(k, vb.ty, mutable, vb.sym);
                    }
                }
            }
            Pattern::Variant {
                name,
                name_span,
                args,
                named_args,
                has_rest,
                span,
            } => {
                if let Ty::Option(ref inner) = ty {
                    let vname = name.rsplit('.').next().unwrap_or(name.as_str());
                    if vname == "Some" && (name == "Some" || name == "Option.Some") {
                        if !named_args.is_empty() {
                            self.diags.push(
                                Diagnostic::error("`Some` does not have named fields")
                                    .with_code("E0204")
                                    .with_label(*span, "use positional `Some(x)`"),
                            );
                        }
                        let valid_arity = if *has_rest { args.len() <= 1 } else { args.len() == 1 };
                        if !valid_arity {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`Option.Some` expects 1 payload field, found {}",
                                    args.len()
                                ))
                                .with_code("E0204")
                                .with_label(*span, "mismatched `Some` arity"),
                            );
                        }
                        if let Some(p0) = args.first() {
                            self.bind_pattern(p0, (**inner).clone(), mutable, full_span, emit_hint);
                        }
                        for extra in args.iter().skip(1) {
                            self.bind_pattern(extra, Ty::Error, mutable, full_span, false);
                        }
                        return;
                    }
                    self.diags.push(
                        Diagnostic::error(format!("unknown variant `{name}` on `Option`"))
                            .with_code("E0207")
                            .with_label(*span, "expected `Some(...)` or `None`"),
                    );
                    for a in args {
                        self.bind_pattern(a, Ty::Error, mutable, full_span, false);
                    }
                    return;
                }
                if let Ty::Result(ref ok, ref err) = ty {
                    let vname = name.rsplit('.').next().unwrap_or(name.as_str());
                    let payload_ty = if vname == "Ok" && (name == "Ok" || name == "Result.Ok") {
                        Some((**ok).clone())
                    } else if vname == "Err" && (name == "Err" || name == "Result.Err") {
                        Some((**err).clone())
                    } else {
                        None
                    };
                    if let Some(pty) = payload_ty {
                        if !named_args.is_empty() {
                            self.diags.push(
                                Diagnostic::error(format!("`{vname}` does not have named fields"))
                                    .with_code("E0204")
                                    .with_label(*span, "use positional pattern"),
                            );
                        }
                        let valid_arity = if *has_rest { args.len() <= 1 } else { args.len() == 1 };
                        if !valid_arity {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`Result.{vname}` expects 1 payload field, found {}",
                                    args.len()
                                ))
                                .with_code("E0204")
                                .with_label(*span, "mismatched variant arity"),
                            );
                        }
                        if let Some(p0) = args.first() {
                            self.bind_pattern(p0, pty, mutable, full_span, emit_hint);
                        }
                        for extra in args.iter().skip(1) {
                            self.bind_pattern(extra, Ty::Error, mutable, full_span, false);
                        }
                        return;
                    }
                    self.diags.push(
                        Diagnostic::error(format!("unknown variant `{name}` on `Result`"))
                            .with_code("E0207")
                            .with_label(*span, "expected `Ok(...)` or `Err(...)`"),
                    );
                    for a in args {
                        self.bind_pattern(a, Ty::Error, mutable, full_span, false);
                    }
                    return;
                }
                if let Ty::Enum(ref ename) = ty {
                    if let Some(einfo) = self.enums.get(ename).cloned() {
                        let vname = name.rsplit('.').next().unwrap_or(name.as_str());
                        if let Some(vinfo) = einfo.variants.get(vname) {
                            if let Some((prefix, _)) = name.rsplit_once('.') {
                                let plen = prefix.len() as u32;
                                let vlen = vname.len() as u32;
                                if name_span.len() >= plen + 1 + vlen {
                                    self.record_ref(
                                        einfo.symbol_id,
                                        Span::new(
                                            name_span.file,
                                            name_span.start,
                                            name_span.start + plen,
                                        ),
                                    );
                                    self.record_ref(
                                        vinfo.symbol_id,
                                        Span::new(
                                            name_span.file,
                                            name_span.end - vlen,
                                            name_span.end,
                                        ),
                                    );
                                } else {
                                    self.record_ref(vinfo.symbol_id, *name_span);
                                }
                            } else {
                                self.record_ref(vinfo.symbol_id, *name_span);
                            }
                            if !args.is_empty() && !named_args.is_empty() {
                                self.diags.push(
                                    Diagnostic::error(
                                        "cannot mix positional and named fields in a variant pattern",
                                    )
                                    .with_code("E0204")
                                    .with_label(*span, "mixed positional and named fields"),
                                );
                            }
                            if !named_args.is_empty() {
                                let mut seen = std::collections::BTreeSet::new();
                                for nf in named_args {
                                    if !seen.insert(nf.name.as_str()) {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "duplicate field `{}` in variant pattern `{ename}.{vname}`",
                                                nf.name
                                            ))
                                            .with_code("E0207")
                                            .with_label(nf.name_span, "duplicate field"),
                                        );
                                    }
                                    if let Some((_, fty)) = vinfo
                                        .fields
                                        .iter()
                                        .find(|(fnm, _)| fnm.as_deref() == Some(nf.name.as_str()))
                                    {
                                        self.bind_pattern(
                                            &nf.pat,
                                            fty.clone(),
                                            mutable,
                                            full_span,
                                            emit_hint,
                                        );
                                    } else {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "variant `{ename}.{vname}` has no field named `{}`",
                                                nf.name
                                            ))
                                            .with_code("E0207")
                                            .with_label(nf.name_span, "unknown variant field"),
                                        );
                                        self.bind_pattern(&nf.pat, Ty::Error, mutable, full_span, false);
                                    }
                                }
                                if !*has_rest && seen.len() < vinfo.fields.len() {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "variant pattern `{ename}.{vname}` does not cover all fields; add missing fields or `..`"
                                        ))
                                        .with_code("E0204")
                                        .with_label(*span, "missing fields (use `..` to ignore remaining)"),
                                    );
                                }
                            } else {
                                let valid_arity = if *has_rest {
                                    args.len() <= vinfo.fields.len()
                                } else {
                                    args.len() == vinfo.fields.len()
                                };
                                if !valid_arity {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "enum variant `{ename}.{vname}` expects {} field(s), found {}",
                                            vinfo.fields.len(),
                                            args.len()
                                        ))
                                        .with_code("E0204")
                                        .with_label(*span, "mismatched variant arity"),
                                    );
                                }
                                for (i, subpat) in args.iter().enumerate() {
                                    let fty = vinfo
                                        .fields
                                        .get(i)
                                        .map(|(_, t)| t.clone())
                                        .unwrap_or(Ty::Error);
                                    self.bind_pattern(subpat, fty, mutable, full_span, emit_hint);
                                }
                            }
                        } else {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "unknown variant `{name}` on enum `{ename}`"
                                ))
                                .with_code("E0207")
                                .with_label(*span, "unknown enum variant"),
                            );
                            for subpat in args {
                                self.bind_pattern(subpat, Ty::Error, mutable, full_span, false);
                            }
                            for nf in named_args {
                                self.bind_pattern(&nf.pat, Ty::Error, mutable, full_span, false);
                            }
                        }
                    }
                } else {
                    if ty != Ty::Error {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot match variant pattern `{name}` against non-enum type `{ty}`"
                            ))
                            .with_code("E0204")
                            .with_label(*span, "expected enum, `Option`, or `Result`"),
                        );
                    }
                    for subpat in args {
                        self.bind_pattern(subpat, Ty::Error, mutable, full_span, false);
                    }
                    for nf in named_args {
                        self.bind_pattern(&nf.pat, Ty::Error, mutable, full_span, false);
                    }
                }
            }
            Pattern::Struct {
                path,
                path_spans,
                fields,
                has_rest,
                span,
            } => {
                let display_name = path.join(".");
                let target_name = path.last().cloned().unwrap_or_default();
                let canonical = if path.len() == 1 {
                    self.visible_structs.get(&path[0]).cloned()
                } else if path.len() == 2 {
                    self.visible_modules.get(&path[0]).and_then(|mc| {
                        self.modules
                            .get(mc)
                            .filter(|m| m.exported_types.iter().any(|t| t == &path[1]))
                            .map(|_| path[1].clone())
                    })
                } else {
                    None
                };
                if let Ty::Struct(ref sname) = ty {
                    if let Some(canon) = &canonical {
                        if canon != sname {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "mismatched struct pattern `{display_name}` for type `{sname}`"
                                ))
                                .with_code("E0204")
                                .with_label(*span, format!("expected struct `{sname}`")),
                            );
                        }
                    } else if target_name != *sname {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "unknown or mismatched struct `{display_name}` for type `{sname}`"
                            ))
                            .with_code("E0208")
                            .with_label(*span, format!("expected struct `{sname}`")),
                        );
                    }
                    if let Some(info) = self.structs.get(sname).cloned() {
                        if let Some(&sp) = path_spans.last() {
                            self.record_ref(info.symbol_id, sp);
                        }
                        let mut seen = std::collections::BTreeSet::new();
                        for f in fields {
                            if !seen.insert(f.name.as_str()) {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "duplicate field `{}` in struct pattern `{sname}`",
                                        f.name
                                    ))
                                    .with_code("E0207")
                                    .with_label(f.name_span, "duplicate field"),
                                );
                            }
                            if let Some(fty) = info.fields.get(&f.name) {
                                if let Some(&fsym) = info.field_symbols.get(&f.name) {
                                    self.record_ref(fsym, f.name_span);
                                }
                                self.bind_pattern(&f.pat, fty.clone(), mutable, full_span, emit_hint);
                            } else {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "struct `{sname}` has no field `{}`",
                                        f.name
                                    ))
                                    .with_code("E0207")
                                    .with_label(f.name_span, "unknown field"),
                                );
                                self.bind_pattern(&f.pat, Ty::Error, mutable, full_span, false);
                            }
                        }
                        if !*has_rest {
                            let missing: Vec<&str> = info
                                .fields
                                .keys()
                                .filter(|k| !seen.contains(k.as_str()))
                                .map(String::as_str)
                                .collect();
                            if !missing.is_empty() {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "struct pattern `{sname}` does not mention field(s) {}; add them or `..`",
                                        missing.join(", ")
                                    ))
                                    .with_code("E0207")
                                    .with_label(*span, "missing fields (use `..` to ignore remaining)"),
                                );
                            }
                        }
                    }
                } else {
                    if ty != Ty::Error {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot match struct pattern `{display_name}` against non-struct type `{ty}`"
                            ))
                            .with_code("E0204")
                            .with_label(*span, "expected struct"),
                        );
                    }
                    for f in fields {
                        self.bind_pattern(&f.pat, Ty::Error, mutable, full_span, false);
                    }
                }
            }
            Pattern::Tuple {
                elems,
                rest_pos,
                span,
            } => {
                if let Ty::Tuple(elem_tys) = ty {
                    let valid = match rest_pos {
                        None => elem_tys.len() == elems.len(),
                        Some(_) => elem_tys.len() >= elems.len(),
                    };
                    if !valid {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "tuple pattern expects {}{} element(s), found tuple of length {}",
                                if rest_pos.is_some() { "at least " } else { "" },
                                elems.len(),
                                elem_tys.len()
                            ))
                            .with_code("E0204")
                            .with_label(*span, "mismatched tuple arity"),
                        );
                    }
                    let split = rest_pos.unwrap_or(elems.len());
                    let suffix_len = elems.len().saturating_sub(split);
                    for (i, p) in elems.iter().enumerate() {
                        let slot_idx = if i < split {
                            i
                        } else {
                            elem_tys.len().saturating_sub(suffix_len) + (i - split)
                        };
                        let et = elem_tys.get(slot_idx).cloned().unwrap_or(Ty::Error);
                        self.bind_pattern(p, et, mutable, full_span, emit_hint);
                    }
                } else if elems.is_empty() && ty == Ty::Unit {
                    // `()` matches unit
                } else {
                    if ty != Ty::Error {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot destructure non-tuple type `{ty}` into a tuple pattern"
                            ))
                            .with_code("E0204")
                            .with_label(*span, "expected tuple"),
                        );
                    }
                    for p in elems {
                        self.bind_pattern(p, Ty::Error, mutable, full_span, false);
                    }
                }
            }
            Pattern::Slice {
                elems,
                rest_binding,
                span,
                ..
            } => {
                if let Ty::Vec(elem_ty, _) = ty {
                    for p in elems {
                        self.bind_pattern(p, (*elem_ty).clone(), mutable, full_span, emit_hint);
                    }
                    if let Some((rname, rspan)) = rest_binding {
                        let rty = Ty::Vec(elem_ty, ShapeDim::Dynamic);
                        let sym = self.alloc_symbol(
                            rname.clone(),
                            SymbolKind::Variable,
                            *rspan,
                            full_span,
                            rty.clone(),
                            mutable,
                            self.current_fn_name.clone(),
                        );
                        self.record_ty(*rspan, &rty);
                        self.define_var(rname.clone(), rty, mutable, Some(sym));
                    }
                } else {
                    if ty != Ty::Error {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot match slice pattern `[...]` against non-vector type `{ty}`"
                            ))
                            .with_code("E0204")
                            .with_label(*span, "expected `Vec`"),
                        );
                    }
                    for p in elems {
                        self.bind_pattern(p, Ty::Error, mutable, full_span, false);
                    }
                }
            }
        }
    }

    fn check_expr(&mut self, expr: &Expr) -> Ty {
        self.check_expr_expected(expr, None)
    }

    fn check_expr_expected(&mut self, expr: &Expr, expected: Option<&Ty>) -> Ty {
        let ty = self.check_expr_inner(expr, expected);
        self.record_ty(expr.span, &ty);
        ty
    }

    fn check_expr_inner(&mut self, expr: &Expr, expected: Option<&Ty>) -> Ty {
        match &expr.kind {
            ExprKind::Int(_) => Ty::Int,
            ExprKind::Float(_) => Ty::float_dimless(),
            ExprKind::Imag(_) => Ty::complex_dimless(),
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::Str(_) => {
                self.string_spans.push(expr.span);
                Ty::Str
            }
            ExprKind::Bytes(_) => Ty::Bytes,
            ExprKind::InterpStr(parts) => {
                self.string_spans.push(expr.span);
                for p in parts {
                    if let InterpPart::Expr { expr, .. } = p {
                        self.check_expr(expr);
                    }
                }
                Ty::Str
            }
            ExprKind::Ident(name) => {
                if let Some(binding) = self.lookup_var(name) {
                    if let Some(sym) = binding.sym {
                        self.record_ref(sym, expr.span);
                    }
                    return binding.ty;
                }
                if let Some((ty, sym)) = self.consts.get(name).cloned() {
                    if let Some(s) = sym {
                        self.record_ref(s, expr.span);
                    } else {
                        self.builtin_refs.push((expr.span, name.clone()));
                    }
                    return ty;
                }
                if let Some(f) = self.functions.get(name).cloned() {
                    if let Some(s) = f.symbol_id {
                        self.record_ref(s, expr.span);
                    }
                    return Ty::Fn {
                        params: f.params.iter().map(|(_, t)| t.clone()).collect(),
                        param_muts: f.param_muts,
                        ret: Box::new(f.ret),
                    };
                }
                if let Some(ef) = self.extern_fns.get(name).cloned() {
                    if let Some(s) = ef.symbol_id {
                        self.record_ref(s, expr.span);
                    }
                    return Ty::Fn {
                        params: ef.params.iter().map(|p| p.ty.clone()).collect(),
                        param_muts: ef.params.iter().map(|p| p.is_mut).collect(),
                        ret: Box::new(ef.ret),
                    };
                }
                if let Some(canonical) = self.visible_modules.get(name).cloned() {
                    if let Some(minfo) = self.modules.get(&canonical) {
                        self.record_ref(minfo.symbol_id, expr.span);
                    } else {
                        self.builtin_refs
                            .push((expr.span, format!("mod:{canonical}")));
                    }
                    return Ty::Handle(format!("mod:{canonical}"));
                }
                if let Some(canonical) = self.visible_extern_types.get(name).cloned() {
                    if let Some(sym) = self.extern_types.get(&canonical).and_then(|e| e.symbol_id) {
                        self.record_ref(sym, expr.span);
                    }
                    return Ty::Handle(format!("type:{canonical}"));
                }
                if let Some(canonical) = self.visible_structs.get(name).cloned() {
                    if let Some(info) = self.structs.get(&canonical) {
                        self.record_ref(info.symbol_id, expr.span);
                    }
                    return Ty::Handle(format!("type:{canonical}"));
                }
                if let Some(canonical) = self.visible_enums.get(name).cloned() {
                    if let Some(info) = self.enums.get(&canonical) {
                        self.record_ref(info.symbol_id, expr.span);
                    }
                    return Ty::Handle(format!("type:{canonical}"));
                }
                if name == "None" {
                    let ty = match expected {
                        Some(Ty::Option(inner)) => Ty::Option(inner.clone()),
                        _ => Ty::Option(Box::new(Ty::Never)),
                    };
                    return ty;
                }
                if name == "Option" {
                    return Ty::Handle("type:Option".into());
                }
                if name == "Result" {
                    return Ty::Handle("type:Result".into());
                }
                if self.active_type_params.contains(name) {
                    return Ty::Handle(format!("type:{name}"));
                }
                if matches!(name.as_str(), "std" | "print" | "println") {
                    self.builtin_refs.push((expr.span, format!("mod:{name}")));
                    return Ty::Handle(format!("mod:{name}"));
                }
                self.diags.push(
                    Diagnostic::error(format!("undefined identifier `{name}`"))
                        .with_code("E0202")
                        .with_label(expr.span, "not found in scope"),
                );
                Ty::Error
            }
            ExprKind::UnitAttach { expr: inner, unit } => {
                let inner_ty = self.check_expr(inner);
                if inner_ty == Ty::Error {
                    return Ty::Error;
                }
                if !inner_ty.is_numeric() && !inner_ty.is_numeric_container() {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "cannot attach physical unit to non-numeric type `{inner_ty}`"
                        ))
                        .with_code("E0200")
                        .with_label(expr.span, "units can only be attached to numeric values or tensors"),
                    );
                    return Ty::Error;
                }
                match self.units.resolve(unit) {
                    Ok(u) => {
                        self.record_unit_scale(expr.span, u.scale);
                        inner_ty.with_dim(u.dim)
                    }
                    Err(msg) => {
                        self.diags.push(
                            Diagnostic::error(msg)
                                .with_code("E0200")
                                .with_label(expr.span, "invalid physical unit"),
                        );
                        Ty::Error
                    }
                }
            }
            ExprKind::UnitConvert { expr: inner, unit } => {
                let inner_ty = self.check_expr(inner);
                if inner_ty == Ty::Error {
                    return Ty::Error;
                }
                let Some(src_dim) = inner_ty.elem_dim() else {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "cannot apply unit conversion `in [...]` to `{inner_ty}`"
                        ))
                        .with_code("E0201")
                        .with_label(expr.span, "expected a floating-point quantity or tensor"),
                    );
                    return Ty::Error;
                };
                match self.units.resolve(unit) {
                    Ok(target) => {
                        if src_dim != target.dim {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "incompatible dimensions in unit conversion: cannot convert `[{src_dim}]` to `[{}]`",
                                    target.dim
                                ))
                                .with_code("E0201")
                                .with_label(expr.span, format!("expected dimension `[{src_dim}]`")),
                            );
                            return Ty::Error;
                        }
                        self.record_unit_scale(expr.span, target.scale);
                        inner_ty.with_dim(Dimension::DIMENSIONLESS)
                    }
                    Err(msg) => {
                        self.diags.push(
                            Diagnostic::error(msg)
                                .with_code("E0200")
                                .with_label(expr.span, "unknown conversion target unit"),
                        );
                        Ty::Error
                    }
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                let src_ty = self.check_expr(inner);
                let dst_ty = self.resolve_type(ty);
                if src_ty != Ty::Error && dst_ty != Ty::Error {
                    let valid = matches!(
                        (&src_ty, &dst_ty),
                        (Ty::Int, Ty::Float(_))
                            | (Ty::Float(_), Ty::Int)
                            | (Ty::Int, Ty::Int)
                            | (Ty::Float(_), Ty::Float(_))
                            | (Ty::Bool, Ty::Int)
                            | (Ty::Vec(_, _), Ty::Vec(_, _))
                    );
                    if !valid {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "invalid cast from `{src_ty}` to `{dst_ty}`"
                            ))
                            .with_code("E0204")
                            .with_label(expr.span, "unsupported `as` conversion"),
                        );
                        return Ty::Error;
                    }
                }
                dst_ty
            }
            ExprKind::Unary { op, expr: inner } => {
                let t = self.check_expr(inner);
                if t == Ty::Error {
                    return Ty::Error;
                }
                match op {
                    UnaryOp::Not => {
                        match &t {
                            Ty::Bool => Ty::Bool,
                            Ty::Vec(inner, n) if **inner == Ty::Bool => {
                                Ty::Vec(Box::new(Ty::Bool), *n)
                            }
                            Ty::Mat(inner, r, c) if **inner == Ty::Bool => {
                                Ty::Mat(Box::new(Ty::Bool), *r, *c)
                            }
                            _ => {
                                self.diags.push(
                                    Diagnostic::error(format!("cannot apply `!` to `{t}`"))
                                        .with_code("E0203")
                                        .with_label(expr.span, "expected `bool` or boolean tensor"),
                                );
                                Ty::Error
                            }
                        }
                    }
                    UnaryOp::BitNot => {
                        if t != Ty::Int {
                            self.diags.push(
                                Diagnostic::error(format!("cannot apply `~` to `{t}`"))
                                    .with_code("E0203")
                                    .with_label(expr.span, "expected `int`"),
                            );
                            return Ty::Error;
                        }
                        Ty::Int
                    }
                    UnaryOp::Neg | UnaryOp::Pos => {
                        if !t.is_numeric() && !t.is_numeric_container() {
                            self.diags.push(
                                Diagnostic::error(format!("cannot apply unary sign to `{t}`"))
                                    .with_code("E0203")
                                    .with_label(expr.span, "expected numeric type or tensor"),
                            );
                            return Ty::Error;
                        }
                        t
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => self.check_binary(*op, lhs, rhs, expr.span),
            ExprKind::Assign { op, target, value } => {
                let lt = self.check_expr(target);
                let rt = if *op == AssignOp::Assign && lt != Ty::Error {
                    self.check_expr_expected(value, Some(&lt))
                } else {
                    self.check_expr(value)
                };
                match &target.kind {
                    ExprKind::Ident(name) => {
                        self.mark_ref_write(target.span);
                        if let Some(binding) = self.lookup_var(name) {
                            if !binding.mutable {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "cannot assign to immutable variable `{name}`"
                                    ))
                                    .with_code("E0206")
                                    .with_label(
                                        target.span,
                                        "declared with `let`; use `var` for mutable bindings",
                                    ),
                                );
                            }
                        } else if self.consts.contains_key(name) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "cannot assign to constant `{name}`"
                                ))
                                .with_code("E0206")
                                .with_label(target.span, "declared with `const`"),
                            );
                        } else if self.functions.contains_key(name) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "cannot assign to function `{name}`"
                                ))
                                .with_code("E0206")
                                .with_label(target.span, "not a mutable variable"),
                            );
                        }
                    }
                    ExprKind::Field { .. } | ExprKind::Index { .. } => {
                        if let ExprKind::Field { name_span, .. } = &target.kind {
                            self.mark_ref_write(*name_span);
                        }
                        if let Some((root_name, root_span)) = root_lvalue_ident(target) {
                            self.mark_ref_write(root_span);
                            if let Some(binding) = self.lookup_var(&root_name) {
                                if !binding.mutable {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "cannot assign to member of immutable variable `{root_name}`"
                                        ))
                                        .with_code("E0206")
                                        .with_label(
                                            target.span,
                                            format!("`{root_name}` was declared with `let`; use `var`"),
                                        ),
                                    );
                                }
                            } else if self.consts.contains_key(&root_name) {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "cannot assign to member of constant `{root_name}`"
                                    ))
                                    .with_code("E0206")
                                    .with_label(target.span, "declared with `const`"),
                                );
                            }
                        } else {
                            self.diags.push(
                                Diagnostic::error("invalid assignment target (not a mutable place)")
                                    .with_code("E0206")
                                    .with_label(target.span, "cannot assign to temporary value"),
                            );
                        }
                    }
                    _ => {
                        self.diags.push(
                            Diagnostic::error("invalid assignment target (expected variable, field, or index)")
                                .with_code("E0206")
                                .with_label(target.span, "cannot assign to this expression"),
                        );
                    }
                }
                let is_indexed_slice_target = matches!(&target.kind, ExprKind::Index { .. })
                    && matches!(&lt, Ty::Vec(_, _) | Ty::Mat(_, _, _));
                if *op == AssignOp::Assign {
                    if is_indexed_slice_target && rt.is_numeric() && lt.is_numeric_container() {
                        let elem_ty = match &lt {
                            Ty::Vec(e, _) | Ty::Mat(e, _, _) => e.as_ref(),
                            _ => unreachable!(),
                        };
                        self.expect_compatible(elem_ty, &rt, value.span);
                    } else {
                        self.expect_compatible(&lt, &rt, value.span);
                        if !is_indexed_slice_target && lt.is_mutable_ref() {
                            self.check_not_immutable_ref_alias(value, "mutable target");
                        }
                    }
                } else if is_indexed_slice_target && rt.is_numeric() && lt.is_numeric_container() {
                    let elem_ty = match &lt {
                        Ty::Vec(e, _) | Ty::Mat(e, _, _) => e.as_ref(),
                        _ => unreachable!(),
                    };
                    let bin = match op {
                        AssignOp::AddAssign | AssignOp::DotAddAssign => BinaryOp::Add,
                        AssignOp::SubAssign | AssignOp::DotSubAssign => BinaryOp::Sub,
                        AssignOp::MulAssign | AssignOp::DotMulAssign => BinaryOp::Mul,
                        AssignOp::DivAssign | AssignOp::DotDivAssign => BinaryOp::Div,
                        AssignOp::Assign => unreachable!(),
                    };
                    let res = self.check_binary_types(bin, elem_ty, &rt, rhs_is_const_int(value), expr.span);
                    if res != Ty::Error {
                        self.expect_compatible(elem_ty, &res, value.span);
                    }
                } else {
                    // Compound assignment checks binary operation legality
                    let bin = match op {
                        AssignOp::AddAssign => BinaryOp::Add,
                        AssignOp::SubAssign => BinaryOp::Sub,
                        AssignOp::MulAssign => BinaryOp::Mul,
                        AssignOp::DivAssign => BinaryOp::Div,
                        AssignOp::DotAddAssign => BinaryOp::DotAdd,
                        AssignOp::DotSubAssign => BinaryOp::DotSub,
                        AssignOp::DotMulAssign => BinaryOp::DotMul,
                        AssignOp::DotDivAssign => BinaryOp::DotDiv,
                        AssignOp::Assign => unreachable!(),
                    };
                    let res = self.check_binary_types(bin, &lt, &rt, rhs_is_const_int(value), expr.span);
                    if res != Ty::Error {
                        self.expect_compatible(&lt, &res, value.span);
                    }
                }
                Ty::Unit
            }
            ExprKind::Tuple(elems) => {
                if elems.is_empty() {
                    Ty::Unit
                } else {
                    let exp_elems = match expected {
                        Some(Ty::Tuple(ts)) if ts.len() == elems.len() => Some(ts.as_slice()),
                        _ => None,
                    };
                    Ty::Tuple(
                        elems
                            .iter()
                            .enumerate()
                            .map(|(i, e)| {
                                let exp_i = exp_elems.and_then(|ts| ts.get(i));
                                let t = self.check_expr_expected(e, exp_i);
                                promote_int_elem(t, exp_i)
                            })
                            .collect(),
                    )
                }
            }
            ExprKind::Array { rows } => self.check_array(rows, expected, expr.span),
            ExprKind::SetBuilder {
                body,
                generators,
                filter,
            } => {
                self.push_scope();
                for (pat, iter) in generators {
                    let it = self.check_expr(iter);
                    let et = match it {
                        Ty::Vec(inner, _) => *inner,
                        Ty::Error => Ty::Error,
                        other => {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "cannot iterate over `{other}` in comprehension"
                                ))
                                .with_code("E0204")
                                .with_label(iter.span, "expected range or `Vec`"),
                            );
                            Ty::Error
                        }
                    };
                    self.bind_pattern(pat, et, false, expr.span, false);
                }
                if let Some(f) = filter {
                    let ft = self.check_expr(f);
                    if ft != Ty::Bool && ft != Ty::Error {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "comprehension `if` filter must be `bool`, found `{ft}`"
                            ))
                            .with_code("E0205")
                            .with_label(f.span, "expected `bool`"),
                        );
                    }
                }
                let exp_elem = match (generators.len(), expected) {
                    (2, Some(Ty::Mat(e, _, _))) => Some(e.as_ref()),
                    (n, Some(Ty::Vec(e, _))) if n != 2 => Some(e.as_ref()),
                    _ => None,
                };
                let saved_loop_depth = self.loop_depth;
                self.loop_depth = 0;
                let raw_elem_ty = self.check_expr_expected(body, exp_elem);
                self.loop_depth = saved_loop_depth;
                let elem_ty = if raw_elem_ty == Ty::Unit {
                    self.diags.push(
                        Diagnostic::error(
                            "comprehension body must produce a value, found `()`",
                        )
                        .with_code("E0204")
                        .with_label(body.span, "expected a value expression at end of block"),
                    );
                    Ty::Error
                } else {
                    promote_int_elem(raw_elem_ty, exp_elem)
                };
                self.pop_scope();
                if generators.len() == 2 {
                    Ty::Mat(Box::new(elem_ty), ShapeDim::Dynamic, ShapeDim::Dynamic)
                } else {
                    Ty::Vec(Box::new(elem_ty), ShapeDim::Dynamic)
                }
            }
            ExprKind::Range { start, end, .. } => {
                let st = self.check_expr(start);
                let et = self.check_expr(end);
                if st != Ty::Int && st != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!("range start must be `int`, found `{st}`"))
                            .with_code("E0204")
                            .with_label(start.span, "expected `int`"),
                    );
                }
                if et != Ty::Int && et != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!("range end must be `int`, found `{et}`"))
                            .with_code("E0204")
                            .with_label(end.span, "expected `int`"),
                    );
                }
                Ty::Vec(Box::new(Ty::Int), ShapeDim::Dynamic)
            }
            ExprKind::Field {
                target,
                name,
                name_span,
            } => {
                let t = self.check_expr(target);
                if t == Ty::Error {
                    return Ty::Error;
                }
                match &t {
                    Ty::Struct(sname) => {
                        if let Some(info) = self.structs.get(sname).cloned() {
                            if let Some(fty) = info.fields.get(name) {
                                if let Some(&fsym) = info.field_symbols.get(name) {
                                    self.record_ref(fsym, *name_span);
                                }
                                return fty.clone();
                            }
                        }
                        self.diags.push(
                            Diagnostic::error(format!("no field `{name}` on struct `{sname}`"))
                                .with_code("E0207")
                                .with_label(*name_span, "unknown field"),
                        );
                        Ty::Error
                    }
                    Ty::Mat(e, r, c) if name == "T" || name == "H" => {
                        self.builtin_refs.push((*name_span, format!("Mat.{name}")));
                        Ty::Mat(e.clone(), *c, *r)
                    }
                    Ty::Complex(d) if name == "re" || name == "im" => {
                        self.builtin_refs
                            .push((*name_span, format!("Complex.{name}")));
                        Ty::Float(*d)
                    }
                    Ty::Handle(h) if h.starts_with("mod:") => {
                        let mod_name = h.strip_prefix("mod:").unwrap_or("");
                        if let Some(minfo) = self.modules.get(mod_name).cloned() {
                            if let Some(cinfo) = minfo.consts.get(name) {
                                if let Some(&csym) = minfo.const_symbols.get(name) {
                                    self.record_ref(csym, *name_span);
                                } else {
                                    self.builtin_refs
                                        .push((*name_span, format!("{mod_name}.{name}")));
                                }
                                return cinfo.ty.clone();
                            }
                            if minfo.functions.contains_key(name) {
                                if let Some(&fsym) = minfo.fn_symbols.get(name) {
                                    self.record_ref(fsym, *name_span);
                                } else {
                                    self.builtin_refs
                                        .push((*name_span, format!("{mod_name}.{name}")));
                                }
                                let finfo = &minfo.functions[name];
                                return Ty::Fn {
                                    params: finfo.params.iter().map(|p| p.ty.clone()).collect(),
                                    param_muts: finfo.params.iter().map(|p| p.is_mut).collect(),
                                    ret: Box::new(finfo.ret.clone()),
                                };
                            }
                            if minfo.exported_types.iter().any(|t| t == name) {
                                if let Some(&tsym) = minfo.type_symbols.get(name) {
                                    self.record_ref(tsym, *name_span);
                                } else {
                                    self.builtin_refs
                                        .push((*name_span, format!("{mod_name}.{name}")));
                                }
                                return Ty::Handle(format!("type:{name}"));
                            }
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "unknown member `{name}` in module `{}`",
                                    minfo.full_path()
                                ))
                                .with_code("E0207")
                                .with_label(*name_span, "not found in module"),
                            );
                            return Ty::Error;
                        }
                        Ty::Handle(format!("{h}.{name}"))
                    }
                    Ty::Handle(h) if h.starts_with("type:") => {
                        let tname = h.strip_prefix("type:").unwrap_or("");
                        if tname == "Option" && name == "None" {
                            return match expected {
                                Some(Ty::Option(inner)) => Ty::Option(inner.clone()),
                                _ => Ty::Option(Box::new(Ty::Never)),
                            };
                        }
                        if let Some(einfo) = self.enums.get(tname).cloned() {
                            if let Some(vinfo) = einfo.variants.get(name) {
                                self.record_ref(vinfo.symbol_id, *name_span);
                                if vinfo.fields.is_empty() {
                                    if !einfo.generics.is_empty() {
                                        if let Some(Ty::Enum(exp_name)) = expected {
                                            if let Some(exp_info) = self.enums.get(exp_name) {
                                                if exp_info.base_name.as_deref() == Some(tname) {
                                                    return Ty::Enum(exp_name.clone());
                                                }
                                            }
                                        }
                                    }
                                    return Ty::Enum(tname.to_string());
                                }
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "enum variant `{tname}.{name}` expects {} argument(s)",
                                        vinfo.fields.len()
                                    ))
                                    .with_code("E0203")
                                    .with_label(*name_span, "missing variant arguments"),
                                );
                                return Ty::Error;
                            }
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "enum `{tname}` has no variant `{name}`"
                                ))
                                .with_code("E0207")
                                .with_label(*name_span, "unknown enum variant"),
                            );
                            return Ty::Error;
                        }
                        self.diags.push(
                            Diagnostic::error(format!("no field `{name}` on type `{tname}`"))
                                .with_code("E0207")
                                .with_label(*name_span, "unknown field"),
                        );
                        Ty::Error
                    }
                    Ty::Handle(h) => {
                        if let Some(et) = self.extern_types.get(h.as_str()).cloned() {
                            if let Some(finfo) = et.fields.get(name) {
                                if let Some(fsym) = finfo.symbol_id {
                                    self.record_ref(fsym, *name_span);
                                } else {
                                    self.builtin_refs
                                        .push((*name_span, format!("{h}.{name}")));
                                }
                                return finfo.ty.clone();
                            }
                            self.diags.push(
                                Diagnostic::error(format!("unknown field `{name}` on `{h}`"))
                                    .with_code("E0207")
                                    .with_label(*name_span, "unknown field"),
                            );
                            return Ty::Error;
                        }
                        self.diags.push(
                            Diagnostic::error(format!("no field `{name}` on type `{h}`"))
                                .with_code("E0207")
                                .with_label(*name_span, "unknown field"),
                        );
                        Ty::Error
                    }
                    other => {
                        self.diags.push(
                            Diagnostic::error(format!("no field `{name}` on type `{other}`"))
                                .with_code("E0207")
                                .with_label(*name_span, "unknown field"),
                        );
                        Ty::Error
                    }
                }
            }
            ExprKind::Index { target, indices } => {
                let t = self.check_expr(target);
                if t == Ty::Error {
                    return Ty::Error;
                }
                let mut idx_tys: Vec<Option<Ty>> = Vec::with_capacity(indices.len());
                for idx in indices {
                    match idx {
                        IndexArg::Expr(e) => {
                            let it = self.check_expr(e);
                            if it != Ty::Int
                                && !matches!(it, Ty::Vec(ref inner, _) if **inner == Ty::Bool || **inner == Ty::Int)
                                && it != Ty::Error
                            {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "index must be `int`, `Vec<int>`, or boolean mask `Vec<bool>`, found `{it}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(e.span, "expected `int`, `Vec<int>`, or `Vec<bool>`"),
                                );
                            }
                            idx_tys.push(Some(it));
                        }
                        IndexArg::Range { start, end, .. } => {
                            if let Some(s) = start {
                                let st = self.check_expr(s);
                                if st != Ty::Int && st != Ty::Error {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "slice start must be `int`, found `{st}`"
                                        ))
                                        .with_code("E0204")
                                        .with_label(s.span, "expected `int`"),
                                    );
                                }
                            }
                            if let Some(e) = end {
                                let et = self.check_expr(e);
                                if et != Ty::Int && et != Ty::Error {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "slice end must be `int`, found `{et}`"
                                        ))
                                        .with_code("E0204")
                                        .with_label(e.span, "expected `int`"),
                                    );
                                }
                            }
                            idx_tys.push(None);
                        }
                        IndexArg::FullRange => {
                            idx_tys.push(None);
                        }
                    }
                }
                match t {
                    Ty::Vec(e, n) => {
                        if indices.len() != 1 {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "1D vector `Vec<{e}, {n}>` cannot be indexed with {} indices; expected 1",
                                    indices.len()
                                ))
                                .with_code("E0306")
                                .with_label(expr.span, "expected exactly 1 index"),
                            );
                            return Ty::Error;
                        }
                        self.check_index_bounds(n, &indices[0], idx_tys[0].as_ref(), "vector", expr.span);
                        match (&indices[0], idx_tys[0].as_ref()) {
                            (IndexArg::Expr(_), Some(Ty::Vec(inner, _))) if **inner == Ty::Bool => {
                                Ty::Vec(e, ShapeDim::Dynamic)
                            }
                            (IndexArg::Expr(_), Some(Ty::Vec(inner, idx_n))) if **inner == Ty::Int => {
                                Ty::Vec(e, *idx_n)
                            }
                            (IndexArg::Expr(_), _) => *e,
                            (IndexArg::FullRange, _) => Ty::Vec(e, n),
                            (IndexArg::Range { .. }, _) => Ty::Vec(e, ShapeDim::Dynamic),
                        }
                    }
                    Ty::Mat(e, r, c) => {
                        if indices.len() != 2 {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "2D matrix `Mat<{e}, {r}, {c}>` cannot be indexed with {} indices; expected 2",
                                    indices.len()
                                ))
                                .with_code("E0306")
                                .with_label(expr.span, "expected exactly 2 indices `[row, col]`"),
                            );
                            return Ty::Error;
                        }
                        self.check_index_bounds(r, &indices[0], idx_tys[0].as_ref(), "matrix row", expr.span);
                        self.check_index_bounds(c, &indices[1], idx_tys[1].as_ref(), "matrix column", expr.span);
                        let r_scalar = matches!(
                            (&indices[0], idx_tys[0].as_ref()),
                            (IndexArg::Expr(_), Some(Ty::Int) | Some(Ty::Error))
                        );
                        let c_scalar = matches!(
                            (&indices[1], idx_tys[1].as_ref()),
                            (IndexArg::Expr(_), Some(Ty::Int) | Some(Ty::Error))
                        );
                        let r_dim = match (&indices[0], idx_tys[0].as_ref()) {
                            (IndexArg::FullRange, _) => r,
                            (IndexArg::Expr(_), Some(Ty::Vec(inner, idx_n))) if **inner == Ty::Int => {
                                *idx_n
                            }
                            _ => ShapeDim::Dynamic,
                        };
                        let c_dim = match (&indices[1], idx_tys[1].as_ref()) {
                            (IndexArg::FullRange, _) => c,
                            (IndexArg::Expr(_), Some(Ty::Vec(inner, idx_n))) if **inner == Ty::Int => {
                                *idx_n
                            }
                            _ => ShapeDim::Dynamic,
                        };
                        if r_scalar && c_scalar {
                            *e
                        } else if r_scalar {
                            Ty::Vec(e, c_dim)
                        } else if c_scalar {
                            Ty::Vec(e, r_dim)
                        } else {
                            Ty::Mat(e, r_dim, c_dim)
                        }
                    }
                    Ty::Bytes => {
                        if indices.len() != 1 {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`bytes` cannot be indexed with {} indices; expected 1",
                                    indices.len()
                                ))
                                .with_code("E0306")
                                .with_label(expr.span, "expected 1 index"),
                            );
                            return Ty::Error;
                        }
                        Ty::Int
                    }
                    other => {
                        self.diags.push(
                            Diagnostic::error(format!("cannot index into type `{other}`"))
                                .with_code("E0204")
                                .with_label(target.span, "expected `Vec`, `Mat`, or `bytes`"),
                        );
                        Ty::Error
                    }
                }
            }
            ExprKind::Call {
                callee,
                args,
                broadcast,
            } => self.check_call(callee, args, *broadcast, expected, expr.span),
            ExprKind::Try(inner) => {
                let inner_ty = self.check_expr(inner);
                match inner_ty {
                    Ty::Option(t) => {
                        if !matches!(self.current_ret, Some(Ty::Option(_)) | Some(Ty::Error) | None) {
                            let cur = self.current_ret.clone().unwrap_or(Ty::Unit);
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "cannot use `?` on `Option` inside function returning `{cur}`"
                                ))
                                .with_code("E0204")
                                .with_label(expr.span, "enclosing function must return `Option<...>`"),
                            );
                        }
                        *t
                    }
                    Ty::Result(ok, err) => {
                        match self.current_ret.clone() {
                            Some(Ty::Result(_, ret_err)) => {
                                self.expect_compatible(&ret_err, &err, expr.span);
                            }
                            Some(Ty::Error) | None => {}
                            Some(cur) => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "cannot use `?` on `Result` inside function returning `{cur}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(expr.span, "enclosing function must return `Result<..., E>`"),
                                );
                            }
                        }
                        *ok
                    }
                    Ty::Error => Ty::Error,
                    other => {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`?` operator can only be applied to `Option<T>` or `Result<T, E>`, found `{other}`"
                            ))
                            .with_code("E0204")
                            .with_label(expr.span, "expected `Option` or `Result`"),
                        );
                        Ty::Error
                    }
                }
            }
            ExprKind::StructInit {
                path,
                path_spans,
                fields,
                field_spans,
            } => {
                let display_name = path.join(".");
                let mut mod_sym_for_path: Option<SymbolId> = None;
                let canonical = if path.len() == 1 {
                    self.visible_structs.get(&path[0]).cloned()
                } else if path.len() == 2 {
                    self.visible_modules.get(&path[0]).and_then(|mod_canon| {
                        self.modules
                            .get(mod_canon)
                            .filter(|m| m.exported_types.iter().any(|t| t == &path[1]))
                            .map(|m| {
                                mod_sym_for_path = Some(m.symbol_id);
                                path[1].clone()
                            })
                    })
                } else {
                    None
                };
                if let Some(sname) = canonical.filter(|s| self.structs.contains_key(s)) {
                    let info = self.structs.get(&sname).cloned().unwrap();
                    if path.len() == 1 {
                        if let Some(&sp) = path_spans.first() {
                            self.record_ref(info.symbol_id, sp);
                        }
                    } else if path.len() == 2 {
                        if let (Some(msym), Some(&msp)) = (mod_sym_for_path, path_spans.first()) {
                            self.record_ref(msym, msp);
                        }
                        if let Some(&ssp) = path_spans.get(1) {
                            self.record_ref(info.symbol_id, ssp);
                        }
                    }
                    let mut seen_fields = std::collections::BTreeSet::new();
                    for req in &info.required_fields {
                        if !fields.iter().any(|(fname, _)| fname == req) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "missing required field `{req}` in `{display_name}` literal"
                                ))
                                .with_code("E0207")
                                .with_label(expr.span, format!("missing `{req}`")),
                            );
                        }
                    }
                    let mut const_env = IndexMap::new();
                    let mut dim_env = IndexMap::new();
                    let mut ty_env = IndexMap::new();
                    let is_generic_struct = !info.generics.is_empty();
                    let exp_inst_args: Option<Vec<Ty>> = if is_generic_struct {
                        if let Some(Ty::Struct(exp_name)) = expected {
                            self.structs.get(exp_name).and_then(|ei| {
                                if ei.base_name.as_deref() == Some(sname.as_str()) {
                                    Some(ei.type_args.clone())
                                } else {
                                    None
                                }
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(ref eargs) = exp_inst_args {
                        for (gp, arg) in info.generics.iter().zip(eargs.iter()) {
                            ty_env.insert(gp.name.clone(), arg.clone());
                        }
                    }
                    for (idx, (fname, fexpr)) in fields.iter().enumerate() {
                        if !seen_fields.insert(fname.as_str()) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "duplicate field `{fname}` in `{display_name}` literal"
                                ))
                                .with_code("E0207")
                                .with_label(fexpr.span, "duplicate field"),
                            );
                        }
                        if let Some(expected_field) = info.fields.get(fname) {
                            if let (Some(&fsym), Some(&fspan)) =
                                (info.field_symbols.get(fname), field_spans.get(idx))
                            {
                                self.record_ref(fsym, fspan);
                            }
                            if is_generic_struct {
                                let subst_exp =
                                    Self::subst_ty(expected_field, &const_env, &dim_env, &ty_env);
                                let hint = if matches!(subst_exp, Ty::TypeParam(_)) {
                                    None
                                } else {
                                    Some(&subst_exp)
                                };
                                let got = self.check_expr_expected(fexpr, hint);
                                Self::unify_ty(
                                    expected_field,
                                    &got,
                                    &mut const_env,
                                    &mut dim_env,
                                    &mut ty_env,
                                );
                                let concrete_exp =
                                    Self::subst_ty(expected_field, &const_env, &dim_env, &ty_env);
                                if !matches!(concrete_exp, Ty::TypeParam(_)) {
                                    self.expect_compatible(&concrete_exp, &got, fexpr.span);
                                }
                            } else {
                                let got = self.check_expr_expected(fexpr, Some(expected_field));
                                self.expect_compatible(expected_field, &got, fexpr.span);
                            }
                        } else {
                            self.check_expr(fexpr);
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "struct `{display_name}` has no field `{fname}`"
                                ))
                                .with_code("E0207")
                                .with_label(fexpr.span, "unknown field"),
                            );
                        }
                    }
                    if is_generic_struct {
                        let missing_param = info
                            .generics
                            .iter()
                            .any(|gp| !ty_env.contains_key(&gp.name));
                        if missing_param {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "cannot infer type argument(s) for generic struct `{sname}`"
                                ))
                                .with_code("E0208")
                                .with_label(expr.span, "add an explicit type annotation"),
                            );
                            Ty::Error
                        } else {
                            let inferred_args: Vec<Ty> = info
                                .generics
                                .iter()
                                .map(|gp| ty_env[&gp.name].clone())
                                .collect();
                            self.instantiate_struct(&sname, &inferred_args, expr.span)
                        }
                    } else {
                        Ty::Struct(sname)
                    }
                } else {
                    for (_, val) in fields {
                        self.check_expr(val);
                    }
                    self.diags.push(
                        Diagnostic::error(format!("unknown struct `{display_name}`"))
                            .with_code("E0208")
                            .with_label(expr.span, "struct not found in scope"),
                    );
                    Ty::Error
                }
            }
            ExprKind::Closure {
                params,
                ret_ty,
                body,
            } => {
                self.push_scope();
                let mut ptys = Vec::new();
                let mut pmuts = Vec::new();
                for (is_mut, pname, pspan, pty) in params {
                    let t = pty
                        .as_ref()
                        .map(|x| self.resolve_type(x))
                        .unwrap_or_else(Ty::float_dimless);
                    let psym = self.alloc_symbol(
                        pname.clone(),
                        SymbolKind::Parameter,
                        *pspan,
                        *pspan,
                        t.clone(),
                        *is_mut,
                        self.current_fn_name.clone(),
                    );
                    self.record_ty(*pspan, &t);
                    self.define_var(pname.clone(), t.clone(), *is_mut, Some(psym));
                    ptys.push(t);
                    pmuts.push(*is_mut);
                }
                let expected_ret = ret_ty.as_ref().map(|rt| self.resolve_type(rt));
                let body_ty = self.check_expr_expected(body, expected_ret.as_ref());
                self.pop_scope();
                let ret = if let Some(exp) = expected_ret {
                    self.expect_compatible(&exp, &body_ty, body.span);
                    exp
                } else {
                    body_ty
                };
                Ty::Fn {
                    params: ptys,
                    param_muts: pmuts,
                    ret: Box::new(ret),
                }
            }
            ExprKind::Block(blk) => self.check_block_expected(blk, expected),
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let ct = self.check_expr(cond);
                if ct != Ty::Bool && ct != Ty::Error {
                    self.diags.push(
                        Diagnostic::error(format!("`if` condition must be `bool`, found `{ct}`"))
                            .with_code("E0205")
                            .with_label(cond.span, "expected `bool`"),
                    );
                }
                let has_expected = expected.is_some_and(|e| *e != Ty::Error);
                let then_ty = self.check_block_expected(then_branch, expected);
                if let Some(eb) = else_branch {
                    let else_expected = expected.or(if then_ty != Ty::Error {
                        Some(&then_ty)
                    } else {
                        None
                    });
                    let else_ty = self.check_expr_expected(eb, else_expected);
                    if let Some(exp) = expected.filter(|_| has_expected) {
                        self.expect_compatible(exp, &then_ty, then_branch.span);
                        self.expect_compatible(exp, &else_ty, eb.span);
                        exp.clone()
                    } else {
                        self.join_types(&then_ty, &else_ty, eb.span)
                    }
                } else {
                    Ty::Unit
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let scrut_ty = self.check_expr(scrutinee);
                let mut arm_ty = expected
                    .filter(|e| **e != Ty::Error)
                    .cloned()
                    .unwrap_or(Ty::Unit);
                let has_expected = expected.is_some_and(|e| *e != Ty::Error);
                for (i, arm) in arms.iter().enumerate() {
                    self.push_scope();
                    self.bind_pattern(&arm.pat, scrut_ty.clone(), false, arm.span, false);
                    if let Some(g) = &arm.guard {
                        let gt = self.check_expr(g);
                        if gt != Ty::Bool && gt != Ty::Error {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "match guard must be `bool`, found `{gt}`"
                                ))
                                .with_code("E0205")
                                .with_label(g.span, "expected `bool`"),
                            );
                        }
                    }
                    let arm_expected = expected.or(if i > 0 && arm_ty != Ty::Error {
                        Some(&arm_ty)
                    } else {
                        None
                    });
                    let t = self.check_expr_expected(&arm.body, arm_expected);
                    if has_expected {
                        self.expect_compatible(&arm_ty, &t, arm.body.span);
                    } else if i == 0 {
                        arm_ty = t;
                    } else {
                        arm_ty = self.join_types(&arm_ty, &t, arm.body.span);
                    }
                    self.pop_scope();
                }
                arm_ty
            }
        }
    }

    fn check_array(&mut self, rows: &[Vec<Expr>], expected: Option<&Ty>, span: Span) -> Ty {
        let exp_elem = match (rows.len(), expected) {
            (0 | 1, Some(Ty::Vec(e, _))) => Some(e.as_ref()),
            (n, Some(Ty::Mat(e, _, _))) if n > 1 => Some(e.as_ref()),
            _ => None,
        };
        if rows.is_empty() {
            return Ty::Vec(
                Box::new(exp_elem.cloned().unwrap_or_else(Ty::float_dimless)),
                ShapeDim::Const(0),
            );
        }
        let mut elem_ty: Option<Ty> = None;
        let expected_cols = rows[0].len();
        for (r_idx, row) in rows.iter().enumerate() {
            if row.len() != expected_cols {
                self.diags.push(
                    Diagnostic::error(format!(
                        "jagged matrix literal: row {r_idx} has {} elements, expected {expected_cols}",
                        row.len()
                    ))
                    .with_code("E0301")
                    .with_label(span, "all matrix rows must have identical length"),
                );
            }
            for e in row {
                let mut t = self.check_expr_expected(e, exp_elem);
                if let Some(Ty::Vec(_, ShapeDim::Dynamic)) = exp_elem {
                    if let Ty::Vec(inner, _) = t {
                        t = Ty::Vec(inner, ShapeDim::Dynamic);
                    }
                } else if let Some(Ty::Mat(_, ShapeDim::Dynamic, ShapeDim::Dynamic)) = exp_elem {
                    if let Ty::Mat(inner, _, _) = t {
                        t = Ty::Mat(inner, ShapeDim::Dynamic, ShapeDim::Dynamic);
                    }
                }
                if let Some(prev) = elem_ty.take() {
                    elem_ty = Some(self.join_types(&prev, &t, e.span));
                } else {
                    elem_ty = Some(t);
                }
            }
        }
        let e = promote_int_elem(elem_ty.unwrap_or_else(Ty::float_dimless), exp_elem);
        if rows.len() == 1 {
            Ty::Vec(Box::new(e), ShapeDim::Const(expected_cols))
        } else {
            if !e.is_numeric() && e != Ty::Bool && e != Ty::Error {
                self.diags.push(
                    Diagnostic::error(format!(
                        "2D matrix elements must be numeric or `bool`, found `{e}`"
                    ))
                    .with_code("E0301")
                    .with_label(span, "non-numeric matrix element type"),
                );
                return Ty::Error;
            }
            Ty::Mat(
                Box::new(e),
                ShapeDim::Const(rows.len()),
                ShapeDim::Const(expected_cols),
            )
        }
    }

    fn check_binary(&mut self, op: BinaryOp, lhs: &Expr, rhs: &Expr, span: Span) -> Ty {
        if op == BinaryOp::Pipe {
            let mut new_args = vec![CallArg {
                name: None,
                name_span: None,
                value: lhs.clone(),
            }];
            return match &rhs.kind {
                ExprKind::Call {
                    callee,
                    args,
                    broadcast,
                } => {
                    new_args.extend(args.iter().cloned());
                    self.check_call(callee, &new_args, *broadcast, None, span)
                }
                _ => self.check_call(rhs, &new_args, false, None, span),
            };
        }
        let lt = self.check_expr(lhs);
        let rt = self.check_expr(rhs);
        self.check_binary_types(op, &lt, &rt, rhs_is_const_int(rhs), span)
    }

    fn check_binary_types(
        &mut self,
        op: BinaryOp,
        lt: &Ty,
        rt: &Ty,
        rhs_const_int: Option<i16>,
        span: Span,
    ) -> Ty {
        if *lt == Ty::Error || *rt == Ty::Error {
            return Ty::Error;
        }

        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::DotAdd | BinaryOp::DotSub => {
                // String concatenation via `+` (or elementwise `.+`)
                if matches!(op, BinaryOp::Add | BinaryOp::DotAdd)
                    && *lt == Ty::Str
                    && *rt == Ty::Str
                {
                    return Ty::Str;
                }
                match (lt, rt) {
                    (Ty::Int, Ty::Int) => Ty::Int,
                    (Ty::Int, Ty::Float(d)) => {
                        if !d.is_dimensionless() {
                            self.unit_mismatch_error(
                                Dimension::DIMENSIONLESS,
                                *d,
                                "addition/subtraction",
                                span,
                            );
                            return Ty::Error;
                        }
                        Ty::float_dimless()
                    }
                    (Ty::Float(d), Ty::Int) => {
                        if !d.is_dimensionless() {
                            self.unit_mismatch_error(
                                *d,
                                Dimension::DIMENSIONLESS,
                                "addition/subtraction",
                                span,
                            );
                            return Ty::Error;
                        }
                        Ty::float_dimless()
                    }
                    (Ty::Float(d1), Ty::Float(d2)) => {
                        if d1 != d2 {
                            self.unit_mismatch_error(*d1, *d2, "addition/subtraction", span);
                            return Ty::Error;
                        }
                        Ty::Float(*d1)
                    }
                    (Ty::Int, Ty::Complex(d)) => {
                        if !d.is_dimensionless() {
                            self.unit_mismatch_error(
                                Dimension::DIMENSIONLESS,
                                *d,
                                "addition/subtraction",
                                span,
                            );
                            return Ty::Error;
                        }
                        Ty::complex_dimless()
                    }
                    (Ty::Complex(d), Ty::Int) => {
                        if !d.is_dimensionless() {
                            self.unit_mismatch_error(
                                *d,
                                Dimension::DIMENSIONLESS,
                                "addition/subtraction",
                                span,
                            );
                            return Ty::Error;
                        }
                        Ty::complex_dimless()
                    }
                    (Ty::Complex(d1), Ty::Complex(d2))
                    | (Ty::Float(d1), Ty::Complex(d2))
                    | (Ty::Complex(d1), Ty::Float(d2)) => {
                        if d1 != d2 {
                            self.unit_mismatch_error(*d1, *d2, "addition/subtraction", span);
                            return Ty::Error;
                        }
                        Ty::Complex(*d1)
                    }
                    (Ty::Vec(e1, n1), Ty::Vec(e2, n2)) => {
                        if !n1.compatible(*n2) {
                            self.shape_mismatch_error(lt, rt, span);
                            return Ty::Error;
                        }
                        let elem = self.check_binary_types(op, e1, e2, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(elem), n1.refine(*n2))
                    }
                    (Ty::Mat(e1, r1, c1), Ty::Mat(e2, r2, c2)) => {
                        if !r1.compatible(*r2) || !c1.compatible(*c2) {
                            self.shape_mismatch_error(lt, rt, span);
                            return Ty::Error;
                        }
                        let elem = self.check_binary_types(op, e1, e2, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Mat(Box::new(elem), r1.refine(*r2), c1.refine(*c2))
                    }
                    // Broadcasted scalar + vec/mat (requires `.+` or `.-` and matching dimensions!)
                    (Ty::Vec(e, n), s) | (s, Ty::Vec(e, n))
                        if matches!(op, BinaryOp::DotAdd | BinaryOp::DotSub) && s.is_numeric() =>
                    {
                        let elem = self.check_binary_types(op, e, s, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(elem), *n)
                    }
                    (Ty::Vec(e, n), Ty::Str) | (Ty::Str, Ty::Vec(e, n))
                        if op == BinaryOp::DotAdd && **e == Ty::Str =>
                    {
                        Ty::Vec(Box::new(Ty::Str), *n)
                    }
                    (Ty::Mat(e, r, c), s) | (s, Ty::Mat(e, r, c))
                        if matches!(op, BinaryOp::DotAdd | BinaryOp::DotSub) && s.is_numeric() =>
                    {
                        let elem = self.check_binary_types(op, e, s, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Mat(Box::new(elem), *r, *c)
                    }
                    _ => {
                        self.binary_type_error(op, lt, rt, span);
                        Ty::Error
                    }
                }
            }
            BinaryOp::Mul => match (lt, rt) {
                (Ty::Int, Ty::Int) => Ty::Int,
                (Ty::Int, Ty::Float(d)) | (Ty::Float(d), Ty::Int) => Ty::Float(*d),
                (Ty::Float(d1), Ty::Float(d2)) => Ty::Float(d1.mul(*d2)),
                (Ty::Int, Ty::Complex(d)) | (Ty::Complex(d), Ty::Int) => Ty::Complex(*d),
                (Ty::Complex(d1), Ty::Complex(d2))
                | (Ty::Float(d1), Ty::Complex(d2))
                | (Ty::Complex(d1), Ty::Float(d2)) => Ty::Complex(d1.mul(*d2)),
                (Ty::Mat(e1, m, k1), Ty::Vec(e2, k2))
                    if e1.is_numeric() && e2.is_numeric() =>
                {
                    if !k1.compatible(*k2) {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "incompatible matrix-vector shapes: `({m}, {k1}) * ({k2})`"
                            ))
                            .with_code("E0304")
                            .with_label(
                                span,
                                format!("inner dimensions `{k1}` and `{k2}` do not match"),
                            ),
                        );
                        return Ty::Error;
                    }
                    let d = e1
                        .elem_dim()
                        .unwrap_or(Dimension::DIMENSIONLESS)
                        .mul(e2.elem_dim().unwrap_or(Dimension::DIMENSIONLESS));
                    Ty::Vec(Box::new(Ty::Float(d)), *m)
                }
                (Ty::Mat(e1, m, k1), Ty::Mat(e2, k2, n))
                    if e1.is_numeric() && e2.is_numeric() =>
                {
                    if !k1.compatible(*k2) {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "incompatible matrix multiplication shapes: `({m}, {k1}) * ({k2}, {n})`"
                            ))
                            .with_code("E0304")
                            .with_label(
                                span,
                                format!("inner dimensions `{k1}` and `{k2}` do not match"),
                            ),
                        );
                        return Ty::Error;
                    }
                    let d = e1
                        .elem_dim()
                        .unwrap_or(Dimension::DIMENSIONLESS)
                        .mul(e2.elem_dim().unwrap_or(Dimension::DIMENSIONLESS));
                    Ty::Mat(Box::new(Ty::Float(d)), *m, *n)
                }
                (s, Ty::Vec(e, n)) | (Ty::Vec(e, n), s) if s.is_numeric() && e.is_numeric() => {
                    let elem = self.check_binary_types(BinaryOp::Mul, e, s, None, span);
                    if elem == Ty::Error {
                        return Ty::Error;
                    }
                    Ty::Vec(Box::new(elem), *n)
                }
                (s, Ty::Mat(e, r, c)) | (Ty::Mat(e, r, c), s)
                    if s.is_numeric() && e.is_numeric() =>
                {
                    let elem = self.check_binary_types(BinaryOp::Mul, e, s, None, span);
                    if elem == Ty::Error {
                        return Ty::Error;
                    }
                    Ty::Mat(Box::new(elem), *r, *c)
                }
                _ => {
                    self.binary_type_error(op, lt, rt, span);
                    Ty::Error
                }
            },
            BinaryOp::Div => match (lt, rt) {
                (Ty::Int, Ty::Int) => Ty::float_dimless(),
                (Ty::Int, Ty::Float(d)) => Ty::Float(Dimension::DIMENSIONLESS.div(*d)),
                (Ty::Float(d), Ty::Int) => Ty::Float(*d),
                (Ty::Float(d1), Ty::Float(d2)) => Ty::Float(d1.div(*d2)),
                (Ty::Int, Ty::Complex(d)) => Ty::Complex(Dimension::DIMENSIONLESS.div(*d)),
                (Ty::Complex(d), Ty::Int) => Ty::Complex(*d),
                (Ty::Complex(d1), Ty::Complex(d2))
                | (Ty::Float(d1), Ty::Complex(d2))
                | (Ty::Complex(d1), Ty::Float(d2)) => Ty::Complex(d1.div(*d2)),
                (Ty::Vec(e, n), s) if e.is_numeric() && s.is_numeric() => {
                    let elem = self.check_binary_types(BinaryOp::Div, e, s, None, span);
                    if elem == Ty::Error {
                        return Ty::Error;
                    }
                    Ty::Vec(Box::new(elem), *n)
                }
                (Ty::Mat(e, r, c), s) if e.is_numeric() && s.is_numeric() => {
                    let elem = self.check_binary_types(BinaryOp::Div, e, s, None, span);
                    if elem == Ty::Error {
                        return Ty::Error;
                    }
                    Ty::Mat(Box::new(elem), *r, *c)
                }
                _ => {
                    self.binary_type_error(op, lt, rt, span);
                    Ty::Error
                }
            },
            BinaryOp::Solve => {
                let d_a = lt.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                let d_b = rt.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                let out_dim = d_b.div(d_a);
                match (lt, rt) {
                    (Ty::Mat(ea, m1, n), Ty::Vec(eb, m2)) if ea.is_numeric() && eb.is_numeric() => {
                        if !m1.compatible(*n) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "linear solve `\\` requires a square matrix, found `({m1}, {n})`"
                                ))
                                .with_code("E0305")
                                .with_label(
                                    span,
                                    format!("matrix rows `{m1}` must match columns `{n}`"),
                                ),
                            );
                            return Ty::Error;
                        }
                        if !m1.compatible(*m2) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "incompatible linear solve dimensions: `({m1}, {n}) \\ ({m2})`"
                                ))
                                .with_code("E0305")
                                .with_label(
                                    span,
                                    format!("matrix rows `{m1}` must match RHS length `{m2}`"),
                                ),
                            );
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(Ty::Float(out_dim)), n.refine(*m2))
                    }
                    _ => {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "linear solve `\\` requires `Mat \\ Vec`, found `{lt} \\ {rt}`"
                            ))
                            .with_code("E0305")
                            .with_label(span, "expected matrix on LHS and vector on RHS"),
                        );
                        Ty::Error
                    }
                }
            }
            BinaryOp::DotMul | BinaryOp::DotDiv => {
                let scalar_op = if op == BinaryOp::DotMul {
                    BinaryOp::Mul
                } else {
                    BinaryOp::Div
                };
                match (lt, rt) {
                    (Ty::Vec(e1, n1), Ty::Vec(e2, n2)) if e1.is_numeric() && e2.is_numeric() => {
                        if !n1.compatible(*n2) {
                            self.shape_mismatch_error(lt, rt, span);
                            return Ty::Error;
                        }
                        let elem = self.check_binary_types(scalar_op, e1, e2, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(elem), n1.refine(*n2))
                    }
                    (Ty::Mat(e1, r1, c1), Ty::Mat(e2, r2, c2))
                        if e1.is_numeric() && e2.is_numeric() =>
                    {
                        if !r1.compatible(*r2) || !c1.compatible(*c2) {
                            self.shape_mismatch_error(lt, rt, span);
                            return Ty::Error;
                        }
                        let elem = self.check_binary_types(scalar_op, e1, e2, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Mat(Box::new(elem), r1.refine(*r2), c1.refine(*c2))
                    }
                    (Ty::Vec(e, n), s) if e.is_numeric() && s.is_numeric() => {
                        let elem = self.check_binary_types(scalar_op, e, s, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(elem), *n)
                    }
                    (s, Ty::Vec(e, n)) if e.is_numeric() && s.is_numeric() => {
                        let elem = self.check_binary_types(scalar_op, s, e, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(elem), *n)
                    }
                    (Ty::Mat(e, r, c), s) if e.is_numeric() && s.is_numeric() => {
                        let elem = self.check_binary_types(scalar_op, e, s, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Mat(Box::new(elem), *r, *c)
                    }
                    (s, Ty::Mat(e, r, c)) if e.is_numeric() && s.is_numeric() => {
                        let elem = self.check_binary_types(scalar_op, s, e, None, span);
                        if elem == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Mat(Box::new(elem), *r, *c)
                    }
                    _ => {
                        self.binary_type_error(op, lt, rt, span);
                        Ty::Error
                    }
                }
            }
            BinaryOp::Pow | BinaryOp::DotPow => {
                if !rt.is_numeric() || rt.elem_dim().is_some_and(|d| !d.is_dimensionless()) {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "exponent must be a dimensionless number, found `{rt}`"
                        ))
                        .with_code("E0204")
                        .with_label(span, "invalid exponent"),
                    );
                    return Ty::Error;
                }
                match (lt, rhs_const_int) {
                    (Ty::Int, Some(k)) if k >= 0 => Ty::Int,
                    (Ty::Int, _) => Ty::float_dimless(),
                    (Ty::Float(d), Some(k)) => Ty::Float(d.pow(Ratio::int(k))),
                    (Ty::Float(d), None) if d.is_dimensionless() => Ty::float_dimless(),
                    (Ty::Float(d), None) => {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot raise dimensional quantity `float[{d}]` to a non-constant exponent"
                            ))
                            .with_code("E0201")
                            .with_label(span, "use a constant integer exponent or strip units first"),
                        );
                        Ty::Error
                    }
                    (Ty::Complex(d), Some(k)) => Ty::Complex(d.pow(Ratio::int(k))),
                    (Ty::Vec(e, n), Some(k)) if e.is_numeric() => {
                        let nd = e
                            .elem_dim()
                            .unwrap_or(Dimension::DIMENSIONLESS)
                            .pow(Ratio::int(k));
                        Ty::Vec(Box::new(Ty::Float(nd)), *n)
                    }
                    (Ty::Vec(e, n), None)
                        if e.is_numeric()
                            && e.elem_dim().map_or(true, |d| d.is_dimensionless()) =>
                    {
                        Ty::Vec(Box::new(Ty::float_dimless()), *n)
                    }
                    (Ty::Mat(e, r, c), Some(k)) if e.is_numeric() => {
                        let nd = e
                            .elem_dim()
                            .unwrap_or(Dimension::DIMENSIONLESS)
                            .pow(Ratio::int(k));
                        Ty::Mat(Box::new(Ty::Float(nd)), *r, *c)
                    }
                    (Ty::Mat(e, r, c), None)
                        if e.is_numeric()
                            && e.elem_dim().map_or(true, |d| d.is_dimensionless()) =>
                    {
                        Ty::Mat(Box::new(Ty::float_dimless()), *r, *c)
                    }
                    _ => {
                        self.binary_type_error(op, lt, rt, span);
                        Ty::Error
                    }
                }
            }
            BinaryOp::Rem => {
                if *lt == Ty::Int && *rt == Ty::Int {
                    Ty::Int
                } else {
                    self.binary_type_error(op, lt, rt, span);
                    Ty::Error
                }
            }
            BinaryOp::Eq | BinaryOp::Ne => match (lt, rt) {
                (Ty::Int, Ty::Float(d)) => {
                    if !d.is_dimensionless() {
                        self.unit_mismatch_error(Dimension::DIMENSIONLESS, *d, "comparison", span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Float(d), Ty::Int) => {
                    if !d.is_dimensionless() {
                        self.unit_mismatch_error(*d, Dimension::DIMENSIONLESS, "comparison", span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Int, Ty::Complex(d)) => {
                    if !d.is_dimensionless() {
                        self.unit_mismatch_error(Dimension::DIMENSIONLESS, *d, "comparison", span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Complex(d), Ty::Int) => {
                    if !d.is_dimensionless() {
                        self.unit_mismatch_error(*d, Dimension::DIMENSIONLESS, "comparison", span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Float(d1), Ty::Float(d2)) if d1 != d2 => {
                    self.unit_mismatch_error(*d1, *d2, "comparison", span);
                    return Ty::Error;
                }
                (Ty::Vec(e1, n1), Ty::Vec(e2, n2)) => {
                    if !n1.compatible(*n2) {
                        self.shape_mismatch_error(lt, rt, span);
                        return Ty::Error;
                    }
                    if self.check_binary_types(op, e1, e2, None, span) == Ty::Error {
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Mat(e1, r1, c1), Ty::Mat(e2, r2, c2)) => {
                    if !r1.compatible(*r2) || !c1.compatible(*c2) {
                        self.shape_mismatch_error(lt, rt, span);
                        return Ty::Error;
                    }
                    if self.check_binary_types(op, e1, e2, None, span) == Ty::Error {
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Option(a), Ty::Option(b)) => {
                    if **a == Ty::Never || **b == Ty::Never {
                        return Ty::Bool;
                    }
                    if self.check_binary_types(op, a, b, None, span) == Ty::Error {
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Result(ok1, err1), Ty::Result(ok2, err2)) => {
                    if **ok1 != Ty::Never && **ok2 != Ty::Never {
                        if self.check_binary_types(op, ok1, ok2, None, span) == Ty::Error {
                            return Ty::Error;
                        }
                    }
                    if **err1 != Ty::Never && **err2 != Ty::Never {
                        if self.check_binary_types(op, err1, err2, None, span) == Ty::Error {
                            return Ty::Error;
                        }
                    }
                    Ty::Bool
                }
                (a, b) if a == b => Ty::Bool,
                _ => {
                    self.binary_type_error(op, lt, rt, span);
                    Ty::Error
                }
            },
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => match (lt, rt) {
                (Ty::Int, Ty::Int) | (Ty::Str, Ty::Str) => Ty::Bool,
                (Ty::Int, Ty::Float(d)) => {
                    if !d.is_dimensionless() {
                        self.unit_mismatch_error(Dimension::DIMENSIONLESS, *d, "comparison", span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Float(d), Ty::Int) => {
                    if !d.is_dimensionless() {
                        self.unit_mismatch_error(*d, Dimension::DIMENSIONLESS, "comparison", span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Float(d1), Ty::Float(d2)) => {
                    if d1 != d2 {
                        self.unit_mismatch_error(*d1, *d2, "comparison", span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                _ => {
                    self.binary_type_error(op, lt, rt, span);
                    Ty::Error
                }
            },
            BinaryOp::DotEq
            | BinaryOp::DotNe
            | BinaryOp::DotLt
            | BinaryOp::DotLe
            | BinaryOp::DotGt
            | BinaryOp::DotGe => {
                let scalar_cmp = match op {
                    BinaryOp::DotEq => BinaryOp::Eq,
                    BinaryOp::DotNe => BinaryOp::Ne,
                    BinaryOp::DotLt => BinaryOp::Lt,
                    BinaryOp::DotLe => BinaryOp::Le,
                    BinaryOp::DotGt => BinaryOp::Gt,
                    BinaryOp::DotGe => BinaryOp::Ge,
                    _ => unreachable!(),
                };
                match (lt, rt) {
                    (Ty::Vec(e1, n1), Ty::Vec(e2, n2)) => {
                        if !n1.compatible(*n2) {
                            self.shape_mismatch_error(lt, rt, span);
                            return Ty::Error;
                        }
                        if self.check_binary_types(scalar_cmp, e1, e2, None, span) == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(Ty::Bool), n1.refine(*n2))
                    }
                    (Ty::Mat(e1, r1, c1), Ty::Mat(e2, r2, c2)) => {
                        if !r1.compatible(*r2) || !c1.compatible(*c2) {
                            self.shape_mismatch_error(lt, rt, span);
                            return Ty::Error;
                        }
                        if self.check_binary_types(scalar_cmp, e1, e2, None, span) == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Mat(Box::new(Ty::Bool), r1.refine(*r2), c1.refine(*c2))
                    }
                    (Ty::Vec(e, n), s) => {
                        if self.check_binary_types(scalar_cmp, e, s, None, span) == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(Ty::Bool), *n)
                    }
                    (s, Ty::Vec(e, n)) => {
                        if self.check_binary_types(scalar_cmp, s, e, None, span) == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Vec(Box::new(Ty::Bool), *n)
                    }
                    (Ty::Mat(e, r, c), s) => {
                        if self.check_binary_types(scalar_cmp, e, s, None, span) == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Mat(Box::new(Ty::Bool), *r, *c)
                    }
                    (s, Ty::Mat(e, r, c)) => {
                        if self.check_binary_types(scalar_cmp, s, e, None, span) == Ty::Error {
                            return Ty::Error;
                        }
                        Ty::Mat(Box::new(Ty::Bool), *r, *c)
                    }
                    _ => {
                        self.binary_type_error(op, lt, rt, span);
                        Ty::Error
                    }
                }
            }
            BinaryOp::And | BinaryOp::Or => {
                if *lt != Ty::Bool || *rt != Ty::Bool {
                    self.binary_type_error(op, lt, rt, span);
                    return Ty::Error;
                }
                Ty::Bool
            }
            BinaryOp::Pipe => rt.clone(),
        }
    }

    fn check_call(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        broadcast: bool,
        expected: Option<&Ty>,
        span: Span,
    ) -> Ty {
        if let ExprKind::Ident(name) = &callee.kind {
            if matches!(
                name.as_str(),
                "print"
                    | "println"
                    | "panic"
                    | "Some"
                    | "Ok"
                    | "Err"
                    | "sqrt"
                    | "abs"
                    | "hypot"
                    | "atan2"
                    | "sign"
                    | "clamp"
                    | "dot"
                    | "cross"
                    | "norm"
                    | "sum"
                    | "min"
                    | "max"
                    | "linspace"
                    | "zeros"
                    | "ones"
                    | "eye"
                    | "outer"
                    | "diag"
                    | "concat"
                    | "vstack"
                    | "hstack"
                    | "block_diag"
                    | "enumerate"
                    | "zip"
                    | "copy"
                    | "deepcopy"
            ) {
                match name.as_str() {
                    "Some" => {
                        self.builtin_refs.push((callee.span, "Some".into()));
                        if args.len() != 1 {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.arity_error("Some", 1, args.len(), span);
                            return Ty::Error;
                        }
                        let exp_inner = match expected {
                            Some(Ty::Option(inner)) if **inner != Ty::Never => Some(inner.as_ref()),
                            _ => None,
                        };
                        let val_ty = self.check_expr_expected(&args[0].value, exp_inner);
                        let final_inner = if let Some(exp) = exp_inner {
                            self.expect_compatible(exp, &val_ty, args[0].value.span);
                            exp.clone()
                        } else {
                            val_ty
                        };
                        return Ty::Option(Box::new(final_inner));
                    }
                    "Ok" => {
                        self.builtin_refs.push((callee.span, "Ok".into()));
                        if args.len() != 1 {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.arity_error("Ok", 1, args.len(), span);
                            return Ty::Error;
                        }
                        let (exp_ok, exp_err) = match expected {
                            Some(Ty::Result(ok, err)) => (
                                if **ok != Ty::Never { Some(ok.as_ref()) } else { None },
                                (**err).clone(),
                            ),
                            _ => (None, Ty::Never),
                        };
                        let val_ty = self.check_expr_expected(&args[0].value, exp_ok);
                        let final_ok = if let Some(exp) = exp_ok {
                            self.expect_compatible(exp, &val_ty, args[0].value.span);
                            exp.clone()
                        } else {
                            val_ty
                        };
                        return Ty::Result(Box::new(final_ok), Box::new(exp_err));
                    }
                    "Err" => {
                        self.builtin_refs.push((callee.span, "Err".into()));
                        if args.len() != 1 {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.arity_error("Err", 1, args.len(), span);
                            return Ty::Error;
                        }
                        let (exp_ok, exp_err) = match expected {
                            Some(Ty::Result(ok, err)) => (
                                (**ok).clone(),
                                if **err != Ty::Never { Some(err.as_ref()) } else { None },
                            ),
                            _ => (Ty::Never, None),
                        };
                        let val_ty = self.check_expr_expected(&args[0].value, exp_err);
                        let final_err = if let Some(exp) = exp_err {
                            self.expect_compatible(exp, &val_ty, args[0].value.span);
                            exp.clone()
                        } else {
                            val_ty
                        };
                        return Ty::Result(Box::new(exp_ok), Box::new(final_err));
                    }
                    "panic" => {
                        self.builtin_refs.push((callee.span, "panic".into()));
                        if args.len() > 1 {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.arity_error("panic", 1, args.len(), span);
                            return Ty::Never;
                        }
                        if let Some(a0) = args.first() {
                            let mt = self.check_expr(&a0.value);
                            if mt != Ty::Str && mt != Ty::Error {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`panic` message must be `str`, found `{mt}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(a0.value.span, "expected `str`"),
                                );
                            }
                        }
                        return Ty::Never;
                    }
                    "concat" => {
                        self.builtin_refs.push((callee.span, "concat".into()));
                        if args.len() != 1 {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.arity_error("concat", 1, args.len(), span);
                            return Ty::Error;
                        }
                        if let ExprKind::Array { rows } = &args[0].value.kind {
                            if rows.len() == 1 {
                                let mut elem_ty: Option<Ty> = None;
                                for e in &rows[0] {
                                    // Skip inferring from empty `[]` until we know the element type
                                    let is_empty_lit = matches!(&e.kind, ExprKind::Array { rows: r } if r.is_empty());
                                    let exp_vec = elem_ty
                                        .as_ref()
                                        .map(|et| Ty::Vec(Box::new(et.clone()), ShapeDim::Dynamic));
                                    let t = self.check_expr_expected(e, exp_vec.as_ref());
                                    match t {
                                        Ty::Vec(inner, _) => {
                                            if is_empty_lit && elem_ty.is_some() {
                                                // Keep already-inferred element type
                                            } else if is_empty_lit {
                                                // Defer until a non-empty vector is seen
                                            } else if let Some(prev) = elem_ty.take() {
                                                elem_ty = Some(self.join_types(&prev, &inner, e.span));
                                            } else {
                                                elem_ty = Some(*inner);
                                            }
                                        }
                                        Ty::Error => {}
                                        other => {
                                            self.diags.push(
                                                Diagnostic::error(format!(
                                                    "`concat` expects vectors, found `{other}`"
                                                ))
                                                .with_code("E0204")
                                                .with_label(e.span, "expected `Vec`"),
                                            );
                                            return Ty::Error;
                                        }
                                    }
                                }
                                let final_elem = elem_ty.unwrap_or_else(Ty::float_dimless);
                                let outer_ty = Ty::Vec(
                                    Box::new(Ty::Vec(Box::new(final_elem.clone()), ShapeDim::Dynamic)),
                                    ShapeDim::Const(rows[0].len()),
                                );
                                self.record_ty(args[0].value.span, &outer_ty);
                                return Ty::Vec(Box::new(final_elem), ShapeDim::Dynamic);
                            }
                        }
                        let a0 = self.check_expr(&args[0].value);
                        return match &a0 {
                            Ty::Vec(inner, _) => match inner.as_ref() {
                                Ty::Vec(elem, _) => Ty::Vec(elem.clone(), ShapeDim::Dynamic),
                                Ty::Error => Ty::Error,
                                other => {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "`concat` expects `Vec<Vec<T, ?>, ?>`, found `Vec<{other}, ?>`"
                                        ))
                                        .with_code("E0204")
                                        .with_label(args[0].value.span, "expected vector of vectors"),
                                    );
                                    Ty::Error
                                }
                            },
                            Ty::Error => Ty::Error,
                            other => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`concat` expects `Vec<Vec<T, ?>, ?>`, found `{other}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(args[0].value.span, "expected vector of vectors"),
                                );
                                Ty::Error
                            }
                        };
                    }
                    "vstack" | "hstack" | "block_diag" => {
                        self.builtin_refs.push((callee.span, name.clone()));
                        if args.len() != 1 {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.arity_error(name, 1, args.len(), span);
                            return Ty::Error;
                        }
                        if let ExprKind::Array { rows } = &args[0].value.kind {
                            if rows.len() == 1 {
                                let mut elem_ty: Option<Ty> = None;
                                for e in &rows[0] {
                                    let exp_mat = elem_ty.as_ref().map(|et| {
                                        Ty::Mat(
                                            Box::new(et.clone()),
                                            ShapeDim::Dynamic,
                                            ShapeDim::Dynamic,
                                        )
                                    });
                                    let t = self.check_expr_expected(e, exp_mat.as_ref());
                                    match t {
                                        Ty::Mat(inner, _, _) if inner.is_numeric() => {
                                            if let Some(prev) = elem_ty.take() {
                                                elem_ty = Some(self.join_types(&prev, &inner, e.span));
                                            } else {
                                                elem_ty = Some(*inner);
                                            }
                                        }
                                        Ty::Error => {}
                                        other => {
                                            self.diags.push(
                                                Diagnostic::error(format!(
                                                    "`{name}` expects numeric matrices, found `{other}`"
                                                ))
                                                .with_code("E0204")
                                                .with_label(e.span, "expected numeric `Mat`"),
                                            );
                                            return Ty::Error;
                                        }
                                    }
                                }
                                let final_elem = elem_ty.unwrap_or_else(Ty::float_dimless);
                                let outer_ty = Ty::Vec(
                                    Box::new(Ty::Mat(
                                        Box::new(final_elem.clone()),
                                        ShapeDim::Dynamic,
                                        ShapeDim::Dynamic,
                                    )),
                                    ShapeDim::Const(rows[0].len()),
                                );
                                self.record_ty(args[0].value.span, &outer_ty);
                                return Ty::Mat(
                                    Box::new(final_elem),
                                    ShapeDim::Dynamic,
                                    ShapeDim::Dynamic,
                                );
                            }
                        }
                        let a0 = self.check_expr(&args[0].value);
                        return match &a0 {
                            Ty::Vec(inner, _) => match inner.as_ref() {
                                Ty::Mat(elem, _, _) if elem.is_numeric() => {
                                    Ty::Mat(elem.clone(), ShapeDim::Dynamic, ShapeDim::Dynamic)
                                }
                                Ty::Error => Ty::Error,
                                other => {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "`{name}` expects `Vec<Mat<...>, ?>`, found `Vec<{other}, ?>`"
                                        ))
                                        .with_code("E0204")
                                        .with_label(args[0].value.span, "expected vector of matrices"),
                                    );
                                    Ty::Error
                                }
                            },
                            Ty::Error => Ty::Error,
                            other => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`{name}` expects `Vec<Mat<...>, ?>`, found `{other}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(args[0].value.span, "expected vector of matrices"),
                                );
                                Ty::Error
                            }
                        };
                    }
                    _ => {}
                }
                let arg_tys: Vec<Ty> = args.iter().map(|a| self.check_expr(&a.value)).collect();
                match name.as_str() {
                    "print" | "println" => {
                        self.builtin_refs.push((callee.span, name.clone()));
                        return Ty::Unit;
                    }
                    "hypot" | "atan2" => {
                        self.builtin_refs.push((callee.span, name.clone()));
                        if arg_tys.len() != 2 {
                            self.arity_error(name, 2, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        if arg_tys[0] == Ty::Error || arg_tys[1] == Ty::Error {
                            return Ty::Error;
                        }
                        if !arg_tys[0].is_numeric() || !arg_tys[1].is_numeric() {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`{name}` expects numeric inputs, found `({}, {})`",
                                    arg_tys[0], arg_tys[1]
                                ))
                                .with_code("E0204")
                                .with_label(span, "expected numeric arguments"),
                            );
                            return Ty::Error;
                        }
                        let joined = self.join_types(&arg_tys[0], &arg_tys[1], args[1].value.span);
                        if joined == Ty::Error {
                            return Ty::Error;
                        }
                        if name == "atan2" {
                            return Ty::float_dimless();
                        }
                        return Ty::Float(joined.elem_dim().unwrap_or(Dimension::DIMENSIONLESS));
                    }
                    "sign" => {
                        self.builtin_refs.push((callee.span, "sign".into()));
                        if arg_tys.len() != 1 {
                            self.arity_error("sign", 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        let t = &arg_tys[0];
                        if *t == Ty::Error {
                            return Ty::Error;
                        }
                        if !t.is_numeric() && !t.is_numeric_container() {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`sign` expects numeric input, found `{t}`"
                                ))
                                .with_code("E0204")
                                .with_label(args[0].value.span, "expected numeric type"),
                            );
                            return Ty::Error;
                        }
                        return match t {
                            Ty::Vec(_, n) => Ty::Vec(Box::new(Ty::float_dimless()), *n),
                            Ty::Mat(_, r, c) => Ty::Mat(Box::new(Ty::float_dimless()), *r, *c),
                            _ => Ty::float_dimless(),
                        };
                    }
                    "clamp" => {
                        self.builtin_refs.push((callee.span, "clamp".into()));
                        if arg_tys.len() != 3 {
                            self.arity_error("clamp", 3, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        if arg_tys.iter().any(|t| *t == Ty::Error) {
                            return Ty::Error;
                        }
                        if !arg_tys.iter().all(|t| t.is_numeric()) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`clamp` expects 3 numeric arguments, found `({}, {}, {})`",
                                    arg_tys[0], arg_tys[1], arg_tys[2]
                                ))
                                .with_code("E0204")
                                .with_label(span, "expected numeric arguments"),
                            );
                            return Ty::Error;
                        }
                        let t01 = self.join_types(&arg_tys[0], &arg_tys[1], args[1].value.span);
                        return self.join_types(&t01, &arg_tys[2], args[2].value.span);
                    }
                    "eye" => {
                        self.builtin_refs.push((callee.span, "eye".into()));
                        if arg_tys.len() != 1 {
                            self.arity_error("eye", 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        if arg_tys[0] != Ty::Int && arg_tys[0] != Ty::Error {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`eye` dimension must be `int`, found `{}`",
                                    arg_tys[0]
                                ))
                                .with_code("E0204")
                                .with_label(args[0].value.span, "expected `int`"),
                            );
                        }
                        let n = self.const_size_dim("eye", &args[0].value);
                        return Ty::Mat(Box::new(Ty::float_dimless()), n, n);
                    }
                    "outer" => {
                        self.builtin_refs.push((callee.span, "outer".into()));
                        if arg_tys.len() != 2 {
                            self.arity_error("outer", 2, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        match (&arg_tys[0], &arg_tys[1]) {
                            (Ty::Vec(e1, n1), Ty::Vec(e2, n2))
                                if e1.is_numeric() && e2.is_numeric() =>
                            {
                                let d1 = e1.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                                let d2 = e2.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                                return Ty::Mat(Box::new(Ty::Float(d1.mul(d2))), *n1, *n2);
                            }
                            (Ty::Error, _) | (_, Ty::Error) => return Ty::Error,
                            _ => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`outer` requires two numeric vectors, found `({}, {})`",
                                        arg_tys[0], arg_tys[1]
                                    ))
                                    .with_code("E0204")
                                    .with_label(span, "expected `(Vec, Vec)`"),
                                );
                                return Ty::Error;
                            }
                        }
                    }
                    "diag" => {
                        self.builtin_refs.push((callee.span, "diag".into()));
                        if arg_tys.len() != 1 {
                            self.arity_error("diag", 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        return match &arg_tys[0] {
                            Ty::Vec(e, n) if e.is_numeric() => Ty::Mat(e.clone(), *n, *n),
                            Ty::Mat(e, r, c) if e.is_numeric() => {
                                let dim = match (*r, *c) {
                                    (ShapeDim::Const(a), ShapeDim::Const(b)) => {
                                        ShapeDim::Const(a.min(b))
                                    }
                                    _ => ShapeDim::Dynamic,
                                };
                                Ty::Vec(e.clone(), dim)
                            }
                            Ty::Error => Ty::Error,
                            other => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`diag` expects a numeric `Vec` or `Mat`, found `{other}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(args[0].value.span, "expected numeric `Vec` or `Mat`"),
                                );
                                Ty::Error
                            }
                        };
                    }
                    "enumerate" => {
                        self.builtin_refs.push((callee.span, "enumerate".into()));
                        if arg_tys.len() != 1 {
                            self.arity_error("enumerate", 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        return match &arg_tys[0] {
                            Ty::Vec(elem, n) => {
                                Ty::Vec(Box::new(Ty::Tuple(vec![Ty::Int, (**elem).clone()])), *n)
                            }
                            Ty::Error => Ty::Error,
                            other => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`enumerate` expects a `Vec`, found `{other}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(args[0].value.span, "expected `Vec`"),
                                );
                                Ty::Error
                            }
                        };
                    }
                    "zip" => {
                        self.builtin_refs.push((callee.span, "zip".into()));
                        if arg_tys.len() != 2 {
                            self.arity_error("zip", 2, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        return match (&arg_tys[0], &arg_tys[1]) {
                            (Ty::Vec(a, n1), Ty::Vec(b, n2)) => {
                                let dim = match (*n1, *n2) {
                                    (ShapeDim::Const(x), ShapeDim::Const(y)) => {
                                        ShapeDim::Const(x.min(y))
                                    }
                                    _ => ShapeDim::Dynamic,
                                };
                                Ty::Vec(
                                    Box::new(Ty::Tuple(vec![(**a).clone(), (**b).clone()])),
                                    dim,
                                )
                            }
                            (Ty::Error, _) | (_, Ty::Error) => Ty::Error,
                            _ => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`zip` expects two `Vec`s, found `({}, {})`",
                                        arg_tys[0], arg_tys[1]
                                    ))
                                    .with_code("E0204")
                                    .with_label(span, "expected `(Vec, Vec)`"),
                                );
                                Ty::Error
                            }
                        };
                    }
                    "sqrt" => {
                        self.builtin_refs.push((callee.span, "sqrt".into()));
                        if arg_tys.len() != 1 {
                            self.arity_error("sqrt", 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        let t = &arg_tys[0];
                        if *t == Ty::Error {
                            return Ty::Error;
                        }
                        if !t.is_numeric() && !t.is_numeric_container() {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`sqrt` expects numeric input, found `{t}`"
                                ))
                                .with_code("E0204")
                                .with_label(args[0].value.span, "expected numeric type"),
                            );
                            return Ty::Error;
                        }
                        if let Some(d) = t.elem_dim() {
                            return t.with_dim(d.sqrt());
                        }
                        return Ty::float_dimless();
                    }
                    "abs" => {
                        self.builtin_refs.push((callee.span, "abs".into()));
                        if arg_tys.len() != 1 {
                            self.arity_error("abs", 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        let t = &arg_tys[0];
                        if *t == Ty::Error {
                            return Ty::Error;
                        }
                        if !t.is_numeric() && !t.is_numeric_container() {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`abs` expects numeric input, found `{t}`"
                                ))
                                .with_code("E0204")
                                .with_label(args[0].value.span, "expected numeric type"),
                            );
                            return Ty::Error;
                        }
                        return match t {
                            Ty::Complex(d) => Ty::Float(*d),
                            other => other.clone(),
                        };
                    }
                    "dot" => {
                        self.builtin_refs.push((callee.span, "dot".into()));
                        if arg_tys.len() != 2 {
                            self.arity_error("dot", 2, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        match (&arg_tys[0], &arg_tys[1]) {
                            (Ty::Vec(e1, n1), Ty::Vec(e2, n2))
                                if e1.is_numeric() && e2.is_numeric() =>
                            {
                                if !n1.compatible(*n2) {
                                    self.shape_mismatch_error(&arg_tys[0], &arg_tys[1], span);
                                    return Ty::Error;
                                }
                                let d1 = e1.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                                let d2 = e2.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                                return Ty::Float(d1.mul(d2));
                            }
                            (Ty::Error, _) | (_, Ty::Error) => return Ty::Error,
                            _ => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`dot` requires two numeric vectors, found `({}, {})`",
                                        arg_tys[0], arg_tys[1]
                                    ))
                                    .with_code("E0204")
                                    .with_label(span, "expected `(Vec, Vec)`"),
                                );
                                return Ty::Error;
                            }
                        }
                    }
                    "cross" => {
                        self.builtin_refs.push((callee.span, "cross".into()));
                        if arg_tys.len() != 2 {
                            self.arity_error("cross", 2, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        for (i, t) in arg_tys.iter().enumerate() {
                            match t {
                                Ty::Vec(e, ShapeDim::Const(3)) if e.is_numeric() => {}
                                Ty::Error => {}
                                Ty::Vec(_, ShapeDim::Dynamic) => {
                                    self.diags.push(
                                        Diagnostic::error(
                                            "`cross` requires statically fixed 3-element vectors `Vec<_, 3>`, found dynamic `Vec<_, ?>`",
                                        )
                                        .with_code("E0306")
                                        .with_label(args[i].value.span, "expected `Vec<_, 3>`"),
                                    );
                                    return Ty::Error;
                                }
                                Ty::Vec(_, ShapeDim::Const(n)) => {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "`cross` requires 3-element vectors, found length `{n}`"
                                        ))
                                        .with_code("E0306")
                                        .with_label(args[i].value.span, "expected `Vec<_, 3>`"),
                                    );
                                    return Ty::Error;
                                }
                                other => {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "`cross` requires `Vec<_, 3>`, found `{other}`"
                                        ))
                                        .with_code("E0204")
                                        .with_label(args[i].value.span, "expected `Vec<_, 3>`"),
                                    );
                                    return Ty::Error;
                                }
                            }
                        }
                        let d1 = arg_tys[0].elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                        let d2 = arg_tys[1].elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                        return Ty::Vec(Box::new(Ty::Float(d1.mul(d2))), ShapeDim::Const(3));
                    }
                    "norm" | "sum" | "min" | "max" => {
                        self.builtin_refs.push((callee.span, name.clone()));
                        if matches!(name.as_str(), "min" | "max") && arg_tys.len() == 2 {
                            if arg_tys[0] == Ty::Error || arg_tys[1] == Ty::Error {
                                return Ty::Error;
                            }
                            if !arg_tys[0].is_numeric() || !arg_tys[1].is_numeric() {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`{name}` with 2 arguments expects numeric scalars, found `({}, {})`",
                                        arg_tys[0], arg_tys[1]
                                    ))
                                    .with_code("E0204")
                                    .with_label(span, "expected numeric scalars"),
                                );
                                return Ty::Error;
                            }
                            return self.join_types(&arg_tys[0], &arg_tys[1], args[1].value.span);
                        }
                        if arg_tys.len() != 1 {
                            self.arity_error(name, 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        return match &arg_tys[0] {
                            Ty::Vec(e, _) | Ty::Mat(e, _, _) if e.is_numeric() => {
                                if name == "norm" {
                                    Ty::Float(e.elem_dim().unwrap_or(Dimension::DIMENSIONLESS))
                                } else {
                                    (**e).clone()
                                }
                            }
                            Ty::Error => Ty::Error,
                            other => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`{name}` requires a numeric `Vec` or `Mat`, found `{other}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(
                                        args[0].value.span,
                                        "expected numeric `Vec` or `Mat`",
                                    ),
                                );
                                Ty::Error
                            }
                        };
                    }
                    "linspace" => {
                        self.builtin_refs.push((callee.span, "linspace".into()));
                        if arg_tys.len() != 3 {
                            self.arity_error("linspace", 3, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        let bound_ty =
                            self.join_types(&arg_tys[0], &arg_tys[1], args[1].value.span);
                        if arg_tys[2] != Ty::Int && arg_tys[2] != Ty::Error {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`linspace` count must be `int`, found `{}`",
                                    arg_tys[2]
                                ))
                                .with_code("E0204")
                                .with_label(args[2].value.span, "expected `int`"),
                            );
                        }
                        let dim = self.const_size_dim("linspace", &args[2].value);
                        let d = bound_ty.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                        return Ty::Vec(Box::new(Ty::Float(d)), dim);
                    }
                    "zeros" | "ones" => {
                        self.builtin_refs.push((callee.span, name.clone()));
                        if arg_tys.len() != 1 && arg_tys.len() != 2 {
                            self.arity_error(name, 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        for (idx, aty) in arg_tys.iter().enumerate() {
                            if *aty != Ty::Int && *aty != Ty::Error {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`{name}` dimension must be `int`, found `{aty}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(args[idx].value.span, "expected `int`"),
                                );
                            }
                        }
                        if arg_tys.len() == 2 {
                            let r = self.const_size_dim(name, &args[0].value);
                            let c = self.const_size_dim(name, &args[1].value);
                            return Ty::Mat(Box::new(Ty::float_dimless()), r, c);
                        }
                        let n = self.const_size_dim(name, &args[0].value);
                        return Ty::Vec(Box::new(Ty::float_dimless()), n);
                    }
                    "copy" | "deepcopy" => {
                        self.builtin_refs.push((callee.span, name.clone()));
                        if arg_tys.len() != 1 {
                            self.arity_error(name, 1, arg_tys.len(), span);
                            return Ty::Error;
                        }
                        return arg_tys[0].clone();
                    }
                    _ => unreachable!(),
                }
            }
        }

        // Check user function arity & named/positional argument types cleanly
        // (unless shadowed by a local variable / closure binding in scope)
        if let ExprKind::Ident(fname) = &callee.kind {
            if self.lookup_var(fname).is_none() {
                if let Some(finfo) = self.functions.get(fname).cloned() {
                    if let Some(s) = finfo.symbol_id {
                        self.record_ref(s, callee.span);
                        if let Some(caller) = self.current_fn_sym {
                            self.calls.push(CallEdge {
                                caller,
                                callee: s,
                                call_span: callee.span,
                            });
                        }
                    } else {
                        // Builtin math function (`sin`, `cos`, `tan`, `exp`, `ln`, ...)
                        self.builtin_refs.push((callee.span, fname.clone()));
                    }
                    if !broadcast {
                        let mut matched: Vec<(usize, usize)> = Vec::new();
                        let mut arg_tys: Vec<Ty> = Vec::with_capacity(args.len());
                        for (i, arg) in args.iter().enumerate() {
                            let param_idx = if let Some(aname) = &arg.name {
                                finfo.params.iter().position(|(pn, _)| pn == aname)
                            } else if i < finfo.params.len() {
                                Some(i)
                            } else {
                                None
                            };
                            let exp_ty = param_idx.map(|pi| &finfo.params[pi].1);
                            let aty = self.check_expr_expected(&arg.value, exp_ty);
                            arg_tys.push(aty);
                            if let Some(pi) = param_idx {
                                matched.push((pi, i));
                            } else if let Some(aname) = &arg.name {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "unknown named argument `{aname}` in call to `{fname}`"
                                    ))
                                    .with_code("E0209")
                                    .with_label(arg.value.span, "unknown parameter name"),
                                );
                            }
                        }
                        if args.len() < finfo.required_params || args.len() > finfo.params.len() {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "function `{fname}` expects {}..={} argument(s), found {}",
                                    finfo.required_params,
                                    finfo.params.len(),
                                    args.len()
                                ))
                                .with_code("E0209")
                                .with_label(span, "wrong number of arguments"),
                            );
                            return finfo.ret;
                        }
                        let mut const_env: IndexMap<String, ShapeDim> = IndexMap::new();
                        let mut dim_env: IndexMap<String, Dimension> = IndexMap::new();
                        let mut ty_env: IndexMap<String, Ty> = IndexMap::new();
                        if !finfo.generics.is_empty() {
                            for &(pi, ai) in &matched {
                                Self::unify_ty(
                                    &finfo.params[pi].1,
                                    &arg_tys[ai],
                                    &mut const_env,
                                    &mut dim_env,
                                    &mut ty_env,
                                );
                            }
                            if let Some(exp) = expected {
                                Self::unify_ty(
                                    &finfo.ret,
                                    exp,
                                    &mut const_env,
                                    &mut dim_env,
                                    &mut ty_env,
                                );
                            }
                            self.check_trait_bounds(&finfo.generics, &ty_env, fname, span);
                        }
                        for &(pi, ai) in &matched {
                            let (pname, raw_exp) = &finfo.params[pi];
                            let exp = if finfo.generics.is_empty() {
                                raw_exp.clone()
                            } else {
                                Self::subst_ty(raw_exp, &const_env, &dim_env, &ty_env)
                            };
                            self.expect_compatible(&exp, &arg_tys[ai], args[ai].value.span);
                            if finfo.param_muts.get(pi).copied().unwrap_or(false) {
                                self.check_mut_arg(&args[ai].value, pname, fname);
                            }
                        }
                        return if finfo.generics.is_empty() {
                            finfo.ret
                        } else {
                            let raw = Self::subst_ty(&finfo.ret, &const_env, &dim_env, &ty_env);
                            self.ensure_generic_instantiated(&raw, span)
                        };
                    } else {
                        // Broadcasted call: `sin.(xs)`
                        let arg_tys: Vec<Ty> = args
                            .iter()
                            .enumerate()
                            .map(|(i, a)| {
                                if i == 0 {
                                    if let Some((_, param_ty)) = finfo.params.first() {
                                        let exp = match &a.value.kind {
                                            ExprKind::Array { rows } if rows.len() > 1 => Ty::Mat(
                                                Box::new(param_ty.clone()),
                                                ShapeDim::Dynamic,
                                                ShapeDim::Dynamic,
                                            ),
                                            _ => Ty::Vec(
                                                Box::new(param_ty.clone()),
                                                ShapeDim::Dynamic,
                                            ),
                                        };
                                        return self.check_expr_expected(&a.value, Some(&exp));
                                    }
                                }
                                self.check_expr(&a.value)
                            })
                            .collect();
                        if args.len() != 1 {
                            self.arity_error(fname, 1, args.len(), span);
                            return Ty::Error;
                        }
                        return match &arg_tys[0] {
                            Ty::Vec(elem, n) => {
                                if let Some((_, param_ty)) = finfo.params.first() {
                                    self.expect_compatible(param_ty, elem, args[0].value.span);
                                }
                                Ty::Vec(Box::new(finfo.ret), *n)
                            }
                            Ty::Mat(elem, r, c) => {
                                if let Some((_, param_ty)) = finfo.params.first() {
                                    self.expect_compatible(param_ty, elem, args[0].value.span);
                                }
                                Ty::Mat(Box::new(finfo.ret), *r, *c)
                            }
                            Ty::Error => Ty::Error,
                            other => {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "cannot broadcast `{fname}.(...)` over non-tensor `{other}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(args[0].value.span, "expected `Vec` or `Mat`"),
                                );
                                Ty::Error
                            }
                        };
                    }
                }
                if let Some(ef) = self.extern_fns.get(fname).cloned() {
                    if let Some(s) = ef.symbol_id {
                        self.record_ref(s, callee.span);
                        if let Some(caller) = self.current_fn_sym {
                            self.calls.push(CallEdge {
                                caller,
                                callee: s,
                                call_span: callee.span,
                            });
                        }
                    }
                    return self.check_callable_call(fname, &ef, args, span);
                }
            }
        }

        // Method & module calls (`recv.method(...)` or `mod.func(...)`)
        if let ExprKind::Field {
            target,
            name,
            name_span,
        } = &callee.kind
        {
            let receiver = self.check_expr(target);
            if receiver == Ty::Error {
                for a in args {
                    self.check_expr(&a.value);
                }
                return Ty::Error;
            }
            if let Ty::Handle(ref h) = receiver {
                if let Some(mod_name) = h.strip_prefix("mod:") {
                    let mod_fn = format!("{mod_name}.{name}");
                    // Core compiler-intrinsic AD module (`ad.deriv`, `ad.grad`)
                    if mod_name == "ad" {
                        self.builtin_refs.push((callee.span, mod_fn.clone()));
                        self.builtin_refs.push((*name_span, mod_fn.clone()));
                        return match name.as_str() {
                            "deriv" | "value_and_deriv" => {
                                let is_val_and = name == "value_and_deriv";
                                let api_name = if is_val_and {
                                    "ad.value_and_deriv"
                                } else {
                                    "ad.deriv"
                                };
                                let mut arg_tys = Vec::with_capacity(args.len());
                                if let Some(a0) = args.first() {
                                    arg_tys.push(self.check_expr(&a0.value));
                                }
                                if let Some(a1) = args.get(1) {
                                    let exp1 = match arg_tys.first() {
                                        Some(Ty::Fn { params, .. }) => params.first().cloned(),
                                        _ => None,
                                    };
                                    arg_tys.push(self.check_expr_expected(&a1.value, exp1.as_ref()));
                                }
                                for a in args.iter().skip(2) {
                                    arg_tys.push(self.check_expr(&a.value));
                                }
                                if arg_tys.len() != 2 {
                                    self.arity_error(api_name, 2, arg_tys.len(), span);
                                    return Ty::Error;
                                }
                                if let (Ty::Fn { params, ret, .. }, x_ty) =
                                    (&arg_tys[0], &arg_tys[1])
                                {
                                    let mut sig_ok = true;
                                    if params.len() != 1 {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`{api_name}` requires a function of 1 parameter, found {} parameters",
                                                params.len()
                                            ))
                                            .with_code("E0211")
                                            .with_label(
                                                args[0].value.span,
                                                "expected `fn(float) -> float`",
                                            ),
                                        );
                                        sig_ok = false;
                                    } else {
                                        let p0 = &params[0];
                                        if *p0 != Ty::Error && !matches!(p0, Ty::Float(_)) {
                                            self.diags.push(
                                                Diagnostic::error(format!(
                                                    "`{api_name}` requires a scalar `float` parameter, found `{p0}`"
                                                ))
                                                .with_code("E0211")
                                                .with_label(
                                                    args[0].value.span,
                                                    "non-scalar parameter cannot be differentiated with `ad.deriv`",
                                                ),
                                            );
                                            sig_ok = false;
                                        }
                                        self.expect_compatible(p0, x_ty, args[1].value.span);
                                    }
                                    if **ret != Ty::Error && !matches!(ret.as_ref(), Ty::Float(_)) {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`{api_name}` requires a scalar `float` return type, found `{ret}`"
                                            ))
                                            .with_code("E0211")
                                            .with_label(
                                                args[0].value.span,
                                                "non-scalar return type cannot be differentiated with `ad.deriv`",
                                            ),
                                        );
                                        sig_ok = false;
                                    }
                                    if sig_ok {
                                        match &args[0].value.kind {
                                            ExprKind::Ident(fn_name) => {
                                                if self.lookup_var(fn_name).is_some() {
                                                    self.diags.push(
                                                        Diagnostic::error(format!(
                                                            "cannot differentiate local function value `{fn_name}`: `{api_name}` requires a statically known top-level SciScript function"
                                                        ))
                                                        .with_code("E0211")
                                                        .with_label(
                                                            args[0].value.span,
                                                            "local variable or parameter has no statically known analytical derivative",
                                                        ),
                                                    );
                                                } else if self.extern_fns.contains_key(fn_name) {
                                                    self.diags.push(
                                                        Diagnostic::error(format!(
                                                            "cannot differentiate extern function `{fn_name}`: no analytical derivative is available"
                                                        ))
                                                        .with_code("E0211")
                                                        .with_label(
                                                            args[0].value.span,
                                                            "extern function has no analytical derivative",
                                                        ),
                                                    );
                                                } else if let Some(finfo) =
                                                    self.functions.get(fn_name)
                                                {
                                                    if !finfo.generics.is_empty() {
                                                        self.diags.push(
                                                            Diagnostic::error(format!(
                                                                "cannot differentiate generic function `{fn_name}` with `{api_name}`"
                                                            ))
                                                            .with_code("E0211")
                                                            .with_label(
                                                                args[0].value.span,
                                                                "generic function cannot be differentiated directly",
                                                            ),
                                                        );
                                                    } else {
                                                        self.ad_deriv_requests
                                                            .push((fn_name.clone(), span));
                                                    }
                                                } else {
                                                    self.diags.push(
                                                        Diagnostic::error(format!(
                                                            "cannot differentiate `{fn_name}`: `{api_name}` requires a top-level SciScript function"
                                                        ))
                                                        .with_code("E0211")
                                                        .with_label(
                                                            args[0].value.span,
                                                            "no analytical derivative available",
                                                        ),
                                                    );
                                                }
                                            }
                                            _ => {
                                                self.diags.push(
                                                    Diagnostic::error(format!(
                                                        "cannot differentiate expression: `{api_name}` requires the name of a top-level SciScript function"
                                                    ))
                                                    .with_code("E0211")
                                                    .with_label(
                                                        args[0].value.span,
                                                        "expected a top-level function name",
                                                    ),
                                                );
                                            }
                                        }
                                    }
                                    let dy = ret.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                                    let dx = params
                                        .first()
                                        .and_then(|t| t.elem_dim())
                                        .or_else(|| x_ty.elem_dim())
                                        .unwrap_or(Dimension::DIMENSIONLESS);
                                    if is_val_and {
                                        return Ty::Tuple(vec![Ty::Float(dy), Ty::Float(dy.div(dx))]);
                                    }
                                    return Ty::Float(dy.div(dx));
                                }
                                if arg_tys[0] != Ty::Error {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "`{api_name}` first argument must be a function, found `{}`",
                                            arg_tys[0]
                                        ))
                                        .with_code("E0204")
                                        .with_label(args[0].value.span, "expected function"),
                                    );
                                    return Ty::Error;
                                }
                                if is_val_and {
                                    Ty::Tuple(vec![Ty::float_dimless(), Ty::float_dimless()])
                                } else {
                                    Ty::float_dimless()
                                }
                            }
                            "grad" | "value_and_grad" => {
                                let is_val_and = name == "value_and_grad";
                                let api_name = if is_val_and {
                                    "ad.value_and_grad"
                                } else {
                                    "ad.grad"
                                };
                                let mut arg_tys = Vec::with_capacity(args.len());
                                if let Some(a0) = args.first() {
                                    arg_tys.push(self.check_expr(&a0.value));
                                }
                                let fn_param_tys: Vec<Ty> = match arg_tys.first() {
                                    Some(Ty::Fn { params, .. }) => params.clone(),
                                    _ => Vec::new(),
                                };
                                for (idx, a) in args.iter().skip(1).enumerate() {
                                    let exp = fn_param_tys.get(idx);
                                    arg_tys.push(self.check_expr_expected(&a.value, exp));
                                }
                                let is_fn_form = arg_tys.len() == 1;
                                if let Ty::Fn { params, ret, .. } = &arg_tys[0] {
                                    let expected_args = if is_fn_form {
                                        1
                                    } else {
                                        1 + params.len().max(1)
                                    };
                                    if arg_tys.len() != expected_args {
                                        self.arity_error(api_name, expected_args, arg_tys.len(), span);
                                        return Ty::Error;
                                    }
                                    let is_eval_fn_form = is_fn_form
                                        && is_val_and
                                        && matches!(ret.as_ref(), Ty::Struct(s) if s == "Eval");
                                    if is_fn_form && params.len() != 1 && !(is_eval_fn_form && params.len() == 2) {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`{api_name}` function-value form requires a function of 1 parameter, found {} parameters",
                                                params.len()
                                            ))
                                            .with_code("E0211")
                                            .with_label(
                                                args[0].value.span,
                                                "expected `fn(Vec<float, N>) -> float`",
                                            ),
                                        );
                                        return Ty::Error;
                                    }
                                    let x_ty = arg_tys.get(1);
                                    let mut sig_ok = true;
                                    let mut out_dim = ShapeDim::Dynamic;
                                    let mut dx = Dimension::DIMENSIONLESS;
                                    let mut p0_ty = Ty::Vec(
                                        Box::new(Ty::float_dimless()),
                                        ShapeDim::Dynamic,
                                    );
                                    if params.is_empty() {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`{api_name}` requires a function with at least 1 parameter, found 0 parameters"
                                            ))
                                            .with_code("E0211")
                                            .with_label(
                                                args[0].value.span,
                                                "expected `fn(Vec<float, N>, ...) -> float`",
                                            ),
                                        );
                                        sig_ok = false;
                                    } else {
                                        let p0 = &params[0];
                                        p0_ty = p0.clone();
                                        match p0 {
                                            Ty::Vec(elem, dim) if matches!(elem.as_ref(), Ty::Float(_)) => {
                                                out_dim = dim.clone();
                                                dx = elem.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                                            }
                                            Ty::Error => {}
                                            _ => {
                                                self.diags.push(
                                                    Diagnostic::error(format!(
                                                        "`{api_name}` requires a `Vec<float, _>` first parameter, found `{p0}`"
                                                    ))
                                                    .with_code("E0211")
                                                    .with_label(
                                                        args[0].value.span,
                                                        "expected `Vec<float, _>` parameter",
                                                    ),
                                                );
                                                sig_ok = false;
                                            }
                                        }
                                        if let Some(xt) = x_ty {
                                            if matches!(out_dim, ShapeDim::Dynamic) {
                                                if let Ty::Vec(_, x_dim) = xt {
                                                    out_dim = x_dim.clone();
                                                }
                                            }
                                            self.expect_compatible(p0, xt, args[1].value.span);
                                        }
                                        for (pi, (param_ty, arg_ty)) in params
                                            .iter()
                                            .skip(1)
                                            .zip(arg_tys.iter().skip(2))
                                            .enumerate()
                                        {
                                            self.expect_compatible(
                                                param_ty,
                                                arg_ty,
                                                args[pi + 2].value.span,
                                            );
                                        }
                                    }
                                    let is_eval_ret = is_fn_form
                                        && is_val_and
                                        && matches!(ret.as_ref(), Ty::Struct(s) if s == "Eval");
                                    if **ret != Ty::Error
                                        && !matches!(ret.as_ref(), Ty::Float(_))
                                        && !is_eval_ret
                                    {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`{api_name}` requires a scalar `float` return type, found `{ret}`"
                                            ))
                                            .with_code("E0211")
                                            .with_label(
                                                args[0].value.span,
                                                "non-scalar return type cannot be differentiated with `ad.grad`",
                                            ),
                                        );
                                        sig_ok = false;
                                    }
                                    if sig_ok {
                                        match &args[0].value.kind {
                                            ExprKind::Ident(fn_name) => {
                                                if self.lookup_var(fn_name).is_some() {
                                                    self.diags.push(
                                                        Diagnostic::error(format!(
                                                            "cannot differentiate local function value `{fn_name}`: `{api_name}` requires a statically known top-level SciScript function"
                                                        ))
                                                        .with_code("E0211")
                                                        .with_label(
                                                            args[0].value.span,
                                                            "local variable or parameter has no statically known analytical derivative",
                                                        ),
                                                    );
                                                } else if self.extern_fns.contains_key(fn_name) {
                                                    self.diags.push(
                                                        Diagnostic::error(format!(
                                                            "cannot differentiate extern function `{fn_name}`: no analytical derivative is available"
                                                        ))
                                                        .with_code("E0211")
                                                        .with_label(
                                                            args[0].value.span,
                                                            "extern function has no analytical derivative",
                                                        ),
                                                    );
                                                } else if let Some(finfo) =
                                                    self.functions.get(fn_name)
                                                {
                                                    if !finfo.generics.is_empty() {
                                                        self.diags.push(
                                                            Diagnostic::error(format!(
                                                                "cannot differentiate generic function `{fn_name}` with `{api_name}`"
                                                            ))
                                                            .with_code("E0211")
                                                            .with_label(
                                                                args[0].value.span,
                                                                "generic function cannot be differentiated directly",
                                                            ),
                                                        );
                                                    } else {
                                                        self.ad_deriv_requests
                                                            .push((fn_name.clone(), span));
                                                    }
                                                } else {
                                                    self.diags.push(
                                                        Diagnostic::error(format!(
                                                            "cannot differentiate `{fn_name}`: `{api_name}` requires a top-level SciScript function"
                                                        ))
                                                        .with_code("E0211")
                                                        .with_label(
                                                            args[0].value.span,
                                                            "no analytical derivative available",
                                                        ),
                                                    );
                                                }
                                            }
                                            _ => {
                                                self.diags.push(
                                                    Diagnostic::error(format!(
                                                        "cannot differentiate expression: `{api_name}` requires the name of a top-level SciScript function"
                                                    ))
                                                    .with_code("E0211")
                                                    .with_label(
                                                        args[0].value.span,
                                                        "expected a top-level function name",
                                                    ),
                                                );
                                            }
                                        }
                                    }
                                    if is_eval_ret {
                                        let ret_params = if params.len() == 2 {
                                            vec![p0_ty, params[1].clone()]
                                        } else {
                                            vec![p0_ty]
                                        };
                                        let ret_muts = vec![false; ret_params.len()];
                                        return Ty::Fn {
                                            param_muts: ret_muts,
                                            params: ret_params,
                                            ret: Box::new(Ty::Struct("Eval".into())),
                                        };
                                    }
                                    let dy = ret.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                                    let grad_ty = Ty::Vec(Box::new(Ty::Float(dy.div(dx))), out_dim);
                                    if is_fn_form {
                                        let ret_ty = if is_val_and {
                                            Ty::Tuple(vec![Ty::Float(dy), grad_ty])
                                        } else {
                                            grad_ty
                                        };
                                        return Ty::Fn {
                                            param_muts: vec![false],
                                            params: vec![p0_ty],
                                            ret: Box::new(ret_ty),
                                        };
                                    }
                                    if is_val_and {
                                        return Ty::Tuple(vec![Ty::Float(dy), grad_ty]);
                                    }
                                    return grad_ty;
                                }
                                if arg_tys[0] != Ty::Error {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "`{api_name}` first argument must be a function, found `{}`",
                                            arg_tys[0]
                                        ))
                                        .with_code("E0204")
                                        .with_label(args[0].value.span, "expected function"),
                                    );
                                    return Ty::Error;
                                }
                                let fallback_grad = arg_tys.get(1).cloned().unwrap_or(Ty::Vec(
                                    Box::new(Ty::float_dimless()),
                                    ShapeDim::Dynamic,
                                ));
                                if is_val_and {
                                    Ty::Tuple(vec![Ty::float_dimless(), fallback_grad])
                                } else {
                                    fallback_grad
                                }
                            }
                            "stop_grad" => {
                                let mut arg_tys = Vec::with_capacity(args.len());
                                for a in args {
                                    arg_tys.push(self.check_expr(&a.value));
                                }
                                if arg_tys.len() != 1 {
                                    self.arity_error("ad.stop_grad", 1, arg_tys.len(), span);
                                    return Ty::Error;
                                }
                                arg_tys.into_iter().next().unwrap_or(Ty::Error)
                            }
                            _ => {
                                for a in args {
                                    self.check_expr(&a.value);
                                }
                                self.diags.push(
                                    Diagnostic::error(format!("unknown function `{mod_fn}`"))
                                        .with_code("E0207")
                                        .with_label(*name_span, "not found in module"),
                                );
                                Ty::Error
                            }
                        };
                    }
                    // Package-defined module functions (loaded dynamically from `.sci` files)
                    if let Some(minfo) = self.modules.get(mod_name).cloned() {
                        if let Some(callable) = minfo.functions.get(name) {
                            if let Some(fsym) = callable.symbol_id {
                                self.record_ref(fsym, *name_span);
                                if let Some(caller) = self.current_fn_sym {
                                    self.calls.push(CallEdge {
                                        caller,
                                        callee: fsym,
                                        call_span: *name_span,
                                    });
                                }
                            } else {
                                self.builtin_refs.push((*name_span, mod_fn.clone()));
                            }
                            return self.check_callable_call(&mod_fn, callable, args, span);
                        }
                    }
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.diags.push(
                        Diagnostic::error(format!("unknown function `{mod_fn}`"))
                            .with_code("E0207")
                            .with_label(*name_span, "not found in module"),
                    );
                    return Ty::Error;
                }
                // Static/associated `impl` method calls or enum variant constructors (`Counter.new(...)`, `Color.Rgb(...)`)
                if let Some(tname) = h.strip_prefix("type:") {
                    if let Some(bound_trait) = self.active_type_bounds.get(tname).cloned() {
                        if let Some(callable) = self
                            .traits
                            .get(&bound_trait)
                            .and_then(|t| t.methods.get(name))
                            .cloned()
                        {
                            if !callable.is_static {
                                for a in args {
                                    self.check_expr(&a.value);
                                }
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "trait method `{bound_trait}.{name}` takes `self` and cannot be called statically on `{tname}`"
                                    ))
                                    .with_code("E0207")
                                    .with_label(*name_span, "requires an instance receiver"),
                                );
                                return Ty::Error;
                            }
                            let subst_callable = Self::subst_self_in_callable(
                                &callable,
                                &Ty::TypeParam(tname.to_string()),
                            );
                            return self.check_callable_call(
                                &format!("{bound_trait}.{name}"),
                                &subst_callable,
                                args,
                                span,
                            );
                        }
                    }
                    if tname == "Problem" && name == "new" && self.extern_types.contains_key("Problem") {
                        let mut eval_arg: Option<&CallArg> = None;
                        let mut ctx_arg: Option<&CallArg> = None;
                        let mut ineq_tol_arg: Option<&CallArg> = None;
                        let mut eq_tol_arg: Option<&CallArg> = None;
                        let mut pos_idx = 0usize;
                        for a in args {
                            if let Some(lbl) = &a.name {
                                match lbl.as_str() {
                                    "eval" => eval_arg = Some(a),
                                    "ctx" => ctx_arg = Some(a),
                                    "ineq_tol" => ineq_tol_arg = Some(a),
                                    "eq_tol" => eq_tol_arg = Some(a),
                                    other => {
                                        self.check_expr(&a.value);
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`Problem.new` has no parameter named `{other}`"
                                            ))
                                            .with_code("E0210")
                                            .with_label(a.value.span, "unknown named argument"),
                                        );
                                    }
                                }
                            } else {
                                match pos_idx {
                                    0 => eval_arg = Some(a),
                                    1 => ineq_tol_arg = Some(a),
                                    2 => eq_tol_arg = Some(a),
                                    _ => {
                                        self.check_expr(&a.value);
                                        self.diags.push(
                                            Diagnostic::error("`Problem.new` takes at most 3 positional arguments (`eval`, `ineq_tol`, `eq_tol`)")
                                                .with_code("E0209")
                                                .with_label(a.value.span, "unexpected positional argument"),
                                        );
                                    }
                                }
                                pos_idx += 1;
                            }
                        }
                        if let Some(a) = ineq_tol_arg {
                            let ty = self.check_expr_expected(&a.value, Some(&Ty::float_dimless()));
                            self.expect_compatible(&Ty::float_dimless(), &ty, a.value.span);
                        }
                        if let Some(a) = eq_tol_arg {
                            let ty = self.check_expr_expected(&a.value, Some(&Ty::float_dimless()));
                            self.expect_compatible(&Ty::float_dimless(), &ty, a.value.span);
                        }
                        let Some(ev_a) = eval_arg else {
                            if let Some(ca) = ctx_arg {
                                self.check_expr(&ca.value);
                            }
                            self.diags.push(
                                Diagnostic::error("`Problem.new` requires an `eval` function argument")
                                    .with_code("E0209")
                                    .with_label(span, "missing `eval` argument"),
                            );
                            return Ty::Handle("Problem".into());
                        };
                        let ev_ty = self.check_expr(&ev_a.value);
                        if let Ty::Fn { params, ret, .. } = &ev_ty {
                            if !matches!(ret.as_ref(), Ty::Struct(s) if s == "Eval") && **ret != Ty::Error {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`Problem.new` requires `eval` to return `Eval`, found `{ret}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(ev_a.value.span, "expected return type `Eval`"),
                                );
                            }
                            if let Some(ca) = ctx_arg {
                                let ctx_ty = if params.len() == 2 {
                                    self.check_expr_expected(&ca.value, Some(&params[1]))
                                } else {
                                    self.check_expr(&ca.value)
                                };
                                if params.len() != 2 {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "`Problem.new` with `ctx:` requires `eval` to take 2 parameters `(Vec<float, ?>, Ctx)`, found {}",
                                            params.len()
                                        ))
                                        .with_code("E0204")
                                        .with_label(ev_a.value.span, "expected `fn(Vec<float, ?>, Ctx) -> Eval`"),
                                    );
                                } else {
                                    self.expect_compatible(&params[1], &ctx_ty, ca.value.span);
                                }
                            } else if params.len() != 1 {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`Problem.new` without `ctx:` requires `eval` to take 1 parameter `(Vec<float, ?>)`, found {}",
                                        params.len()
                                    ))
                                    .with_code("E0204")
                                    .with_label(ev_a.value.span, "expected `fn(Vec<float, ?>) -> Eval` (or pass `ctx:`)"),
                                );
                            }
                            if let Some(p0) = params.first() {
                                if !matches!(p0, Ty::Vec(elem, _) if matches!(elem.as_ref(), Ty::Float(_))) && *p0 != Ty::Error {
                                    self.diags.push(
                                        Diagnostic::error(format!(
                                            "`Problem.new` requires `eval`'s first parameter to be `Vec<float, ?>`, found `{p0}`"
                                        ))
                                        .with_code("E0204")
                                        .with_label(ev_a.value.span, "expected `Vec<float, ?>` first parameter"),
                                    );
                                }
                            }
                        } else if ev_ty != Ty::Error {
                            if let Some(ca) = ctx_arg {
                                self.check_expr(&ca.value);
                            }
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "`Problem.new` requires a function as its first argument, found `{ev_ty}`"
                                ))
                                .with_code("E0204")
                                .with_label(ev_a.value.span, "expected function returning `Eval`"),
                            );
                        } else if let Some(ca) = ctx_arg {
                            self.check_expr(&ca.value);
                        }
                        return Ty::Handle("Problem".into());
                    }
                    if tname == "Option" && name == "Some" {
                        if args.len() != 1 {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.arity_error("Option.Some", 1, args.len(), span);
                            return Ty::Error;
                        }
                        let exp_inner = match expected {
                            Some(Ty::Option(inner)) if **inner != Ty::Never => Some(inner.as_ref()),
                            _ => None,
                        };
                        let val_ty = self.check_expr_expected(&args[0].value, exp_inner);
                        let final_inner = if let Some(exp) = exp_inner {
                            self.expect_compatible(exp, &val_ty, args[0].value.span);
                            exp.clone()
                        } else {
                            val_ty
                        };
                        return Ty::Option(Box::new(final_inner));
                    }
                    if tname == "Result" && (name == "Ok" || name == "Err") {
                        if args.len() != 1 {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.arity_error(&format!("Result.{name}"), 1, args.len(), span);
                            return Ty::Error;
                        }
                        if name == "Ok" {
                            let (exp_ok, exp_err) = match expected {
                                Some(Ty::Result(ok, err)) => (
                                    if **ok != Ty::Never { Some(ok.as_ref()) } else { None },
                                    (**err).clone(),
                                ),
                                _ => (None, Ty::Never),
                            };
                            let val_ty = self.check_expr_expected(&args[0].value, exp_ok);
                            let final_ok = if let Some(exp) = exp_ok {
                                self.expect_compatible(exp, &val_ty, args[0].value.span);
                                exp.clone()
                            } else {
                                val_ty
                            };
                            return Ty::Result(Box::new(final_ok), Box::new(exp_err));
                        } else {
                            let (exp_ok, exp_err) = match expected {
                                Some(Ty::Result(ok, err)) => (
                                    (**ok).clone(),
                                    if **err != Ty::Never { Some(err.as_ref()) } else { None },
                                ),
                                _ => (Ty::Never, None),
                            };
                            let val_ty = self.check_expr_expected(&args[0].value, exp_err);
                            let final_err = if let Some(exp) = exp_err {
                                self.expect_compatible(exp, &val_ty, args[0].value.span);
                                exp.clone()
                            } else {
                                val_ty
                            };
                            return Ty::Result(Box::new(exp_ok), Box::new(final_err));
                        }
                    }
                    if let Some(einfo) = self.enums.get(tname).cloned() {
                        if let Some(vinfo) = einfo.variants.get(name) {
                            self.record_ref(vinfo.symbol_id, *name_span);
                            let params: Vec<ParamInfo> = vinfo
                                .fields
                                .iter()
                                .enumerate()
                                .map(|(i, (fname, fty))| ParamInfo {
                                    name: fname.clone().unwrap_or_else(|| format!("arg{i}")),
                                    name_span: Span::DUMMY,
                                    ty: fty.clone(),
                                    is_mut: false,
                                    has_default: false,
                                })
                                .collect();
                            let ret_ty = if einfo.generics.is_empty() {
                                Ty::Enum(tname.to_string())
                            } else {
                                let args: Vec<Ty> = einfo
                                    .generics
                                    .iter()
                                    .map(|g| Ty::TypeParam(g.name.clone()))
                                    .collect();
                                let inst = self.instantiate_enum(tname, &args, Span::DUMMY);
                                if let Ty::Enum(_) = inst {
                                    inst
                                } else {
                                    Ty::Enum(tname.to_string())
                                }
                            };
                            let callable = CallableInfo {
                                name: name.to_string(),
                                generics: einfo.generics.clone(),
                                required_params: params.len(),
                                params,
                                ret: ret_ty,
                                doc: vinfo.doc.clone(),
                                extern_symbol: None,
                                is_static: true,
                                self_is_mut: false,
                                symbol_id: Some(vinfo.symbol_id),
                            };
                            let qualified = format!("{tname}.{name}");
                            let raw_ret = self.check_callable_call(&qualified, &callable, args, span);
                            if !einfo.generics.is_empty() {
                                if let Ty::Enum(ref inst_name) = raw_ret {
                                    if let Some((b, args_str)) = split_generic_name(inst_name) {
                                        if b == tname {
                                            let mut resolved_args: Vec<Ty> = args_str
                                                .iter()
                                                .map(|a| parse_simple_ty_name(a, true))
                                                .collect();
                                            if let Some(Ty::Enum(exp_name)) = expected {
                                                if let Some(exp_info) = self.enums.get(exp_name) {
                                                    if exp_info.base_name.as_deref() == Some(tname)
                                                        && exp_info.type_args.len()
                                                            == resolved_args.len()
                                                    {
                                                        for (ra, ea) in resolved_args
                                                            .iter_mut()
                                                            .zip(exp_info.type_args.iter())
                                                        {
                                                            if matches!(ra, Ty::TypeParam(_)) {
                                                                *ra = ea.clone();
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            return self.instantiate_enum(
                                                tname,
                                                &resolved_args,
                                                span,
                                            );
                                        }
                                    }
                                }
                            }
                            return raw_ret;
                        }
                    }
                    if let Some(callable) = self
                        .methods
                        .get(tname)
                        .and_then(|ms| ms.get(name))
                        .cloned()
                    {
                        if !callable.is_static {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "method `{tname}.{name}` takes `self` and cannot be called statically on type `{tname}`"
                                ))
                                .with_code("E0207")
                                .with_label(*name_span, "requires an instance receiver"),
                            );
                            return Ty::Error;
                        }
                        let qualified = format!("{tname}.{name}");
                        if let Some(msym) = callable.symbol_id {
                            self.record_ref(msym, *name_span);
                            if let Some(caller) = self.current_fn_sym {
                                self.calls.push(CallEdge {
                                    caller,
                                    callee: msym,
                                    call_span: *name_span,
                                });
                            }
                        } else {
                            self.builtin_refs.push((*name_span, qualified.clone()));
                        }
                        let res = self.check_callable_call(&qualified, &callable, args, span);
                        if matches!(tname, "Objective" | "Constraint" | "Problem")
                            && name == "with_ad"
                        {
                            let param_name = if tname == "Problem" { "eval" } else { "func" };
                            let func_arg = args
                                .iter()
                                .find(|a| a.name.as_deref() == Some(param_name))
                                .or_else(|| args.first());
                            if let Some(a0) = func_arg {
                                match &a0.value.kind {
                                    ExprKind::Ident(fn_name) => {
                                        if self.lookup_var(fn_name).is_some() {
                                            self.diags.push(
                                                Diagnostic::error(format!(
                                                    "cannot differentiate local function value `{fn_name}`: `{qualified}` requires a statically known top-level SciScript function"
                                                ))
                                                .with_code("E0211")
                                                .with_label(a0.value.span, "expected a top-level function name"),
                                            );
                                        } else if self.extern_fns.contains_key(fn_name) {
                                            self.diags.push(
                                                Diagnostic::error(format!(
                                                    "cannot differentiate extern function `{fn_name}` in `{qualified}`"
                                                ))
                                                .with_code("E0211")
                                                .with_label(a0.value.span, "extern function has no analytical derivative"),
                                            );
                                        } else if let Some(finfo) = self.functions.get(fn_name) {
                                            if !finfo.generics.is_empty() {
                                                self.diags.push(
                                                    Diagnostic::error(format!(
                                                        "cannot differentiate generic function `{fn_name}` in `{qualified}`"
                                                    ))
                                                    .with_code("E0211")
                                                    .with_label(a0.value.span, "generic function cannot be differentiated directly"),
                                                );
                                            } else {
                                                self.ad_deriv_requests.push((fn_name.clone(), span));
                                            }
                                        }
                                    }
                                    _ => {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`{qualified}` requires the name of a top-level SciScript function"
                                            ))
                                            .with_code("E0211")
                                            .with_label(a0.value.span, "expected a top-level function name"),
                                        );
                                    }
                                }
                            }
                        }
                        return res;
                    }
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.diags.push(
                        Diagnostic::error(format!(
                            "type `{tname}` has no static method `{name}`"
                        ))
                        .with_code("E0207")
                        .with_label(*name_span, "unknown static method"),
                    );
                    return Ty::Error;
                }
            }
            // If struct has a callable field, invoke it
            if let Ty::Struct(ref sname) = receiver {
                if let Some(info) = self.structs.get(sname).cloned() {
                    if let Some(Ty::Fn {
                        params,
                        param_muts,
                        ret,
                    }) = info.fields.get(name)
                    {
                        if let Some(&fsym) = info.field_symbols.get(name) {
                            self.record_ref(fsym, *name_span);
                        }
                        let arg_tys: Vec<Ty> = args
                            .iter()
                            .enumerate()
                            .map(|(i, a)| self.check_expr_expected(&a.value, params.get(i)))
                            .collect();
                        if args.len() != params.len() {
                            self.arity_error(name, params.len(), args.len(), span);
                            return Ty::Error;
                        }
                        for (i, (expected, got)) in params.iter().zip(arg_tys.iter()).enumerate() {
                            self.expect_compatible(expected, got, args[i].value.span);
                            if param_muts.get(i).copied().unwrap_or(false) {
                                self.check_mut_arg(&args[i].value, &format!("arg{i}"), name);
                            }
                        }
                        return (**ret).clone();
                    }
                }
            }
            // Trait method call on a bounded generic type parameter (`T: Trait`)
            if let Ty::TypeParam(ref tp) = receiver {
                if let Some(bound_trait) = self.active_type_bounds.get(tp).cloned() {
                    if let Some(callable) = self
                        .traits
                        .get(&bound_trait)
                        .and_then(|t| t.methods.get(name))
                        .cloned()
                    {
                        if callable.is_static {
                            for a in args {
                                self.check_expr(&a.value);
                            }
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "trait method `{bound_trait}.{name}` is static and must be called as `{tp}.{name}(...)`"
                                ))
                                .with_code("E0207")
                                .with_label(*name_span, "static trait method"),
                            );
                            return Ty::Error;
                        }
                        if callable.self_is_mut {
                            self.check_mut_arg(target, "self", &format!("{bound_trait}.{name}"));
                        }
                        let subst_callable = Self::subst_self_in_callable(&callable, &receiver);
                        return self.check_callable_call(
                            &format!("{bound_trait}.{name}"),
                            &subst_callable,
                            args,
                            span,
                        );
                    }
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.diags.push(
                        Diagnostic::error(format!(
                            "trait `{bound_trait}` (bound on `{tp}`) has no method `{name}`"
                        ))
                        .with_code("E0207")
                        .with_label(*name_span, "unknown trait method"),
                    );
                    return Ty::Error;
                }
                for a in args {
                    self.check_expr(&a.value);
                }
                self.diags.push(
                    Diagnostic::error(format!(
                        "type parameter `{tp}` has no trait bound providing method `{name}`"
                    ))
                    .with_code("E0207")
                    .with_label(*name_span, "add a trait bound to `{tp}`"),
                );
                return Ty::Error;
            }
            // Check package-defined or user-defined `impl` methods on any named type (or primitive)
            let recv_type_name: Option<&str> = match &receiver {
                Ty::Handle(h) if !h.starts_with("mod:") && !h.starts_with("type:") => {
                    Some(h.as_str())
                }
                Ty::Struct(s) | Ty::Enum(s) => Some(s.as_str()),
                Ty::Float(_) => Some("float"),
                Ty::Int => Some("int"),
                Ty::Bool => Some("bool"),
                Ty::Str => Some("str"),
                _ => None,
            };
            if let Some(tname) = recv_type_name {
                let (origin_base, origin_args) = self.generic_origin_of(&receiver);
                let lookup_name = if self
                    .methods
                    .get(tname)
                    .is_some_and(|ms| ms.contains_key(name))
                {
                    tname
                } else if let Some(ref b) = origin_base {
                    b.as_str()
                } else {
                    tname
                };
                if let Some(mut callable) = self
                    .methods
                    .get(lookup_name)
                    .and_then(|ms| ms.get(name))
                    .cloned()
                {
                    if let Some(ref b) = origin_base {
                        if lookup_name == b.as_str() && !origin_args.is_empty() {
                            let impl_generics: Vec<GenericParam> = self
                                .structs
                                .get(b)
                                .map(|s| s.generics.clone())
                                .or_else(|| self.enums.get(b).map(|e| e.generics.clone()))
                                .unwrap_or_default();
                            let mut ty_env = IndexMap::new();
                            for (gp, arg) in impl_generics.iter().zip(origin_args.iter()) {
                                ty_env.insert(gp.name.clone(), arg.clone());
                            }
                            for p in &mut callable.params {
                                p.ty = self.subst_ty_inst(&p.ty, &ty_env);
                            }
                            callable.ret = self.subst_ty_inst(&callable.ret, &ty_env);
                            // Keep only method-own generics (not already-substituted impl generics).
                            callable.generics.retain(|g| !ty_env.contains_key(&g.name));
                        }
                    }
                    if callable.is_static {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.diags.push(
                            Diagnostic::error(format!(
                                "static method `{lookup_name}.{name}` must be called on type `{lookup_name}`, not on an instance"
                            ))
                            .with_code("E0207")
                            .with_label(*name_span, "static method"),
                        );
                        return Ty::Error;
                    }
                    let qualified = format!("{lookup_name}.{name}");
                    if let Some(msym) = callable.symbol_id {
                        self.record_ref(msym, *name_span);
                        if let Some(caller) = self.current_fn_sym {
                            self.calls.push(CallEdge {
                                caller,
                                callee: msym,
                                call_span: *name_span,
                            });
                        }
                    } else {
                        self.builtin_refs.push((*name_span, qualified.clone()));
                    }
                    if callable.self_is_mut {
                        self.check_mut_arg(target, "self", &qualified);
                    }
                    return self.check_callable_call(&qualified, &callable, args, span);
                }
            }
            return match (&receiver, name.as_str()) {
                (Ty::Vec(_, _) | Ty::Str | Ty::Bytes, "len") => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    if let Some(tkey) = builtins::builtin_type_key(&receiver) {
                        self.builtin_refs
                            .push((*name_span, format!("{tkey}.{name}")));
                    }
                    if !args.is_empty() {
                        self.arity_error("len", 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Int
                }
                (Ty::Vec(_, _) | Ty::Str | Ty::Bytes, "is_empty") => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    if let Some(tkey) = builtins::builtin_type_key(&receiver) {
                        self.builtin_refs
                            .push((*name_span, format!("{tkey}.{name}")));
                    }
                    if !args.is_empty() {
                        self.arity_error("is_empty", 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Vec(elem, dim), "push") => {
                    self.builtin_refs.push((*name_span, "Vec.push".into()));
                    self.check_mut_arg(target, "self", "Vec.push");
                    if *dim != ShapeDim::Dynamic {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot call `push` on fixed-length `Vec<{elem}, {dim}>`; annotate with dynamic shape `Vec<{elem}, ?>`"
                            ))
                            .with_code("E0306")
                            .with_label(*name_span, "requires dynamic-length `Vec<T, ?>`"),
                        );
                    }
                    if args.len() != 1 {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.arity_error("Vec.push", 1, args.len(), span);
                        return Ty::Error;
                    }
                    let vt = self.check_expr_expected(&args[0].value, Some(elem));
                    self.expect_compatible(elem, &vt, args[0].value.span);
                    Ty::Unit
                }
                (Ty::Vec(elem, dim), "pop") => {
                    self.builtin_refs.push((*name_span, "Vec.pop".into()));
                    self.check_mut_arg(target, "self", "Vec.pop");
                    if *dim != ShapeDim::Dynamic {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot call `pop` on fixed-length `Vec<{elem}, {dim}>`; annotate with dynamic shape `Vec<{elem}, ?>`"
                            ))
                            .with_code("E0306")
                            .with_label(*name_span, "requires dynamic-length `Vec<T, ?>`"),
                        );
                    }
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    if !args.is_empty() {
                        self.arity_error("Vec.pop", 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Option(elem.clone())
                }
                (Ty::Vec(elem, dim), "extend") => {
                    self.builtin_refs.push((*name_span, "Vec.extend".into()));
                    self.check_mut_arg(target, "self", "Vec.extend");
                    if *dim != ShapeDim::Dynamic {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot call `extend` on fixed-length `Vec<{elem}, {dim}>`; annotate with dynamic shape `Vec<{elem}, ?>`"
                            ))
                            .with_code("E0306")
                            .with_label(*name_span, "requires dynamic-length `Vec<T, ?>`"),
                        );
                    }
                    if args.len() != 1 {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.arity_error("Vec.extend", 1, args.len(), span);
                        return Ty::Error;
                    }
                    let expected_src = Ty::Vec(elem.clone(), ShapeDim::Dynamic);
                    let vt = self.check_expr_expected(&args[0].value, Some(&expected_src));
                    self.expect_compatible(&expected_src, &vt, args[0].value.span);
                    Ty::Unit
                }
                (Ty::Vec(elem, dim), "clear") => {
                    self.builtin_refs.push((*name_span, "Vec.clear".into()));
                    self.check_mut_arg(target, "self", "Vec.clear");
                    if *dim != ShapeDim::Dynamic {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot call `clear` on fixed-length `Vec<{elem}, {dim}>`; annotate with dynamic shape `Vec<{elem}, ?>`"
                            ))
                            .with_code("E0306")
                            .with_label(*name_span, "requires dynamic-length `Vec<T, ?>`"),
                        );
                    }
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    if !args.is_empty() {
                        self.arity_error("Vec.clear", 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Unit
                }
                (Ty::Vec(elem, dim), "insert") => {
                    self.builtin_refs.push((*name_span, "Vec.insert".into()));
                    self.check_mut_arg(target, "self", "Vec.insert");
                    if *dim != ShapeDim::Dynamic {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot call `insert` on fixed-length `Vec<{elem}, {dim}>`; annotate with dynamic shape `Vec<{elem}, ?>`"
                            ))
                            .with_code("E0306")
                            .with_label(*name_span, "requires dynamic-length `Vec<T, ?>`"),
                        );
                    }
                    if args.len() != 2 {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.arity_error("Vec.insert", 2, args.len(), span);
                        return Ty::Error;
                    }
                    let it = self.check_expr(&args[0].value);
                    self.expect_compatible(&Ty::Int, &it, args[0].value.span);
                    let vt = self.check_expr_expected(&args[1].value, Some(elem));
                    self.expect_compatible(elem, &vt, args[1].value.span);
                    Ty::Unit
                }
                (Ty::Vec(elem, dim), "remove") => {
                    self.builtin_refs.push((*name_span, "Vec.remove".into()));
                    self.check_mut_arg(target, "self", "Vec.remove");
                    if *dim != ShapeDim::Dynamic {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot call `remove` on fixed-length `Vec<{elem}, {dim}>`; annotate with dynamic shape `Vec<{elem}, ?>`"
                            ))
                            .with_code("E0306")
                            .with_label(*name_span, "requires dynamic-length `Vec<T, ?>`"),
                        );
                    }
                    if args.len() != 1 {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.arity_error("Vec.remove", 1, args.len(), span);
                        return Ty::Error;
                    }
                    let it = self.check_expr(&args[0].value);
                    self.expect_compatible(&Ty::Int, &it, args[0].value.span);
                    (**elem).clone()
                }
                (Ty::Vec(_, _), "reverse") => {
                    self.builtin_refs.push((*name_span, "Vec.reverse".into()));
                    self.check_mut_arg(target, "self", "Vec.reverse");
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    if !args.is_empty() {
                        self.arity_error("Vec.reverse", 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Unit
                }
                (Ty::Option(_), "is_some" | "is_none") => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.builtin_refs
                        .push((*name_span, format!("Option.{name}")));
                    if !args.is_empty() {
                        self.arity_error(name, 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Option(inner), "unwrap") => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.builtin_refs.push((*name_span, "Option.unwrap".into()));
                    if !args.is_empty() {
                        self.arity_error("Option.unwrap", 0, args.len(), span);
                        return Ty::Error;
                    }
                    (**inner).clone()
                }
                (Ty::Option(inner), "expect") => {
                    self.builtin_refs.push((*name_span, "Option.expect".into()));
                    if args.len() != 1 {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.arity_error("Option.expect", 1, args.len(), span);
                        return Ty::Error;
                    }
                    let mt = self.check_expr(&args[0].value);
                    self.expect_compatible(&Ty::Str, &mt, args[0].value.span);
                    (**inner).clone()
                }
                (Ty::Option(inner), "unwrap_or") => {
                    self.builtin_refs
                        .push((*name_span, "Option.unwrap_or".into()));
                    if args.len() != 1 {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.arity_error("Option.unwrap_or", 1, args.len(), span);
                        return Ty::Error;
                    }
                    let dt = self.check_expr_expected(
                        &args[0].value,
                        if **inner != Ty::Never { Some(inner) } else { None },
                    );
                    if **inner == Ty::Never {
                        dt
                    } else {
                        self.expect_compatible(inner, &dt, args[0].value.span);
                        (**inner).clone()
                    }
                }
                (Ty::Result(_, _), "is_ok" | "is_err") => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.builtin_refs
                        .push((*name_span, format!("Result.{name}")));
                    if !args.is_empty() {
                        self.arity_error(name, 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Bool
                }
                (Ty::Result(ok, _), "unwrap") => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.builtin_refs.push((*name_span, "Result.unwrap".into()));
                    if !args.is_empty() {
                        self.arity_error("Result.unwrap", 0, args.len(), span);
                        return Ty::Error;
                    }
                    (**ok).clone()
                }
                (Ty::Result(ok, _), "expect") => {
                    self.builtin_refs.push((*name_span, "Result.expect".into()));
                    if args.len() != 1 {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.arity_error("Result.expect", 1, args.len(), span);
                        return Ty::Error;
                    }
                    let mt = self.check_expr(&args[0].value);
                    self.expect_compatible(&Ty::Str, &mt, args[0].value.span);
                    (**ok).clone()
                }
                (Ty::Result(ok, _), "unwrap_or") => {
                    self.builtin_refs
                        .push((*name_span, "Result.unwrap_or".into()));
                    if args.len() != 1 {
                        for a in args {
                            self.check_expr(&a.value);
                        }
                        self.arity_error("Result.unwrap_or", 1, args.len(), span);
                        return Ty::Error;
                    }
                    let dt = self.check_expr_expected(
                        &args[0].value,
                        if **ok != Ty::Never { Some(ok) } else { None },
                    );
                    if **ok == Ty::Never {
                        dt
                    } else {
                        self.expect_compatible(ok, &dt, args[0].value.span);
                        (**ok).clone()
                    }
                }
                (Ty::Result(_, err), "unwrap_err") => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.builtin_refs
                        .push((*name_span, "Result.unwrap_err".into()));
                    if !args.is_empty() {
                        self.arity_error("Result.unwrap_err", 0, args.len(), span);
                        return Ty::Error;
                    }
                    (**err).clone()
                }
                (Ty::Mat(_, _, _), "shape") => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.builtin_refs.push((*name_span, "Mat.shape".into()));
                    if !args.is_empty() {
                        self.arity_error("shape", 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Tuple(vec![Ty::Int, Ty::Int])
                }
                (other, _) => {
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    self.diags.push(
                        Diagnostic::error(format!("no method `{name}` on type `{other}`"))
                            .with_code("E0207")
                            .with_label(*name_span, "unknown method"),
                    );
                    Ty::Error
                }
            };
        }

        let callee_ty = self.check_expr(callee);
        if let Ty::Fn {
            params,
            param_muts,
            ret,
        } = callee_ty
        {
            let arg_tys: Vec<Ty> = args
                .iter()
                .enumerate()
                .map(|(i, a)| self.check_expr_expected(&a.value, params.get(i)))
                .collect();
            if args.len() != params.len() {
                self.arity_error("closure", params.len(), args.len(), span);
                return Ty::Error;
            }
            for (i, (expected, got)) in params.iter().zip(arg_tys.iter()).enumerate() {
                self.expect_compatible(expected, got, args[i].value.span);
                if param_muts.get(i).copied().unwrap_or(false) {
                    self.check_mut_arg(&args[i].value, &format!("arg{i}"), "closure");
                }
            }
            return *ret;
        }

        for a in args {
            self.check_expr(&a.value);
        }

        if callee_ty != Ty::Error {
            self.diags.push(
                Diagnostic::error(format!("cannot call value of type `{callee_ty}`"))
                    .with_code("E0204")
                    .with_label(callee.span, "not callable"),
            );
            return Ty::Error;
        }

        Ty::Error
    }

    fn check_trait_bounds(
        &mut self,
        generics: &[GenericParam],
        ty_env: &IndexMap<String, Ty>,
        call_name: &str,
        span: Span,
    ) {
        for g in generics {
            if g.kind == GenericParamKind::Type {
                if let Some(bound) = &g.bound {
                    let canonical_bound = self
                        .visible_traits
                        .get(bound)
                        .cloned()
                        .unwrap_or_else(|| bound.clone());
                    if let Some(concrete) = ty_env.get(&g.name) {
                        if *concrete != Ty::Error {
                            let satisfies = match concrete {
                                Ty::TypeParam(tp2) => {
                                    self.active_type_bounds.get(tp2).map(|b| b.as_str())
                                        == Some(canonical_bound.as_str())
                                }
                                other => Self::ty_impl_key(other).is_some_and(|k| {
                                    self.trait_impls
                                        .contains(&(canonical_bound.clone(), k.clone()))
                                        || split_generic_name(&k).is_some_and(|(base, _)| {
                                            self.trait_impls.contains(&(
                                                canonical_bound.clone(),
                                                base.to_string(),
                                            ))
                                        })
                                }),
                            };
                            if !satisfies {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "type `{concrete}` does not implement trait `{bound}` required by `{call_name}`"
                                    ))
                                    .with_code("E0216")
                                    .with_label(
                                        span,
                                        format!("`{bound}` is not implemented for `{concrete}`"),
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn check_callable_call(
        &mut self,
        call_name: &str,
        callable: &CallableInfo,
        args: &[CallArg],
        span: Span,
    ) -> Ty {
        // Map each argument (positional or named) to its parameter slot and check with expected type.
        let mut matched: Vec<(usize, usize)> = Vec::new();
        let mut arg_tys: Vec<Ty> = Vec::with_capacity(args.len());
        let min_args = callable.required_params;
        let max_args = callable.params.len();
        let arity_ok = args.len() >= min_args && args.len() <= max_args;

        for (arg_idx, arg) in args.iter().enumerate() {
            let param_idx = if let Some(aname) = arg.name.as_deref() {
                callable.params.iter().position(|p| p.name == aname)
            } else if arg_idx < callable.params.len() {
                Some(arg_idx)
            } else {
                None
            };
            let exp_ty = param_idx.map(|pi| &callable.params[pi].ty);
            let aty = self.check_expr_expected(&arg.value, exp_ty);
            arg_tys.push(aty);
            if let Some(pi) = param_idx {
                matched.push((pi, arg_idx));
            } else if arity_ok {
                if let Some(aname) = arg.name.as_deref() {
                    let valid: Vec<&str> =
                        callable.params.iter().map(|p| p.name.as_str()).collect();
                    self.diags.push(
                        Diagnostic::error(format!(
                            "unknown named argument `{aname}` in call to `{call_name}`"
                        ))
                        .with_code("E0209")
                        .with_label(
                            arg.value.span,
                            if valid.is_empty() {
                                "takes no arguments".to_string()
                            } else {
                                format!("expected one of: {}", valid.join(", "))
                            },
                        ),
                    );
                }
            }
        }

        if !arity_ok {
            if min_args == max_args {
                self.arity_error(call_name, min_args, args.len(), span);
            } else if args.len() < min_args {
                self.diags.push(
                    Diagnostic::error(format!(
                        "`{call_name}` expects {min_args} argument(s) (up to {max_args}), found {}",
                        args.len()
                    ))
                    .with_code("E0209")
                    .with_label(span, "too few arguments"),
                );
            } else {
                self.diags.push(
                    Diagnostic::error(format!(
                        "`{call_name}` expects at most {max_args} argument(s), found {}",
                        args.len()
                    ))
                    .with_code("E0209")
                    .with_label(span, "too many arguments"),
                );
            }
            return callable.ret.clone();
        }

        // Unify generic const-int, dimension, and type parameters from arguments.
        let mut const_env: IndexMap<String, ShapeDim> = IndexMap::new();
        let mut dim_env: IndexMap<String, Dimension> = IndexMap::new();
        let mut ty_env: IndexMap<String, Ty> = IndexMap::new();
        if !callable.generics.is_empty() {
            for &(param_idx, arg_idx) in &matched {
                if let Some(pinfo) = callable.params.get(param_idx) {
                    Self::unify_ty(
                        &pinfo.ty,
                        &arg_tys[arg_idx],
                        &mut const_env,
                        &mut dim_env,
                        &mut ty_env,
                    );
                }
            }
        }

        self.check_trait_bounds(&callable.generics, &ty_env, call_name, span);

        // Check argument compatibility against substituted parameter types.
        for &(param_idx, arg_idx) in &matched {
            if let Some(pinfo) = callable.params.get(param_idx) {
                let expected = if callable.generics.is_empty() {
                    pinfo.ty.clone()
                } else {
                    Self::subst_ty(&pinfo.ty, &const_env, &dim_env, &ty_env)
                };
                self.expect_compatible(&expected, &arg_tys[arg_idx], args[arg_idx].value.span);
                if pinfo.is_mut {
                    self.check_mut_arg(&args[arg_idx].value, &pinfo.name, call_name);
                }
            }
        }

        if callable.generics.is_empty() {
            callable.ret.clone()
        } else {
            let raw = Self::subst_ty(&callable.ret, &const_env, &dim_env, &ty_env);
            self.ensure_generic_instantiated(&raw, span)
        }
    }

    fn check_mut_arg(&mut self, arg_expr: &Expr, param_name: &str, call_name: &str) {
        if let Some((root_name, root_span)) = root_lvalue_ident(arg_expr) {
            if let Some(binding) = self.lookup_var(&root_name) {
                if !binding.mutable {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "cannot pass immutable variable `{root_name}` to `mut` parameter `{param_name}` of `{call_name}`"
                        ))
                        .with_code("E0206")
                        .with_label(
                            arg_expr.span,
                            format!("`{root_name}` was declared with `let`; use `var` or mark the parameter `mut`"),
                        ),
                    );
                } else {
                    self.mark_ref_write(root_span);
                }
            } else if self.consts.contains_key(&root_name) {
                self.diags.push(
                    Diagnostic::error(format!(
                        "cannot pass constant `{root_name}` to `mut` parameter `{param_name}` of `{call_name}`"
                    ))
                    .with_code("E0206")
                    .with_label(arg_expr.span, "declared with `const`"),
                );
            }
        }
    }

    fn check_not_immutable_ref_alias(&mut self, value_expr: &Expr, target_name: &str) {
        if let Some((root_name, _)) = root_lvalue_ident(value_expr) {
            if let Some(binding) = self.lookup_var(&root_name) {
                if !binding.mutable {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "cannot bind mutable `{target_name}` to immutable reference `{root_name}`"
                        ))
                        .with_code("E0206")
                        .with_label(
                            value_expr.span,
                            format!(
                                "`{root_name}` is immutable; use `copy({root_name})` or declare `{root_name}` with `var`"
                            ),
                        ),
                    );
                }
            } else if self.consts.contains_key(&root_name) {
                self.diags.push(
                    Diagnostic::error(format!(
                        "cannot bind mutable `{target_name}` to constant reference `{root_name}`"
                    ))
                    .with_code("E0206")
                    .with_label(
                        value_expr.span,
                        format!("use `copy({root_name})` to create a mutable copy"),
                    ),
                );
            }
        }
    }

    fn const_size_dim(&mut self, fn_name: &str, expr: &Expr) -> ShapeDim {
        if let Some(k) = self.eval_const_int(expr) {
            if k < 0 {
                self.diags.push(
                    Diagnostic::error(format!("`{fn_name}` dimension cannot be negative: `{k}`"))
                        .with_code("E0301")
                        .with_label(expr.span, "expected non-negative integer"),
                );
                ShapeDim::Dynamic
            } else {
                ShapeDim::Const(k as usize)
            }
        } else {
            ShapeDim::Dynamic
        }
    }

    fn check_index_bounds(
        &mut self,
        dim: ShapeDim,
        idx_arg: &IndexArg,
        idx_ty: Option<&Ty>,
        axis_label: &str,
        fallback_span: Span,
    ) {
        let ShapeDim::Const(len) = dim else {
            return;
        };
        let len_i64 = len as i64;
        match idx_arg {
            IndexArg::Expr(e) => {
                if let Some(Ty::Vec(inner, mask_len)) = idx_ty {
                    if **inner == Ty::Bool {
                        if let ShapeDim::Const(ml) = *mask_len {
                            if ml != len {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "boolean mask length `{ml}` does not match {axis_label} length `{len}`"
                                    ))
                                    .with_code("E0306")
                                    .with_label(e.span, format!("expected mask of length `{len}`")),
                                );
                            }
                        }
                        return;
                    }
                    if **inner == Ty::Int {
                        return;
                    }
                }
                if let Some(k) = self.eval_const_int(e) {
                    if len == 0 || k < -len_i64 || k >= len_i64 {
                        let range_hint = if len == 0 {
                            "container is empty (length 0)".to_string()
                        } else {
                            format!("valid indices are `-{len}..{len}`")
                        };
                        self.diags.push(
                            Diagnostic::error(format!(
                                "index `{k}` is out of bounds for {axis_label} of length `{len}`"
                            ))
                            .with_code("E0307")
                            .with_label(e.span, range_hint),
                        );
                    }
                }
            }
            IndexArg::Range {
                start,
                end,
                inclusive,
            } => {
                let s_val = start.as_ref().and_then(|s| self.eval_const_int(s));
                let e_val = end.as_ref().and_then(|e| self.eval_const_int(e));
                if let (Some(s_expr), Some(s)) = (start.as_ref(), s_val) {
                    if s < -len_i64 || s > len_i64 {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "slice start `{s}` is out of bounds for {axis_label} of length `{len}`"
                            ))
                            .with_code("E0307")
                            .with_label(s_expr.span, format!("valid range is `-{len}..={len}`")),
                        );
                    }
                }
                if let (Some(e_expr), Some(ev)) = (end.as_ref(), e_val) {
                    let out = if *inclusive {
                        len == 0 || ev < -len_i64 || ev >= len_i64
                    } else {
                        ev < -len_i64 || ev > len_i64
                    };
                    if out {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "slice end `{ev}` is out of bounds for {axis_label} of length `{len}`"
                            ))
                            .with_code("E0307")
                            .with_label(e_expr.span, format!("out of bounds for length `{len}`")),
                        );
                    }
                }
                if let (Some(s), Some(ev)) = (s_val, e_val) {
                    let rs = if s < 0 { len_i64 + s } else { s };
                    let re = if ev < 0 { len_i64 + ev } else { ev };
                    if rs > re {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "slice start `{s}` exceeds slice end `{ev}`"
                            ))
                            .with_code("E0307")
                            .with_label(fallback_span, "inverted slice bounds"),
                        );
                    }
                }
            }
            IndexArg::FullRange => {}
        }
    }

    fn join_types(&mut self, a: &Ty, b: &Ty, span: Span) -> Ty {
        self.join_types_inner(a, b, span, true)
    }

    fn join_types_inner(
        &mut self,
        a: &Ty,
        b: &Ty,
        span: Span,
        allow_scalar_widen: bool,
    ) -> Ty {
        if *a == Ty::Error || *b == Ty::Error {
            return Ty::Error;
        }
        if *a == Ty::Never {
            return b.clone();
        }
        if *b == Ty::Never {
            return a.clone();
        }
        match (a, b) {
            (Ty::Option(e1), Ty::Option(e2)) => {
                let e = self.join_types_inner(e1, e2, span, allow_scalar_widen);
                if e == Ty::Error {
                    return Ty::Error;
                }
                Ty::Option(Box::new(e))
            }
            (Ty::Result(ok1, err1), Ty::Result(ok2, err2)) => {
                let ok = self.join_types_inner(ok1, ok2, span, allow_scalar_widen);
                let err = self.join_types_inner(err1, err2, span, allow_scalar_widen);
                if ok == Ty::Error || err == Ty::Error {
                    return Ty::Error;
                }
                Ty::Result(Box::new(ok), Box::new(err))
            }
            (Ty::Int, Ty::Float(d)) | (Ty::Float(d), Ty::Int) if allow_scalar_widen => {
                if d.is_dimensionless() {
                    Ty::float_dimless()
                } else {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "mismatched physical units: cannot unify `{a}` and `{b}`"
                        ))
                        .with_code("E0201")
                        .with_label(span, format!("incompatible types `{a}` and `{b}`")),
                    );
                    Ty::Error
                }
            }
            (Ty::Int, Ty::Complex(d)) | (Ty::Complex(d), Ty::Int) if allow_scalar_widen => {
                if d.is_dimensionless() {
                    Ty::complex_dimless()
                } else {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "mismatched physical units: cannot unify `{a}` and `{b}`"
                        ))
                        .with_code("E0201")
                        .with_label(span, format!("incompatible types `{a}` and `{b}`")),
                    );
                    Ty::Error
                }
            }
            (Ty::Float(d1), Ty::Complex(d2)) | (Ty::Complex(d2), Ty::Float(d1))
                if allow_scalar_widen =>
            {
                if d1 == d2 {
                    Ty::Complex(*d1)
                } else {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "mismatched physical units: cannot unify `{a}` and `{b}`"
                        ))
                        .with_code("E0201")
                        .with_label(span, format!("incompatible types `{a}` and `{b}`")),
                    );
                    Ty::Error
                }
            }
            (Ty::Vec(e1, n1), Ty::Vec(e2, n2)) => {
                if !n1.compatible(*n2) {
                    self.shape_mismatch_error(a, b, span);
                    return Ty::Error;
                }
                let e = self.join_types_inner(e1, e2, span, false);
                if e == Ty::Error {
                    return Ty::Error;
                }
                Ty::Vec(Box::new(e), n1.join(*n2))
            }
            (Ty::Mat(e1, r1, c1), Ty::Mat(e2, r2, c2)) => {
                if !r1.compatible(*r2) || !c1.compatible(*c2) {
                    self.shape_mismatch_error(a, b, span);
                    return Ty::Error;
                }
                let e = self.join_types_inner(e1, e2, span, false);
                if e == Ty::Error {
                    return Ty::Error;
                }
                Ty::Mat(Box::new(e), r1.join(*r2), c1.join(*c2))
            }
            (Ty::Tuple(ts1), Ty::Tuple(ts2)) if ts1.len() == ts2.len() => {
                let mut out = Vec::with_capacity(ts1.len());
                for (x, y) in ts1.iter().zip(ts2.iter()) {
                    out.push(self.join_types_inner(x, y, span, false));
                }
                Ty::Tuple(out)
            }
            _ => {
                self.expect_compatible_inner(a, b, span, allow_scalar_widen);
                a.clone()
            }
        }
    }

    fn unify_shape(
        param: ShapeDim,
        arg: ShapeDim,
        const_env: &mut IndexMap<String, ShapeDim>,
    ) {
        if let ShapeDim::Param(p) = param {
            let key = p.as_str().to_string();
            if !const_env.contains_key(&key) {
                const_env.insert(key, arg);
            }
        }
    }

    fn unify_ty(
        param: &Ty,
        arg: &Ty,
        const_env: &mut IndexMap<String, ShapeDim>,
        dim_env: &mut IndexMap<String, Dimension>,
        ty_env: &mut IndexMap<String, Ty>,
    ) {
        if *arg == Ty::Error {
            return;
        }
        match (param, arg) {
            (Ty::TypeParam(name), concrete) => {
                ty_env.entry(name.clone()).or_insert_with(|| concrete.clone());
            }
            (Ty::DimFloat(name), Ty::Float(d)) => {
                dim_env.entry(name.clone()).or_insert(*d);
            }
            (Ty::DimFloat(name), Ty::Int) => {
                dim_env
                    .entry(name.clone())
                    .or_insert(Dimension::DIMENSIONLESS);
            }
            (Ty::Vec(pe, pn), Ty::Vec(ae, an)) => {
                Self::unify_shape(*pn, *an, const_env);
                Self::unify_ty(pe, ae, const_env, dim_env, ty_env);
            }
            (Ty::Mat(pe, pr, pc), Ty::Mat(ae, ar, ac)) => {
                Self::unify_shape(*pr, *ar, const_env);
                Self::unify_shape(*pc, *ac, const_env);
                Self::unify_ty(pe, ae, const_env, dim_env, ty_env);
            }
            (Ty::Tuple(ps), Ty::Tuple(as_)) if ps.len() == as_.len() => {
                for (p, a) in ps.iter().zip(as_.iter()) {
                    Self::unify_ty(p, a, const_env, dim_env, ty_env);
                }
            }
            (Ty::Option(p), Ty::Option(a)) => {
                Self::unify_ty(p, a, const_env, dim_env, ty_env);
            }
            (Ty::Result(po, pe), Ty::Result(ao, ae)) => {
                Self::unify_ty(po, ao, const_env, dim_env, ty_env);
                Self::unify_ty(pe, ae, const_env, dim_env, ty_env);
            }
            (
                Ty::Fn {
                    params: pp,
                    ret: pr,
                    ..
                },
                Ty::Fn {
                    params: ap,
                    ret: ar,
                    ..
                },
            ) if pp.len() == ap.len() => {
                for (p, a) in pp.iter().zip(ap.iter()) {
                    Self::unify_ty(p, a, const_env, dim_env, ty_env);
                }
                Self::unify_ty(pr, ar, const_env, dim_env, ty_env);
            }
            (Ty::Struct(ps), Ty::Struct(as_)) | (Ty::Enum(ps), Ty::Enum(as_)) if ps != as_ => {
                if let (Some((pb, pargs)), Some((ab, aargs))) =
                    (split_generic_name(ps), split_generic_name(as_))
                {
                    if pb == ab && pargs.len() == aargs.len() {
                        for (pa, aa) in pargs.iter().zip(aargs.iter()) {
                            let pt = parse_simple_ty_name(pa, true);
                            let at = parse_simple_ty_name(aa, false);
                            Self::unify_ty(&pt, &at, const_env, dim_env, ty_env);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn subst_shape(s: ShapeDim, const_env: &IndexMap<String, ShapeDim>) -> ShapeDim {
        match s {
            ShapeDim::Param(p) => const_env.get(p.as_str()).copied().unwrap_or(s),
            other => other,
        }
    }

    fn subst_ty(
        ty: &Ty,
        const_env: &IndexMap<String, ShapeDim>,
        dim_env: &IndexMap<String, Dimension>,
        ty_env: &IndexMap<String, Ty>,
    ) -> Ty {
        match ty {
            Ty::TypeParam(name) => ty_env.get(name).cloned().unwrap_or_else(|| ty.clone()),
            Ty::DimFloat(name) => dim_env
                .get(name)
                .copied()
                .map(Ty::Float)
                .unwrap_or_else(Ty::float_dimless),
            Ty::Vec(e, n) => Ty::Vec(
                Box::new(Self::subst_ty(e, const_env, dim_env, ty_env)),
                Self::subst_shape(*n, const_env),
            ),
            Ty::Mat(e, r, c) => Ty::Mat(
                Box::new(Self::subst_ty(e, const_env, dim_env, ty_env)),
                Self::subst_shape(*r, const_env),
                Self::subst_shape(*c, const_env),
            ),
            Ty::Tuple(ts) => Ty::Tuple(
                ts.iter()
                    .map(|t| Self::subst_ty(t, const_env, dim_env, ty_env))
                    .collect(),
            ),
            Ty::Option(inner) => {
                Ty::Option(Box::new(Self::subst_ty(inner, const_env, dim_env, ty_env)))
            }
            Ty::Result(ok, err) => Ty::Result(
                Box::new(Self::subst_ty(ok, const_env, dim_env, ty_env)),
                Box::new(Self::subst_ty(err, const_env, dim_env, ty_env)),
            ),
            Ty::Fn {
                params,
                param_muts,
                ret,
            } => Ty::Fn {
                params: params
                    .iter()
                    .map(|t| Self::subst_ty(t, const_env, dim_env, ty_env))
                    .collect(),
                param_muts: param_muts.clone(),
                ret: Box::new(Self::subst_ty(ret, const_env, dim_env, ty_env)),
            },
            Ty::Struct(name) => {
                if let Some((base, args)) = split_generic_name(name) {
                    let mut changed = false;
                    let new_args: Vec<String> = args
                        .iter()
                        .map(|a| {
                            if let Some(sub) = ty_env.get(*a) {
                                changed = true;
                                sub.to_string()
                            } else {
                                let at = parse_simple_ty_name(a, true);
                                let sat = Self::subst_ty(&at, const_env, dim_env, ty_env);
                                let s = sat.to_string();
                                if s != *a {
                                    changed = true;
                                }
                                s
                            }
                        })
                        .collect();
                    if changed {
                        return Ty::Struct(format!("{base}<{}>", new_args.join(", ")));
                    }
                }
                ty.clone()
            }
            Ty::Enum(name) => {
                if let Some((base, args)) = split_generic_name(name) {
                    let mut changed = false;
                    let new_args: Vec<String> = args
                        .iter()
                        .map(|a| {
                            if let Some(sub) = ty_env.get(*a) {
                                changed = true;
                                sub.to_string()
                            } else {
                                let at = parse_simple_ty_name(a, true);
                                let sat = Self::subst_ty(&at, const_env, dim_env, ty_env);
                                let s = sat.to_string();
                                if s != *a {
                                    changed = true;
                                }
                                s
                            }
                        })
                        .collect();
                    if changed {
                        return Ty::Enum(format!("{base}<{}>", new_args.join(", ")));
                    }
                }
                ty.clone()
            }
            other => other.clone(),
        }
    }

    fn expect_compatible(&mut self, expected: &Ty, got: &Ty, span: Span) {
        self.expect_compatible_inner(expected, got, span, true);
    }

    fn expect_compatible_inner(
        &mut self,
        expected: &Ty,
        got: &Ty,
        span: Span,
        allow_scalar_widen: bool,
    ) {
        if *expected == Ty::Error || *got == Ty::Error || *got == Ty::Never {
            return;
        }
        match (expected, got) {
            (Ty::TypeParam(_), _) | (_, Ty::TypeParam(_)) => {}
            (Ty::Option(e1), Ty::Option(e2)) => {
                self.expect_compatible_inner(e1, e2, span, allow_scalar_widen);
            }
            (Ty::Result(ok1, err1), Ty::Result(ok2, err2)) => {
                self.expect_compatible_inner(ok1, ok2, span, allow_scalar_widen);
                self.expect_compatible_inner(err1, err2, span, allow_scalar_widen);
            }
            (Ty::DimFloat(_), Ty::Float(_)) | (Ty::Float(_), Ty::DimFloat(_)) => {}
            (Ty::DimFloat(_), Ty::Int) if allow_scalar_widen => {}
            (Ty::Float(d), Ty::Int) if allow_scalar_widen => {
                if !d.is_dimensionless() {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "mismatched physical units: expected `{expected}`, found `{got}`"
                        ))
                        .with_code("E0201")
                        .with_label(span, format!("expected `{expected}`, found `{got}`")),
                    );
                }
            }
            (Ty::Complex(d), Ty::Int) if allow_scalar_widen => {
                if !d.is_dimensionless() {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "mismatched physical units: expected `{expected}`, found `{got}`"
                        ))
                        .with_code("E0201")
                        .with_label(span, format!("expected `{expected}`, found `{got}`")),
                    );
                }
            }
            (Ty::Float(d1), Ty::Float(d2)) if d1 != d2 => {
                self.diags.push(
                    Diagnostic::error(format!(
                        "mismatched physical units: expected `{expected}`, found `{got}`"
                    ))
                    .with_code("E0201")
                    .with_label(span, format!("expected `{expected}`, found `{got}`")),
                );
            }
            (Ty::Vec(e1, n1), Ty::Vec(e2, n2)) => {
                if !n1.accepts(*n2) {
                    if matches!((*n1, *n2), (ShapeDim::Const(_), ShapeDim::Dynamic)) {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "shape mismatch: cannot pass dynamic-length `{got}` where fixed-length `{expected}` is expected"
                            ))
                            .with_code("E0306")
                            .with_label(
                                span,
                                format!("expected fixed length `{n1}`, found dynamic `?`"),
                            ),
                        );
                    } else {
                        self.shape_mismatch_error(expected, got, span);
                    }
                }
                self.expect_compatible_inner(e1, e2, span, false);
            }
            (Ty::Mat(e1, r1, c1), Ty::Mat(e2, r2, c2)) => {
                if !r1.accepts(*r2) || !c1.accepts(*c2) {
                    if matches!((*r1, *r2), (ShapeDim::Const(_), ShapeDim::Dynamic))
                        || matches!((*c1, *c2), (ShapeDim::Const(_), ShapeDim::Dynamic))
                    {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "shape mismatch: cannot pass dynamic-shaped `{got}` where fixed-shaped `{expected}` is expected"
                            ))
                            .with_code("E0306")
                            .with_label(
                                span,
                                format!("expected `{expected}`, found `{got}`"),
                            ),
                        );
                    } else {
                        self.shape_mismatch_error(expected, got, span);
                    }
                }
                self.expect_compatible_inner(e1, e2, span, false);
            }
            (Ty::Tuple(ts1), Ty::Tuple(ts2)) if ts1.len() == ts2.len() => {
                let before = self.diags.items().len();
                for (a, b) in ts1.iter().zip(ts2.iter()) {
                    self.expect_compatible_inner(a, b, span, false);
                }
                if self.diags.items().len() > before {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "type mismatch: expected `{expected}`, found `{got}`"
                        ))
                        .with_code("E0204")
                        .with_label(span, format!("expected `{expected}`, found `{got}`")),
                    );
                }
            }
            (
                Ty::Fn {
                    params: p1,
                    param_muts: m1,
                    ret: r1,
                },
                Ty::Fn {
                    params: p2,
                    param_muts: m2,
                    ret: r2,
                },
            ) if p1.len() == p2.len() => {
                for (i, (a, b)) in p1.iter().zip(p2.iter()).enumerate() {
                    self.expect_compatible_inner(a, b, span, false);
                    let exp_m = m1.get(i).copied().unwrap_or(false);
                    let got_m = m2.get(i).copied().unwrap_or(false);
                    if !exp_m && got_m {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "cannot pass function requiring `mut` parameter where immutable parameter is expected (`{got}` vs `{expected}`)"
                            ))
                            .with_code("E0206")
                            .with_label(span, "incompatible parameter mutability"),
                        );
                    }
                }
                self.expect_compatible_inner(r1, r2, span, false);
            }
            (Ty::Complex(d1), Ty::Float(d2)) if d1 == d2 => {}
            (a, b) if a == b => {}
            (Ty::Handle(a), Ty::Handle(b)) if a == b => {}
            _ => {
                self.diags.push(
                    Diagnostic::error(format!(
                        "type mismatch: expected `{expected}`, found `{got}`"
                    ))
                    .with_code("E0204")
                    .with_label(span, format!("expected `{expected}`, found `{got}`")),
                );
            }
        }
    }

    fn binary_type_error(&mut self, op: BinaryOp, lt: &Ty, rt: &Ty, span: Span) {
        let sym = match op {
            BinaryOp::Add => "+",
            BinaryOp::Sub => "-",
            BinaryOp::Mul => "*",
            BinaryOp::Div => "/",
            BinaryOp::Rem => "%",
            BinaryOp::Pow => "^",
            BinaryOp::DotAdd => ".+",
            BinaryOp::DotSub => ".-",
            BinaryOp::DotMul => ".*",
            BinaryOp::DotDiv => "./",
            BinaryOp::DotPow => ".^",
            BinaryOp::Eq => "==",
            BinaryOp::Ne => "!=",
            BinaryOp::Lt => "<",
            BinaryOp::Le => "<=",
            BinaryOp::Gt => ">",
            BinaryOp::Ge => ">=",
            BinaryOp::And => "&&",
            BinaryOp::Or => "||",
            _ => "operator",
        };
        self.diags.push(
            Diagnostic::error(format!("cannot apply `{sym}` to `{lt}` and `{rt}`"))
                .with_code("E0204")
                .with_label(span, format!("incompatible types `{lt}` and `{rt}`")),
        );
    }

    fn arity_error(&mut self, name: &str, expected: usize, got: usize, span: Span) {
        self.diags.push(
            Diagnostic::error(format!(
                "`{name}` expects {expected} argument(s), found {got}"
            ))
            .with_code("E0209")
            .with_label(span, format!("expected {expected} argument(s)")),
        );
    }

    fn unit_mismatch_error(&mut self, d1: Dimension, d2: Dimension, op: &str, span: Span) {
        self.diags.push(
            Diagnostic::error(format!("incompatible physical dimensions in {op}"))
                .with_code("E0201")
                .with_label(
                    span,
                    format!("cannot combine `float[{d1}]` and `float[{d2}]`"),
                )
                .with_help("physical quantities must have identical dimensions for this operation"),
        );
    }

    fn shape_mismatch_error(&mut self, expected: &Ty, got: &Ty, span: Span) {
        self.diags.push(
            Diagnostic::error(format!(
                "incompatible tensor shapes: `{expected}` vs `{got}`"
            ))
            .with_code("E0304")
            .with_label(span, "shape mismatch"),
        );
    }

    // ------------------------------------------------------------------------
    // Pass 4: Compile-Time Analytical Differentiability Validation (`ad.deriv`)
    // ------------------------------------------------------------------------

    fn validate_ad_requests(&mut self, prog: &Program) {
        let requests = std::mem::take(&mut self.ad_deriv_requests);
        if requests.is_empty() {
            return;
        }
        let mut fn_decls: IndexMap<&str, &FnDecl> = IndexMap::new();
        for item in &prog.items {
            if let ItemKind::Fn(f) = &item.kind {
                fn_decls.insert(f.name.as_str(), f);
            }
        }
        let mut checked = std::collections::HashSet::new();
        for (fn_name, deriv_span) in requests {
            if !checked.insert(fn_name.clone()) {
                continue;
            }
            if let Some(&f) = fn_decls.get(fn_name.as_str()) {
                let mut active = std::collections::HashSet::new();
                if let Some(p0) = f.params.first() {
                    active.insert(p0.name.clone());
                }
                let mut reported = std::collections::HashSet::new();
                self.check_ad_block(&f.body, &f.name, deriv_span, &mut active, &mut reported);
            }
        }
    }

    fn emit_ad_error(
        &mut self,
        span: Span,
        deriv_span: Span,
        msg: String,
        label: impl Into<String>,
        reported: &mut std::collections::HashSet<(u32, u32)>,
    ) {
        if reported.insert((span.start, span.end)) {
            self.diags.push(
                Diagnostic::error(msg)
                    .with_code("E0211")
                    .with_label(span, label)
                    .with_secondary(deriv_span, "differentiated here via `ad.deriv`"),
            );
        }
    }

    fn check_ad_block(
        &mut self,
        blk: &Block,
        fn_name: &str,
        deriv_span: Span,
        active: &mut std::collections::HashSet<String>,
        reported: &mut std::collections::HashSet<(u32, u32)>,
    ) -> bool {
        let mut shadowed: Vec<(String, bool)> = Vec::new();
        for stmt in &blk.stmts {
            match &stmt.kind {
                StmtKind::Let { pat, value, .. } => {
                    let v_act = self.check_ad_expr(value, fn_name, deriv_span, active, reported);
                    bind_ad_pattern(pat, v_act, active, &mut shadowed);
                }
                StmtKind::Var { name, value, .. } => {
                    let v_act = self.check_ad_expr(value, fn_name, deriv_span, active, reported);
                    let was_active = active.contains(name);
                    shadowed.push((name.clone(), was_active));
                    if v_act {
                        active.insert(name.clone());
                    } else {
                        active.remove(name);
                    }
                }
                StmtKind::Return(Some(e)) => {
                    self.check_ad_expr(e, fn_name, deriv_span, active, reported);
                }
                StmtKind::Return(None) | StmtKind::Break | StmtKind::Continue => {}
                StmtKind::Assert { cond, message } => {
                    self.check_ad_expr(cond, fn_name, deriv_span, active, reported);
                    if let Some(m) = message {
                        self.check_ad_expr(m, fn_name, deriv_span, active, reported);
                    }
                }
                StmtKind::For { pat, iter, body, .. } => {
                    let iter_act = self.check_ad_expr(iter, fn_name, deriv_span, active, reported);
                    let mut loop_shadowed: Vec<(String, bool)> = Vec::new();
                    bind_ad_pattern(pat, iter_act, active, &mut loop_shadowed);
                    for _ in 0..16 {
                        let before = active.len();
                        self.check_ad_block(body, fn_name, deriv_span, active, reported);
                        if active.len() == before {
                            break;
                        }
                    }
                    for (name, was_active) in loop_shadowed.into_iter().rev() {
                        if was_active {
                            active.insert(name);
                        } else {
                            active.remove(&name);
                        }
                    }
                }
                StmtKind::While { cond, body } => {
                    for _ in 0..16 {
                        let before = active.len();
                        self.check_ad_expr(cond, fn_name, deriv_span, active, reported);
                        self.check_ad_block(body, fn_name, deriv_span, active, reported);
                        if active.len() == before {
                            break;
                        }
                    }
                }
                StmtKind::Expr(e) => {
                    self.check_ad_expr(e, fn_name, deriv_span, active, reported);
                }
            }
        }
        let tail_active = blk
            .tail
            .as_deref()
            .is_some_and(|e| self.check_ad_expr(e, fn_name, deriv_span, active, reported));
        for (name, was_active) in shadowed.into_iter().rev() {
            if was_active {
                active.insert(name);
            } else {
                active.remove(&name);
            }
        }
        tail_active
    }

    fn check_ad_expr(
        &mut self,
        expr: &Expr,
        fn_name: &str,
        deriv_span: Span,
        active: &mut std::collections::HashSet<String>,
        reported: &mut std::collections::HashSet<(u32, u32)>,
    ) -> bool {
        match &expr.kind {
            ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Imag(_)
            | ExprKind::Bool(_)
            | ExprKind::Str(_)
            | ExprKind::Bytes(_) => false,
            ExprKind::InterpStr(parts) => {
                for p in parts {
                    if let InterpPart::Expr { expr: e, .. } = p {
                        self.check_ad_expr(e, fn_name, deriv_span, active, reported);
                    }
                }
                false
            }
            ExprKind::Ident(name) => active.contains(name),
            ExprKind::UnitAttach { expr: inner, .. }
            | ExprKind::UnitConvert { expr: inner, .. } => {
                self.check_ad_expr(inner, fn_name, deriv_span, active, reported)
            }
            ExprKind::Unary { op, expr: inner } => {
                let act = self.check_ad_expr(inner, fn_name, deriv_span, active, reported);
                if !act {
                    return false;
                }
                match op {
                    UnaryOp::Neg | UnaryOp::Pos => true,
                    UnaryOp::Not | UnaryOp::BitNot => {
                        self.emit_ad_error(
                            expr.span,
                            deriv_span,
                            format!(
                                "cannot differentiate `{fn_name}`: unary operator is not differentiable in `ad.deriv`"
                            ),
                            "non-differentiable operation",
                            reported,
                        );
                        false
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                if *op == BinaryOp::Pipe {
                    let mut new_args = vec![CallArg {
                        name: None,
                        name_span: None,
                        value: (**lhs).clone(),
                    }];
                    return match &rhs.kind {
                        ExprKind::Call {
                            callee,
                            args,
                            broadcast,
                        } => {
                            new_args.extend(args.iter().cloned());
                            self.check_ad_call(
                                callee,
                                &new_args,
                                *broadcast,
                                expr.span,
                                fn_name,
                                deriv_span,
                                active,
                                reported,
                            )
                        }
                        _ => self.check_ad_call(
                            rhs, &new_args, false, expr.span, fn_name, deriv_span, active, reported,
                        ),
                    };
                }
                let l_act = self.check_ad_expr(lhs, fn_name, deriv_span, active, reported);
                let r_act = self.check_ad_expr(rhs, fn_name, deriv_span, active, reported);
                if !l_act && !r_act {
                    return false;
                }
                match op {
                    BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Pow
                    | BinaryOp::Solve
                    | BinaryOp::DotAdd
                    | BinaryOp::DotSub
                    | BinaryOp::DotMul
                    | BinaryOp::DotDiv
                    | BinaryOp::DotPow => true,
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::DotEq
                    | BinaryOp::DotNe
                    | BinaryOp::DotLt
                    | BinaryOp::DotLe
                    | BinaryOp::DotGt
                    | BinaryOp::DotGe
                    | BinaryOp::And
                    | BinaryOp::Or => false,
                    BinaryOp::Rem => {
                        self.emit_ad_error(
                            expr.span,
                            deriv_span,
                            format!(
                                "cannot differentiate `{fn_name}`: remainder operator `%` has no analytical derivative in `ad.deriv`"
                            ),
                            "`%` is not differentiable",
                            reported,
                        );
                        false
                    }
                    _ => {
                        self.emit_ad_error(
                            expr.span,
                            deriv_span,
                            format!(
                                "cannot differentiate `{fn_name}`: operator is not supported by `ad.deriv`"
                            ),
                            "non-differentiable operation",
                            reported,
                        );
                        false
                    }
                }
            }
            ExprKind::Assign { target, value, .. } => {
                let v_act = self.check_ad_expr(value, fn_name, deriv_span, active, reported);
                self.check_ad_expr(target, fn_name, deriv_span, active, reported);
                if v_act {
                    if let Some((root_name, _)) = root_lvalue_ident(target) {
                        active.insert(root_name);
                    }
                }
                false
            }
            ExprKind::Cast { expr: inner, .. } => {
                let act = self.check_ad_expr(inner, fn_name, deriv_span, active, reported);
                if !act {
                    return false;
                }
                let res_ty = self
                    .expr_types
                    .get(&(expr.span.start, expr.span.end))
                    .cloned();
                if matches!(res_ty, Some(Ty::Float(_)) | Some(Ty::Error) | None) {
                    true
                } else {
                    let ty_desc = res_ty.map(|t| t.to_string()).unwrap_or_default();
                    self.emit_ad_error(
                        expr.span,
                        deriv_span,
                        format!(
                            "cannot differentiate `{fn_name}`: casting a dependent value to `{ty_desc}` is not differentiable"
                        ),
                        format!("cast to `{ty_desc}` loses derivative"),
                        reported,
                    );
                    false
                }
            }
            ExprKind::Call {
                callee,
                args,
                broadcast,
            } => self.check_ad_call(
                callee, args, *broadcast, expr.span, fn_name, deriv_span, active, reported,
            ),
            ExprKind::Field { target, .. } => {
                self.check_ad_expr(target, fn_name, deriv_span, active, reported)
            }
            ExprKind::Index { target, indices } => {
                let t_act = self.check_ad_expr(target, fn_name, deriv_span, active, reported);
                for idx in indices {
                    match idx {
                        IndexArg::Expr(e) => {
                            self.check_ad_expr(e, fn_name, deriv_span, active, reported);
                        }
                        IndexArg::Range { start, end, .. } => {
                            if let Some(s) = start {
                                self.check_ad_expr(s, fn_name, deriv_span, active, reported);
                            }
                            if let Some(e) = end {
                                self.check_ad_expr(e, fn_name, deriv_span, active, reported);
                            }
                        }
                        IndexArg::FullRange => {}
                    }
                }
                t_act
            }
            ExprKind::Try(inner) => {
                self.check_ad_expr(inner, fn_name, deriv_span, active, reported)
            }
            ExprKind::Tuple(elems) => {
                let mut any_act = false;
                for e in elems {
                    any_act |= self.check_ad_expr(e, fn_name, deriv_span, active, reported);
                }
                any_act
            }
            ExprKind::Array { rows } => {
                let mut any_act = false;
                for row in rows {
                    for e in row {
                        any_act |= self.check_ad_expr(e, fn_name, deriv_span, active, reported);
                    }
                }
                any_act
            }
            ExprKind::StructInit { fields, .. } => {
                let mut any_act = false;
                for (_, e) in fields {
                    any_act |= self.check_ad_expr(e, fn_name, deriv_span, active, reported);
                }
                any_act
            }
            ExprKind::SetBuilder {
                body,
                generators,
                filter,
            } => {
                let mut comp_shadowed: Vec<(String, bool)> = Vec::new();
                for (pat, iter) in generators {
                    let i_act = self.check_ad_expr(iter, fn_name, deriv_span, active, reported);
                    bind_ad_pattern(pat, i_act, active, &mut comp_shadowed);
                }
                if let Some(f) = filter {
                    self.check_ad_expr(f, fn_name, deriv_span, active, reported);
                }
                let body_act = self.check_ad_expr(body, fn_name, deriv_span, active, reported);
                for (name, was_active) in comp_shadowed.into_iter().rev() {
                    if was_active {
                        active.insert(name);
                    } else {
                        active.remove(&name);
                    }
                }
                body_act
            }
            ExprKind::Closure { body, .. } => {
                self.check_ad_expr(body, fn_name, deriv_span, active, reported);
                false
            }
            ExprKind::Block(blk) => {
                self.check_ad_block(blk, fn_name, deriv_span, active, reported)
            }
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.check_ad_expr(cond, fn_name, deriv_span, active, reported);
                let t_act =
                    self.check_ad_block(then_branch, fn_name, deriv_span, active, reported);
                let e_act = else_branch.as_deref().is_some_and(|eb| {
                    self.check_ad_expr(eb, fn_name, deriv_span, active, reported)
                });
                t_act || e_act
            }
            ExprKind::Match { scrutinee, arms } => {
                let s_act = self.check_ad_expr(scrutinee, fn_name, deriv_span, active, reported);
                let mut any_act = false;
                for arm in arms {
                    let mut arm_shadowed: Vec<(String, bool)> = Vec::new();
                    bind_ad_pattern(&arm.pat, s_act, active, &mut arm_shadowed);
                    if let Some(g) = &arm.guard {
                        self.check_ad_expr(g, fn_name, deriv_span, active, reported);
                    }
                    any_act |= self.check_ad_expr(&arm.body, fn_name, deriv_span, active, reported);
                    for (name, was_active) in arm_shadowed.into_iter().rev() {
                        if was_active {
                            active.insert(name);
                        } else {
                            active.remove(&name);
                        }
                    }
                }
                any_act
            }
            ExprKind::Range { start, end, .. } => {
                self.check_ad_expr(start, fn_name, deriv_span, active, reported);
                self.check_ad_expr(end, fn_name, deriv_span, active, reported);
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_ad_call(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        _broadcast: bool,
        call_span: Span,
        fn_name: &str,
        deriv_span: Span,
        active: &mut std::collections::HashSet<String>,
        reported: &mut std::collections::HashSet<(u32, u32)>,
    ) -> bool {
        // `ad.stop_grad(x)` intentionally zeroes tangents and blocks activity propagation.
        if let ExprKind::Field { target, name, .. } = &callee.kind {
            if let ExprKind::Ident(m) = &target.kind {
                let resolved_mod = self
                    .module_aliases
                    .get(m)
                    .map(String::as_str)
                    .unwrap_or(m.as_str());
                if resolved_mod == "ad" && name == "stop_grad" {
                    for a in args {
                        self.check_ad_expr(&a.value, fn_name, deriv_span, active, reported);
                    }
                    return false;
                }
            }
        }

        let mut any_arg_active = false;
        if let ExprKind::Field { target, .. } = &callee.kind {
            any_arg_active |= self.check_ad_expr(target, fn_name, deriv_span, active, reported);
        }
        for a in args {
            any_arg_active |= self.check_ad_expr(&a.value, fn_name, deriv_span, active, reported);
        }
        if !any_arg_active {
            return false;
        }
        if let ExprKind::Ident(name) = &callee.kind {
            if name == "print" || name == "println" || name == "panic" {
                return false;
            }
            if matches!(name.as_str(), "floor" | "ceil" | "round" | "sign") {
                self.emit_ad_error(
                    call_span,
                    deriv_span,
                    format!(
                        "cannot differentiate `{fn_name}`: `{name}` has no analytical derivative in `ad.deriv`"
                    ),
                    format!("no analytical derivative rule for `{name}`"),
                    reported,
                );
                return false;
            }
            if let Some(ext) = self.extern_fns.get(name) {
                if let Some(sym) = ext.extern_symbol.as_deref() {
                    let is_diff_stdlib_extern = matches!(
                        sym,
                        "sci_mat_det"
                            | "sci_mat_inv"
                            | "sci_mat_trace"
                            | "sci_mat_solve"
                            | "sci_mat_transpose"
                            | "sci_mat_mul_vec"
                            | "sci_mat_mul_mat"
                            | "sci_vec_dot"
                            | "sci_vec_norm"
                    );
                    if !is_diff_stdlib_extern {
                        self.emit_ad_error(
                            call_span,
                            deriv_span,
                            format!(
                                "cannot differentiate `{fn_name}`: call to extern function `{name}` has no analytical derivative"
                            ),
                            format!("no analytical derivative rule for `{name}`"),
                            reported,
                        );
                        return false;
                    }
                }
            }
            return true;
        }
        // Methods, module functions, enum variant constructors, etc.
        if let ExprKind::Field { target, name, .. } = &callee.kind {
            if matches!(name.as_str(), "push" | "extend" | "insert") {
                if let Some((root_name, _)) = root_lvalue_ident(target) {
                    active.insert(root_name);
                }
            }
        }
        true
    }
}

fn bind_ad_pattern(
    pat: &Pattern,
    is_active: bool,
    active: &mut std::collections::HashSet<String>,
    shadowed: &mut Vec<(String, bool)>,
) {
    match pat {
        Pattern::Ident(name, _) => {
            let was_active = active.contains(name);
            shadowed.push((name.clone(), was_active));
            if is_active {
                active.insert(name.clone());
            } else {
                active.remove(name);
            }
        }
        Pattern::Tuple { elems, .. } => {
            for e in elems {
                bind_ad_pattern(e, is_active, active, shadowed);
            }
        }
        Pattern::Variant {
            args, named_args, ..
        } => {
            for a in args {
                bind_ad_pattern(a, is_active, active, shadowed);
            }
            for f in named_args {
                bind_ad_pattern(&f.pat, is_active, active, shadowed);
            }
        }
        Pattern::Struct { fields, .. } => {
            for f in fields {
                bind_ad_pattern(&f.pat, is_active, active, shadowed);
            }
        }
        Pattern::Slice {
            elems,
            rest_binding,
            ..
        } => {
            for e in elems {
                bind_ad_pattern(e, is_active, active, shadowed);
            }
            if let Some((name, _)) = rest_binding {
                let was_active = active.contains(name);
                shadowed.push((name.clone(), was_active));
                if is_active {
                    active.insert(name.clone());
                } else {
                    active.remove(name);
                }
            }
        }
        Pattern::Or(pats, _) => {
            for p in pats {
                bind_ad_pattern(p, is_active, active, shadowed);
            }
        }
        Pattern::Binding { name, subpat, .. } => {
            let was_active = active.contains(name);
            shadowed.push((name.clone(), was_active));
            if is_active {
                active.insert(name.clone());
            } else {
                active.remove(name);
            }
            bind_ad_pattern(subpat, is_active, active, shadowed);
        }
        _ => {}
    }
}

fn promote_int_elem(ty: Ty, expected: Option<&Ty>) -> Ty {
    if ty == Ty::Int {
        match expected {
            Some(Ty::Float(d)) if d.is_dimensionless() => return Ty::float_dimless(),
            Some(Ty::Complex(d)) if d.is_dimensionless() => return Ty::complex_dimless(),
            Some(Ty::DimFloat(_)) => return Ty::float_dimless(),
            _ => {}
        }
    }
    ty
}

fn root_lvalue_ident(expr: &Expr) -> Option<(String, Span)> {
    match &expr.kind {
        ExprKind::Ident(name) => Some((name.clone(), expr.span)),
        ExprKind::Field { target, .. } | ExprKind::Index { target, .. } => {
            root_lvalue_ident(target)
        }
        _ => None,
    }
}

fn block_always_returns(blk: &Block) -> bool {
    for stmt in &blk.stmts {
        match &stmt.kind {
            StmtKind::Return(_) => return true,
            StmtKind::Expr(e) if expr_always_returns(e) => return true,
            _ => {}
        }
    }
    blk.tail.as_deref().is_some_and(expr_always_returns)
}

/// Splits a formatted generic type name like `"Pair<int, Box<float>>"` into `("Pair", ["int", "Box<float>"])`.
pub fn split_generic_name(name: &str) -> Option<(&str, Vec<&str>)> {
    let lt = name.find('<')?;
    if !name.ends_with('>') {
        return None;
    }
    let base = &name[..lt];
    let inner = &name[lt + 1..name.len() - 1];
    if inner.is_empty() {
        return Some((base, Vec::new()));
    }
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in inner.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(inner[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(inner[start..].trim());
    Some((base, parts))
}

fn parse_simple_ty_name(s: &str, allow_type_param: bool) -> Ty {
    match s.trim() {
        "int" => Ty::Int,
        "float" => Ty::float_dimless(),
        "bool" => Ty::Bool,
        "str" => Ty::Str,
        "bytes" => Ty::Bytes,
        "()" => Ty::Unit,
        other => {
            if allow_type_param
                && other.len() == 1
                && other.chars().all(|c| c.is_ascii_uppercase())
            {
                Ty::TypeParam(other.to_string())
            } else {
                Ty::Struct(other.to_string())
            }
        }
    }
}

fn expr_always_returns(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Call { callee, .. } => {
            matches!(&callee.kind, ExprKind::Ident(n) if n == "panic")
        }
        ExprKind::Block(b) => block_always_returns(b),
        ExprKind::If {
            then_branch,
            else_branch: Some(eb),
            ..
        } => block_always_returns(then_branch) && expr_always_returns(eb),
        ExprKind::Match { arms, .. } if !arms.is_empty() => {
            arms.iter().all(|a| expr_always_returns(&a.body))
        }
        _ => false,
    }
}

fn rhs_is_const_int(expr: &Expr) -> Option<i16> {
    match &expr.kind {
        ExprKind::Int(k) => Some(*k as i16),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => match &expr.kind {
            ExprKind::Int(k) => Some(-(*k as i16)),
            _ => None,
        },
        _ => None,
    }
}
