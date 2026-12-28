//! Strict static typechecker, bidirectional type inference, compile-time physical
//! dimension checker, exact static shape checker (no dependent shape arithmetic),
//! canonical builtin/stdlib registry, and full lexical symbol/reference index for LSP.

pub mod builtins;

use indexmap::IndexMap;
use sciscript_ast::*;
use sciscript_diag::{DiagBag, Diagnostic};
use sciscript_span::Span;
use sciscript_units::{Dimension, Ratio, ResolvedUnit, UnitRegistry, UnitScale};
use std::fmt;

/// Static or dynamic axis size (exact identity only; no type-level arithmetic).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum ShapeDim {
    Const(usize),
    Dynamic,
}

impl ShapeDim {
    pub fn compatible(self, other: Self) -> bool {
        match (self, other) {
            (ShapeDim::Const(a), ShapeDim::Const(b)) => a == b,
            _ => true,
        }
    }

    pub fn refine(self, other: Self) -> Self {
        match (self, other) {
            (ShapeDim::Const(a), _) => ShapeDim::Const(a),
            (_, ShapeDim::Const(b)) => ShapeDim::Const(b),
            _ => ShapeDim::Dynamic,
        }
    }
}

impl fmt::Display for ShapeDim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShapeDim::Const(n) => write!(f, "{n}"),
            ShapeDim::Dynamic => write!(f, "?"),
        }
    }
}

/// Core SciScript static types (`int`, `float`, `complex`, `bool`, `str`, `bytes`).
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum Ty {
    Int,
    Float(Dimension),
    Complex(Dimension),
    Bool,
    Str,
    Bytes,
    Unit,
    Vec(Box<Ty>, ShapeDim),
    Mat(Box<Ty>, ShapeDim, ShapeDim),
    Tuple(Vec<Ty>),
    Struct(String),
    Enum(String),
    Fn { params: Vec<Ty>, ret: Box<Ty> },
    /// Builtin opaque handles (`OdeSolution`, `Figure`, `Axes`, `Rng`, `mod:<name>`)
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
            Ty::Bool => write!(f, "bool"),
            Ty::Str => write!(f, "str"),
            Ty::Bytes => write!(f, "bytes"),
            Ty::Unit => write!(f, "()"),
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
            Ty::Fn { params, ret } => {
                write!(f, "fn(")?;
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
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

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum SymbolKind {
    Function,
    Struct,
    Enum,
    Variable,
    Parameter,
    Field,
    Const,
    Unit,
    TypeAlias,
}

#[derive(Clone, Debug)]
pub struct SymbolDef {
    pub id: SymbolId,
    pub name: String,
    pub kind: SymbolKind,
    /// Exact span of the identifier name (for Rename & Go-to-Definition).
    pub def_span: Span,
    /// Full span of the enclosing declaration (for Document Symbols / Outline).
    pub full_span: Span,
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
    pub fields: IndexMap<String, Ty>,
    pub field_symbols: IndexMap<String, SymbolId>,
    pub required_fields: Vec<String>,
    pub symbol_id: SymbolId,
}

#[derive(Clone, Debug)]
pub struct FnInfo {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub required_params: usize,
    pub ret: Ty,
    pub symbol_id: Option<SymbolId>,
    pub doc: Option<String>,
}

/// Complete result of static analysis: symbol tables, per-span inferred types,
/// lexical definitions/references, inlay hints, and resolved unit conversion scales.
#[derive(Clone, Debug)]
pub struct CheckedProgram {
    pub structs: IndexMap<String, StructInfo>,
    pub functions: IndexMap<String, FnInfo>,
    pub units: UnitRegistry,
    pub expr_types: IndexMap<(u32, u32), Ty>,
    pub unit_scales: IndexMap<(u32, u32), UnitScale>,
    pub symbols: Vec<SymbolDef>,
    pub refs: Vec<SymbolRef>,
    pub inlay_hints: Vec<InlayHintInfo>,
    pub calls: Vec<CallEdge>,
    /// Spans of builtin functions / module functions (e.g. `print`, `cos`, `abs`, `ode.solve`)
    pub builtin_refs: Vec<(Span, String)>,
    /// Spans of string literals (so hover skips plain prose text outside `${...}` interpolations)
    pub string_spans: Vec<Span>,
}

impl CheckedProgram {
    /// Find the `SymbolId` at a given byte offset (either on its definition or on any reference).
    pub fn symbol_at(&self, offset: u32) -> Option<SymbolId> {
        for sym in &self.symbols {
            if !sym.def_span.is_empty() && sym.def_span.start <= offset && offset <= sym.def_span.end {
                return Some(sym.id);
            }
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

pub fn check(program: &Program) -> (CheckedProgram, DiagBag) {
    let mut tc = TypeChecker::new();
    tc.check_program(program);
    let out = CheckedProgram {
        structs: tc.structs,
        functions: tc.functions,
        units: tc.units,
        expr_types: tc.expr_types,
        unit_scales: tc.unit_scales,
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
    enums: IndexMap<String, SymbolId>,
    type_aliases: IndexMap<String, (Ty, SymbolId)>,
    functions: IndexMap<String, FnInfo>,
    consts: IndexMap<String, (Ty, Option<SymbolId>)>,
    scopes: Vec<IndexMap<String, VarBinding>>,
    expr_types: IndexMap<(u32, u32), Ty>,
    unit_scales: IndexMap<(u32, u32), UnitScale>,
    symbols: Vec<SymbolDef>,
    refs: Vec<SymbolRef>,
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
}

impl TypeChecker {
    fn new() -> Self {
        let mut tc = Self {
            units: UnitRegistry::new(),
            structs: IndexMap::new(),
            enums: IndexMap::new(),
            type_aliases: IndexMap::new(),
            functions: IndexMap::new(),
            consts: IndexMap::new(),
            scopes: vec![IndexMap::new()],
            expr_types: IndexMap::new(),
            unit_scales: IndexMap::new(),
            symbols: Vec::new(),
            refs: Vec::new(),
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
        };
        tc.register_builtins();
        tc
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
            ty,
            mutable,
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
        if !span.is_empty() {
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
            "log10", "log2", "floor", "ceil", "round",
        ] {
            self.functions.insert(
                name.into(),
                FnInfo {
                    name: name.into(),
                    params: vec![("x".into(), Ty::float_dimless())],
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
            self.expr_types.insert((span.start, span.end), ty.clone());
        }
    }

    fn check_program(&mut self, prog: &Program) {
        // Pass 1: register units, dims, type aliases, enums, structs
        for item in &prog.items {
            match &item.kind {
                ItemKind::Use(u) => {
                    if u.path.len() >= 2 && u.path[0] == "std" {
                        self.builtin_refs
                            .push((item.span, format!("mod:{}", u.path[1])));
                    }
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
                    self.enums.insert(e.name.clone(), sym);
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
                    self.structs.insert(
                        s.name.clone(),
                        StructInfo {
                            name: s.name.clone(),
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
                    let params: Vec<(String, Ty)> = f
                        .params
                        .iter()
                        .map(|p| (p.name.clone(), self.resolve_type(&p.ty)))
                        .collect();
                    let required_params = f.params.iter().filter(|p| p.default.is_none()).count();
                    let ret = f
                        .ret_ty
                        .as_ref()
                        .map(|t| self.resolve_type(t))
                        .unwrap_or(Ty::Unit);
                    let fn_ty = Ty::Fn {
                        params: params.iter().map(|(_, t)| t.clone()).collect(),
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
                            params,
                            required_params,
                            ret,
                            symbol_id: Some(sym),
                            doc: item.doc.clone(),
                        },
                    );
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
                    self.consts.insert(c.name.clone(), (ty, Some(sym)));
                }
                _ => {}
            }
        }

        // Pass 3: typecheck function bodies & consts
        for item in &prog.items {
            match &item.kind {
                ItemKind::Fn(f) => self.check_fn(f),
                ItemKind::Const(c) => {
                    let expected = self.resolve_type(&c.ty);
                    let got = self.check_expr(&c.value);
                    self.expect_compatible(&expected, &got, c.value.span);
                }
                _ => {}
            }
        }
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

    fn resolve_type(&mut self, ty: &TypeExpr) -> Ty {
        match &ty.kind {
            TypeKind::Unit { inner, unit } => {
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
            TypeKind::Fn { params, ret } => Ty::Fn {
                params: params.iter().map(|t| self.resolve_type(t)).collect(),
                ret: Box::new(self.resolve_type(ret)),
            },
            TypeKind::Path { name, args } => match name.as_str() {
                "int" => Ty::Int,
                "float" => Ty::float_dimless(),
                "complex" => Ty::complex_dimless(),
                "bool" => Ty::Bool,
                "str" => Ty::Str,
                "bytes" => Ty::Bytes,
                "Vec" => {
                    let elem = args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.resolve_type(t)),
                            _ => None,
                        })
                        .unwrap_or_else(Ty::float_dimless);
                    let len = args
                        .get(1)
                        .map(|a| match a {
                            TypeArg::ConstInt(n) if *n >= 0 => ShapeDim::Const(*n as usize),
                            _ => ShapeDim::Dynamic,
                        })
                        .unwrap_or(ShapeDim::Dynamic);
                    Ty::Vec(Box::new(elem), len)
                }
                "Mat" => {
                    let elem = args
                        .first()
                        .and_then(|a| match a {
                            TypeArg::Type(t) => Some(self.resolve_type(t)),
                            _ => None,
                        })
                        .unwrap_or_else(Ty::float_dimless);
                    let r = args
                        .get(1)
                        .map(|a| match a {
                            TypeArg::ConstInt(n) if *n >= 0 => ShapeDim::Const(*n as usize),
                            _ => ShapeDim::Dynamic,
                        })
                        .unwrap_or(ShapeDim::Dynamic);
                    let c = args
                        .get(2)
                        .map(|a| match a {
                            TypeArg::ConstInt(n) if *n >= 0 => ShapeDim::Const(*n as usize),
                            _ => ShapeDim::Dynamic,
                        })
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
                "OdeSolution" | "Figure" | "Axes" | "Rng" => Ty::Handle(name.clone()),
                "Result" | "Option" => args
                    .first()
                    .and_then(|a| match a {
                        TypeArg::Type(t) => Some(self.resolve_type(t)),
                        _ => None,
                    })
                    .unwrap_or(Ty::Unit),
                other => {
                    if let Some((aliased, sym)) = self.type_aliases.get(other).cloned() {
                        self.record_ref(sym, ty.span);
                        aliased
                    } else if let Some(info) = self.structs.get(other) {
                        let sym = info.symbol_id;
                        self.record_ref(sym, ty.span);
                        Ty::Struct(other.to_string())
                    } else if let Some(&sym) = self.enums.get(other) {
                        self.record_ref(sym, ty.span);
                        Ty::Enum(other.to_string())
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
        self.push_scope();
        let ret_ty = f
            .ret_ty
            .as_ref()
            .map(|t| self.resolve_type(t))
            .unwrap_or(Ty::Unit);
        let prev_ret = self.current_ret.replace(ret_ty.clone());
        let prev_fn = self.current_fn_name.replace(f.name.clone());
        let fn_sym = self.functions.get(&f.name).and_then(|fi| fi.symbol_id);
        let prev_fn_sym = std::mem::replace(&mut self.current_fn_sym, fn_sym);
        let prev_saw = self.saw_return;
        self.saw_return = false;

        for p in &f.params {
            let pty = self.resolve_type(&p.ty);
            if let Some(def_expr) = &p.default {
                let dt = self.check_expr(def_expr);
                self.expect_compatible(&pty, &dt, def_expr.span);
            }
            let sym = self.alloc_symbol(
                p.name.clone(),
                SymbolKind::Parameter,
                p.name_span,
                p.span,
                pty.clone(),
                p.is_mut,
                Some(f.name.clone()),
            );
            self.record_ty(p.name_span, &pty);
            self.define_var(p.name.clone(), pty, p.is_mut, Some(sym));
        }

        let body_ty = self.check_block(&f.body);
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
        self.pop_scope();
    }

    fn check_block(&mut self, blk: &Block) -> Ty {
        self.push_scope();
        for stmt in &blk.stmts {
            self.check_stmt(stmt);
        }
        let ty = match &blk.tail {
            Some(expr) => self.check_expr(expr),
            None => Ty::Unit,
        };
        self.pop_scope();
        ty
    }

    fn check_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Let { pat, ty, value } => {
                let val_ty = self.check_expr(value);
                let final_ty = if let Some(ann) = ty {
                    let expected = self.resolve_type(ann);
                    self.expect_compatible(&expected, &val_ty, value.span);
                    expected
                } else {
                    val_ty
                };
                self.bind_pattern(pat, final_ty, false, stmt.span, ty.is_none());
            }
            StmtKind::Var {
                name,
                name_span,
                ty,
                value,
            } => {
                let val_ty = self.check_expr(value);
                let final_ty = if let Some(ann) = ty {
                    let expected = self.resolve_type(ann);
                    self.expect_compatible(&expected, &val_ty, value.span);
                    expected
                } else {
                    val_ty
                };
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
                let got = opt
                    .as_ref()
                    .map(|e| self.check_expr(e))
                    .unwrap_or(Ty::Unit);
                if let Some(expected) = self.current_ret.clone() {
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
            Pattern::Ident(name, span) => {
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
            Pattern::Tuple(pats, span) => {
                if let Ty::Tuple(elem_tys) = ty {
                    if elem_tys.len() != pats.len() {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "tuple pattern expects {} element(s), found tuple of length {}",
                                pats.len(),
                                elem_tys.len()
                            ))
                            .with_code("E0204")
                            .with_label(*span, "mismatched tuple arity"),
                        );
                    }
                    for (i, p) in pats.iter().enumerate() {
                        let et = elem_tys.get(i).cloned().unwrap_or(Ty::Error);
                        self.bind_pattern(p, et, mutable, full_span, emit_hint);
                    }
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
                    for p in pats {
                        self.bind_pattern(p, Ty::Error, mutable, full_span, false);
                    }
                }
            }
            _ => {}
        }
    }

    fn check_expr(&mut self, expr: &Expr) -> Ty {
        let ty = self.check_expr_inner(expr);
        self.record_ty(expr.span, &ty);
        ty
    }

    fn check_expr_inner(&mut self, expr: &Expr) -> Ty {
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
                        ret: Box::new(f.ret),
                    };
                }
                if matches!(
                    name.as_str(),
                    "std"
                        | "ode"
                        | "plot"
                        | "ad"
                        | "linalg"
                        | "consts"
                        | "c"
                        | "math"
                        | "signal"
                        | "stats"
                        | "parallel"
                        | "opt"
                        | "units"
                        | "data"
                        | "print"
                        | "println"
                ) {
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
                        self.unit_scales
                            .insert((expr.span.start, expr.span.end), u.scale);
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
                        self.unit_scales
                            .insert((expr.span.start, expr.span.end), target.scale);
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
                        if t != Ty::Bool {
                            self.diags.push(
                                Diagnostic::error(format!("cannot apply `!` to `{t}`"))
                                    .with_code("E0203")
                                    .with_label(expr.span, "expected `bool`"),
                            );
                            return Ty::Error;
                        }
                        Ty::Bool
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
                let rt = self.check_expr(value);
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
                if *op == AssignOp::Assign {
                    self.expect_compatible(&lt, &rt, value.span);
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
                    Ty::Tuple(elems.iter().map(|e| self.check_expr(e)).collect())
                }
            }
            ExprKind::Array { rows } => self.check_array(rows, expr.span),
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
                                    "cannot iterate over `{other}` in set-builder expression"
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
                                "set-builder guard must be `bool`, found `{ft}`"
                            ))
                            .with_code("E0205")
                            .with_label(f.span, "expected `bool`"),
                        );
                    }
                }
                let elem_ty = self.check_expr(body);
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
                    Ty::Handle(h) if h == "mod:consts" || h == "mod:c" => {
                        self.builtin_refs
                            .push((*name_span, format!("consts.{name}")));
                        self.lookup_physical_constant(name)
                    }
                    Ty::Handle(h) if h == "OdeSolution" => match name.as_str() {
                        "t" => {
                            self.builtin_refs
                                .push((*name_span, "OdeSolution.t".into()));
                            Ty::Vec(Box::new(Ty::Float(Dimension::TIME)), ShapeDim::Dynamic)
                        }
                        "y" => {
                            self.builtin_refs
                                .push((*name_span, "OdeSolution.y".into()));
                            Ty::Vec(
                                Box::new(Ty::Vec(Box::new(Ty::float_dimless()), ShapeDim::Dynamic)),
                                ShapeDim::Dynamic,
                            )
                        }
                        _ => {
                            self.diags.push(
                                Diagnostic::error(format!("unknown field `{name}` on `OdeSolution`"))
                                    .with_code("E0207")
                                    .with_label(*name_span, "expected `t` or `y`"),
                            );
                            Ty::Error
                        }
                    },
                    Ty::Handle(h) if h.starts_with("mod:") => Ty::Handle(format!("{h}.{name}")),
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
                for idx in indices {
                    match idx {
                        IndexArg::Expr(e) => {
                            let it = self.check_expr(e);
                            if it != Ty::Int
                                && !matches!(it, Ty::Vec(ref inner, _) if **inner == Ty::Bool)
                                && it != Ty::Error
                            {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "index must be `int` or boolean mask, found `{it}`"
                                    ))
                                    .with_code("E0204")
                                    .with_label(e.span, "expected `int`"),
                                );
                            }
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
                        }
                        IndexArg::FullRange => {}
                    }
                }
                match t {
                    Ty::Vec(e, _) => {
                        if indices.len() == 1 && matches!(indices[0], IndexArg::Expr(_)) {
                            *e
                        } else {
                            Ty::Vec(e, ShapeDim::Dynamic)
                        }
                    }
                    Ty::Mat(e, r, c) => {
                        if indices.len() == 2
                            && matches!(indices[0], IndexArg::Expr(_))
                            && matches!(indices[1], IndexArg::Expr(_))
                        {
                            *e
                        } else if indices.len() == 2 && matches!(indices[0], IndexArg::Expr(_)) {
                            Ty::Vec(e, c)
                        } else if indices.len() == 2 && matches!(indices[1], IndexArg::Expr(_)) {
                            Ty::Vec(e, r)
                        } else {
                            Ty::Mat(e, ShapeDim::Dynamic, ShapeDim::Dynamic)
                        }
                    }
                    Ty::Bytes => Ty::Int,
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
            } => self.check_call(callee, args, *broadcast, expr.span),
            ExprKind::Try(inner) => self.check_expr(inner),
            ExprKind::StructInit { path, fields } => {
                let name = path.join(".");
                for (_, val) in fields {
                    self.check_expr(val);
                }
                if let Some(info) = self.structs.get(&name).cloned() {
                    let mut seen_fields = std::collections::BTreeSet::new();
                    for req in &info.required_fields {
                        if !fields.iter().any(|(fname, _)| fname == req) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "missing required field `{req}` in `{name}` literal"
                                ))
                                .with_code("E0207")
                                .with_label(expr.span, format!("missing `{req}`")),
                            );
                        }
                    }
                    for (fname, fexpr) in fields {
                        if !seen_fields.insert(fname.as_str()) {
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "duplicate field `{fname}` in `{name}` literal"
                                ))
                                .with_code("E0207")
                                .with_label(fexpr.span, "duplicate field"),
                            );
                        }
                        if let Some(expected) = info.fields.get(fname) {
                            let got = self
                                .expr_types
                                .get(&(fexpr.span.start, fexpr.span.end))
                                .cloned()
                                .unwrap_or(Ty::Error);
                            self.expect_compatible(expected, &got, fexpr.span);
                        } else {
                            self.diags.push(
                                Diagnostic::error(format!("struct `{name}` has no field `{fname}`"))
                                    .with_code("E0207")
                                    .with_label(fexpr.span, "unknown field"),
                            );
                        }
                    }
                    Ty::Struct(name)
                } else {
                    self.diags.push(
                        Diagnostic::error(format!("unknown struct `{name}`"))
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
                }
                let body_ty = self.check_expr(body);
                self.pop_scope();
                let ret = if let Some(rt) = ret_ty {
                    let expected = self.resolve_type(rt);
                    self.expect_compatible(&expected, &body_ty, body.span);
                    expected
                } else {
                    body_ty
                };
                Ty::Fn {
                    params: ptys,
                    ret: Box::new(ret),
                }
            }
            ExprKind::Block(blk) => self.check_block(blk),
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
                let then_ty = self.check_block(then_branch);
                if let Some(eb) = else_branch {
                    let else_ty = self.check_expr(eb);
                    self.expect_compatible(&then_ty, &else_ty, eb.span);
                    then_ty
                } else {
                    Ty::Unit
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let scrut_ty = self.check_expr(scrutinee);
                let mut arm_ty = Ty::Unit;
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
                    let t = self.check_expr(&arm.body);
                    if i == 0 {
                        arm_ty = t;
                    } else {
                        self.expect_compatible(&arm_ty, &t, arm.body.span);
                    }
                    self.pop_scope();
                }
                arm_ty
            }
        }
    }

    fn check_array(&mut self, rows: &[Vec<Expr>], span: Span) -> Ty {
        if rows.is_empty() {
            return Ty::Vec(Box::new(Ty::float_dimless()), ShapeDim::Const(0));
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
                let t = self.check_expr(e);
                if let Some(prev) = &elem_ty {
                    self.expect_compatible(prev, &t, e.span);
                } else {
                    elem_ty = Some(t);
                }
            }
        }
        let e = elem_ty.unwrap_or_else(Ty::float_dimless);
        if rows.len() == 1 {
            Ty::Vec(Box::new(e), ShapeDim::Const(expected_cols))
        } else {
            Ty::Mat(
                Box::new(e),
                ShapeDim::Const(rows.len()),
                ShapeDim::Const(expected_cols),
            )
        }
    }

    fn check_binary(&mut self, op: BinaryOp, lhs: &Expr, rhs: &Expr, span: Span) -> Ty {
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
                // String concatenation via `+`
                if op == BinaryOp::Add && *lt == Ty::Str && *rt == Ty::Str {
                    return Ty::Str;
                }
                match (lt, rt) {
                    (Ty::Int, Ty::Int) => Ty::Int,
                    (Ty::Float(d1), Ty::Float(d2)) => {
                        if d1 != d2 {
                            self.unit_mismatch_error(*d1, *d2, "addition/subtraction", span);
                            return Ty::Error;
                        }
                        Ty::Float(*d1)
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
                (Ty::Float(d1), Ty::Float(d2)) => Ty::Float(d1.mul(*d2)),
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
                (Ty::Int, Ty::Int) => Ty::Int,
                (Ty::Float(d1), Ty::Float(d2)) => Ty::Float(d1.div(*d2)),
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
                        Ty::Vec(Box::new(Ty::Float(out_dim)), *n)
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
                    (Ty::Int, Some(_)) => Ty::Int,
                    (Ty::Int, None) => Ty::float_dimless(),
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
            BinaryOp::Eq | BinaryOp::Ne => {
                match (lt, rt) {
                    (Ty::Float(d1), Ty::Float(d2)) if d1 != d2 => {
                        self.unit_mismatch_error(*d1, *d2, "comparison", span);
                        return Ty::Error;
                    }
                    (a, b) if a == b => Ty::Bool,
                    _ => {
                        self.binary_type_error(op, lt, rt, span);
                        Ty::Error
                    }
                }
            }
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => match (lt, rt) {
                (Ty::Int, Ty::Int) | (Ty::Str, Ty::Str) => Ty::Bool,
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
        span: Span,
    ) -> Ty {
        let arg_tys: Vec<Ty> = args.iter().map(|a| self.check_expr(&a.value)).collect();

        if let ExprKind::Ident(name) = &callee.kind {
            match name.as_str() {
                "print" | "println" => {
                    self.builtin_refs.push((callee.span, name.clone()));
                    return Ty::Unit;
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
                            Diagnostic::error(format!("`sqrt` expects numeric input, found `{t}`"))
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
                            Diagnostic::error(format!("`abs` expects numeric input, found `{t}`"))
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
                            Ty::Vec(_, ShapeDim::Const(3)) | Ty::Vec(_, ShapeDim::Dynamic) | Ty::Error => {}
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
                                .with_label(args[0].value.span, "expected numeric `Vec` or `Mat`"),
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
                    self.expect_compatible(&arg_tys[0], &arg_tys[1], args[1].value.span);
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
                    let d = arg_tys[0].elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                    return Ty::Vec(Box::new(Ty::Float(d)), ShapeDim::Dynamic);
                }
                "zeros" | "ones" => {
                    self.builtin_refs.push((callee.span, name.clone()));
                    if arg_tys.len() != 1 {
                        self.arity_error(name, 1, arg_tys.len(), span);
                        return Ty::Error;
                    }
                    if arg_tys[0] != Ty::Int && arg_tys[0] != Ty::Error {
                        self.diags.push(
                            Diagnostic::error(format!("`{name}` length must be `int`, found `{}`", arg_tys[0]))
                                .with_code("E0204")
                                .with_label(args[0].value.span, "expected `int`"),
                        );
                    }
                    return Ty::Vec(Box::new(Ty::float_dimless()), ShapeDim::Dynamic);
                }
                _ => {}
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
                    } else {
                        for (i, arg) in args.iter().enumerate() {
                            let expected_ty = if let Some(aname) = &arg.name {
                                finfo
                                    .params
                                    .iter()
                                    .find(|(pn, _)| pn == aname)
                                    .map(|(_, t)| t)
                            } else {
                                finfo.params.get(i).map(|(_, t)| t)
                            };
                            if let Some(exp) = expected_ty {
                                self.expect_compatible(exp, &arg_tys[i], arg.value.span);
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
                    }
                    return finfo.ret;
                } else {
                    // Broadcasted call: `sin.(xs)`
                    if args.len() != 1 {
                        self.arity_error(fname, 1, args.len(), span);
                        return Ty::Error;
                    }
                    return match &arg_tys[0] {
                        Ty::Vec(_, n) => Ty::Vec(Box::new(finfo.ret), *n),
                        Ty::Mat(_, r, c) => Ty::Mat(Box::new(finfo.ret), *r, *c),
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
                return Ty::Error;
            }
            if let Ty::Handle(ref h) = receiver {
                if let Some(mod_name) = h.strip_prefix("mod:") {
                    let mod_fn = format!("{mod_name}.{name}");
                    self.builtin_refs.push((callee.span, mod_fn.clone()));
                    self.builtin_refs.push((*name_span, mod_fn.clone()));
                    return match mod_fn.as_str() {
                        "ad.deriv" => {
                            if arg_tys.len() != 2 {
                                self.arity_error("ad.deriv", 2, arg_tys.len(), span);
                                return Ty::Error;
                            }
                            if let (Ty::Fn { params, ret }, x_ty) = (&arg_tys[0], &arg_tys[1]) {
                                if let Some(p0) = params.first() {
                                    self.expect_compatible(p0, x_ty, args[1].value.span);
                                }
                                let dy = ret.elem_dim().unwrap_or(Dimension::DIMENSIONLESS);
                                let dx = params
                                    .first()
                                    .and_then(|t| t.elem_dim())
                                    .or_else(|| x_ty.elem_dim())
                                    .unwrap_or(Dimension::DIMENSIONLESS);
                                return Ty::Float(dy.div(dx));
                            }
                            if arg_tys[0] != Ty::Error {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "`ad.deriv` first argument must be a function, found `{}`",
                                        arg_tys[0]
                                    ))
                                    .with_code("E0204")
                                    .with_label(args[0].value.span, "expected function"),
                                );
                                return Ty::Error;
                            }
                            Ty::float_dimless()
                        }
                        "ad.grad" => arg_tys.get(1).cloned().unwrap_or(Ty::Vec(
                            Box::new(Ty::float_dimless()),
                            ShapeDim::Dynamic,
                        )),
                        "ode.solve" => {
                            if args.len() < 3 || args.len() > 4 {
                                self.arity_error("ode.solve", 3, args.len(), span);
                                return Ty::Error;
                            }
                            let rhs_pair = args
                                .iter()
                                .zip(arg_tys.iter())
                                .find(|(a, _)| a.name.as_deref() == Some("rhs"))
                                .or_else(|| args.first().zip(arg_tys.first()));
                            let y0_pair = args
                                .iter()
                                .zip(arg_tys.iter())
                                .find(|(a, _)| a.name.as_deref() == Some("y0"))
                                .or_else(|| args.get(1).zip(arg_tys.get(1)));
                            let tspan_pair = args
                                .iter()
                                .zip(arg_tys.iter())
                                .find(|(a, _)| a.name.as_deref() == Some("t_span"))
                                .or_else(|| args.get(2).zip(arg_tys.get(2)));

                            let mut state_dim = ShapeDim::Dynamic;
                            if let Some((y0_arg, y0_ty)) = y0_pair {
                                match y0_ty {
                                    Ty::Vec(elem, n)
                                        if matches!(elem.as_ref(), Ty::Float(d) if d.is_dimensionless()) =>
                                    {
                                        state_dim = *n;
                                    }
                                    Ty::Error => {}
                                    other => {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`ode.solve` `y0` must be `Vec<float, N>`, found `{other}`"
                                            ))
                                            .with_code("E0204")
                                            .with_label(y0_arg.value.span, "expected `Vec<float, N>`"),
                                        );
                                    }
                                }
                            }
                            if let Some((rhs_arg, rhs_ty)) = rhs_pair {
                                match rhs_ty {
                                    Ty::Fn { params, ret } => {
                                        if params.len() != 2 {
                                            self.diags.push(
                                                Diagnostic::error(format!(
                                                    "`ode.solve` `rhs` must take 2 parameters `(t: float[s], y: Vec<float, N>)`, found {}",
                                                    params.len()
                                                ))
                                                .with_code("E0204")
                                                .with_label(rhs_arg.value.span, "expected `fn(float[s], Vec<float, N>) -> Vec<float, N>`"),
                                            );
                                        } else {
                                            let expected_t = Ty::Float(Dimension::TIME);
                                            let expected_y = Ty::Vec(Box::new(Ty::float_dimless()), state_dim);
                                            self.expect_compatible(&expected_t, &params[0], rhs_arg.value.span);
                                            self.expect_compatible(&expected_y, &params[1], rhs_arg.value.span);
                                            self.expect_compatible(&expected_y, ret, rhs_arg.value.span);
                                        }
                                    }
                                    Ty::Error => {}
                                    other => {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`ode.solve` first argument must be a function, found `{other}`"
                                            ))
                                            .with_code("E0204")
                                            .with_label(rhs_arg.value.span, "expected RHS function"),
                                        );
                                    }
                                }
                            }
                            if let Some((ts_arg, ts_ty)) = tspan_pair {
                                let expected_span = Ty::Tuple(vec![
                                    Ty::Float(Dimension::TIME),
                                    Ty::Float(Dimension::TIME),
                                ]);
                                self.expect_compatible(&expected_span, ts_ty, ts_arg.value.span);
                            }
                            Ty::Handle("OdeSolution".into())
                        }
                        "plot.figure" => {
                            if args.len() > 3 {
                                self.arity_error("plot.figure", 3, args.len(), span);
                                return Ty::Error;
                            }
                            for (i, (arg, ty)) in args.iter().zip(arg_tys.iter()).enumerate() {
                                match arg.name.as_deref() {
                                    Some("title") => {
                                        self.expect_compatible(&Ty::Str, ty, arg.value.span);
                                    }
                                    Some("width") | Some("height") => {
                                        self.expect_compatible(&Ty::Int, ty, arg.value.span);
                                    }
                                    Some(other) => {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "unknown named argument `{other}` in call to `plot.figure`"
                                            ))
                                            .with_code("E0209")
                                            .with_label(
                                                arg.value.span,
                                                "expected `title`, `width`, or `height`",
                                            ),
                                        );
                                    }
                                    None => {
                                        let expected = if i == 0 { &Ty::Str } else { &Ty::Int };
                                        self.expect_compatible(expected, ty, arg.value.span);
                                    }
                                }
                            }
                            Ty::Handle("Figure".into())
                        }
                        "signal.fft_mag" => {
                            Ty::Vec(Box::new(Ty::float_dimless()), ShapeDim::Dynamic)
                        }
                        "stats.mean" | "stats.std" => arg_tys
                            .first()
                            .and_then(|t| t.elem_dim())
                            .map(Ty::Float)
                            .unwrap_or_else(Ty::float_dimless),
                        "parallel.map" => {
                            if let Some(Ty::Fn { ret, .. }) = arg_tys.get(1) {
                                Ty::Vec(ret.clone(), ShapeDim::Dynamic)
                            } else {
                                Ty::Vec(Box::new(Ty::float_dimless()), ShapeDim::Dynamic)
                            }
                        }
                        _ => {
                            self.diags.push(
                                Diagnostic::error(format!("unknown function `{mod_fn}`"))
                                    .with_code("E0207")
                                    .with_label(*name_span, "not found in module"),
                            );
                            Ty::Error
                        }
                    };
                }
            }
            // If struct has a callable field, invoke it
            if let Ty::Struct(ref sname) = receiver {
                if let Some(info) = self.structs.get(sname).cloned() {
                    if let Some(Ty::Fn { params, ret }) = info.fields.get(name) {
                        if let Some(&fsym) = info.field_symbols.get(name) {
                            self.record_ref(fsym, *name_span);
                        }
                        if args.len() != params.len() {
                            self.arity_error(name, params.len(), args.len(), span);
                            return Ty::Error;
                        }
                        for (i, (expected, got)) in params.iter().zip(arg_tys.iter()).enumerate() {
                            self.expect_compatible(expected, got, args[i].value.span);
                        }
                        return (**ret).clone();
                    }
                }
            }
            return match (&receiver, name.as_str()) {
                (Ty::Vec(_, _) | Ty::Str | Ty::Bytes, "len") => {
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
                (Ty::Mat(_, _, _), "shape") => {
                    self.builtin_refs.push((*name_span, "Mat.shape".into()));
                    if !args.is_empty() {
                        self.arity_error("shape", 0, args.len(), span);
                        return Ty::Error;
                    }
                    Ty::Tuple(vec![Ty::Int, Ty::Int])
                }
                (Ty::Handle(h), "axes") if h == "Figure" => {
                    self.builtin_refs.push((*name_span, "Figure.axes".into()));
                    Ty::Handle("Axes".into())
                }
                (Ty::Handle(h), "show") if h == "Figure" || h == "Axes" => {
                    self.builtin_refs.push((*name_span, format!("{h}.show")));
                    if args.len() > 1 {
                        self.arity_error("show", 1, args.len(), span);
                        return Ty::Error;
                    }
                    if let Some((arg, ty)) = args.first().zip(arg_tys.first()) {
                        if let Some(aname) = arg.name.as_deref() {
                            if aname != "block" {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "unknown named argument `{aname}` in call to `show`"
                                    ))
                                    .with_code("E0209")
                                    .with_label(arg.value.span, "expected `block`"),
                                );
                                return Ty::Error;
                            }
                        }
                        self.expect_compatible(&Ty::Bool, ty, arg.value.span);
                    }
                    Ty::Unit
                }
                (Ty::Handle(h), "size") if h == "Figure" || h == "Axes" => {
                    self.builtin_refs.push((*name_span, format!("{h}.size")));
                    if args.len() != 2 {
                        self.arity_error("size", 2, args.len(), span);
                        return Ty::Error;
                    }
                    for (arg, ty) in args.iter().zip(arg_tys.iter()) {
                        if let Some(aname) = arg.name.as_deref() {
                            if aname != "width" && aname != "height" {
                                self.diags.push(
                                    Diagnostic::error(format!(
                                        "unknown named argument `{aname}` in call to `size`"
                                    ))
                                    .with_code("E0209")
                                    .with_label(arg.value.span, "expected `width` or `height`"),
                                );
                                continue;
                            }
                        }
                        self.expect_compatible(&Ty::Int, ty, arg.value.span);
                    }
                    Ty::Unit
                }
                (
                    Ty::Handle(h),
                    "line" | "scatter" | "xlabel" | "ylabel" | "title" | "save" | "legend"
                    | "heatmap",
                ) if h == "Figure" || h == "Axes" => {
                    self.builtin_refs.push((*name_span, format!("{h}.{name}")));
                    Ty::Unit
                }
                (other, _) => {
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
        if let Ty::Fn { params, ret } = callee_ty {
            if args.len() != params.len() {
                self.arity_error("closure", params.len(), args.len(), span);
                return Ty::Error;
            }
            for (i, (expected, got)) in params.iter().zip(arg_tys.iter()).enumerate() {
                self.expect_compatible(expected, got, args[i].value.span);
            }
            return *ret;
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

    fn lookup_physical_constant(&self, name: &str) -> Ty {
        match name {
            "G" => Ty::Float(Dimension::from_ints([3, -1, -2, 0, 0, 0, 0, 0])),
            "C" => Ty::Float(Dimension::from_ints([1, 0, -1, 0, 0, 0, 0, 0])),
            "G_0" => Ty::Float(Dimension::from_ints([1, 0, -2, 0, 0, 0, 0, 0])),
            "H" | "HBAR" => Ty::Float(Dimension::from_ints([2, 1, -1, 0, 0, 0, 0, 0])),
            "K_B" => Ty::Float(Dimension::from_ints([2, 1, -2, 0, -1, 0, 0, 0])),
            "R_GAS" => Ty::Float(Dimension::from_ints([2, 1, -2, 0, -1, -1, 0, 0])),
            "E_CHARGE" => Ty::Float(Dimension::from_ints([0, 0, 1, 1, 0, 0, 0, 0])),
            _ => Ty::float_dimless(),
        }
    }

    fn expect_compatible(&mut self, expected: &Ty, got: &Ty, span: Span) {
        if *expected == Ty::Error || *got == Ty::Error {
            return;
        }
        match (expected, got) {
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
                if !n1.compatible(*n2) {
                    self.shape_mismatch_error(expected, got, span);
                }
                self.expect_compatible(e1, e2, span);
            }
            (Ty::Mat(e1, r1, c1), Ty::Mat(e2, r2, c2)) => {
                if !r1.compatible(*r2) || !c1.compatible(*c2) {
                    self.shape_mismatch_error(expected, got, span);
                }
                self.expect_compatible(e1, e2, span);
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

fn expr_always_returns(expr: &Expr) -> bool {
    match &expr.kind {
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

#[cfg(test)]
mod tests {
    use super::*;
    use sciscript_parser::parse;
    use sciscript_span::FileId;

    fn check_err_code(src: &str) -> Option<&'static str> {
        let (prog, pdiags) = parse(FileId(0), src);
        assert!(!pdiags.has_errors(), "parse failed: {:?}", pdiags);
        let (_, tdiags) = check(&prog);
        tdiags.items().first().and_then(|d| d.code)
    }

    #[test]
    fn catches_float_plus_string() {
        let src = r#"
fn main() {
    var x = 0.5
    var y = "f"
    var z = x + y
}
"#;
        assert_eq!(check_err_code(src), Some("E0204"));
    }

    #[test]
    fn catches_int_plus_float_without_cast() {
        let src = r#"
fn main() {
    let a = 1
    let b = 2.5
    let c = a + b
}
"#;
        assert_eq!(check_err_code(src), Some("E0204"));
    }

    #[test]
    fn catches_bad_comparisons_logical_and_arity() {
        assert_eq!(
            check_err_code("fn main() { let b = 1.0 == \"a\" }"),
            Some("E0204")
        );
        assert_eq!(
            check_err_code("fn main() { let b = 1 && true }"),
            Some("E0204")
        );
        assert_eq!(
            check_err_code("fn f(x: float) -> float = x\nfn main() { let y = f(1.0, 2.0) }"),
            Some("E0209")
        );
        assert_eq!(
            check_err_code("fn f(x: float) -> float = x\nfn main() { let y = f(\"bad\") }"),
            Some("E0204")
        );
        assert_eq!(
            check_err_code("fn f() -> float { let x = 1.0 }"),
            Some("E0204")
        );
    }

    #[test]
    fn catches_unit_and_shape_mismatches() {
        assert_eq!(
            check_err_code("fn main() { let bad = 10.0 [m] + 2.0 [s] }"),
            Some("E0201")
        );
        assert_eq!(
            check_err_code("fn main() { let bad = \"hi\" [m] }"),
            Some("E0200")
        );
        assert_eq!(
            check_err_code("fn main() { let A = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]\n let x = [1.0, 2.0]\n let y = A * x }"),
            Some("E0304")
        );
    }

    #[test]
    fn symbol_index_tracks_scoped_definitions_and_references() {
        let src = "fn f(x: float) -> float {\n    x + 1.0\n}\nfn main() {\n    var x = 0.5\n    let y = f(x)\n}\n";
        let (prog, _) = parse(FileId(0), src);
        let (checked, diags) = check(&prog);
        assert!(!diags.has_errors(), "{:?}", diags);

        // Find parameter `x` inside `f` (offset 5) vs local `var x` inside `main`
        let f_param_sym = checked.symbol_at(5).expect("param x");
        let f_param = checked.symbol(f_param_sym);
        assert_eq!(f_param.name, "x");
        assert_eq!(f_param.kind, SymbolKind::Parameter);
        // Should have exactly 1 reference (inside `f`), NOT the `x` inside `main`!
        assert_eq!(checked.references_of(f_param_sym).len(), 1);

        // `f` itself should be referenced once (in `f(x)`)
        let f_sym = checked.symbol_at(3).expect("fn f");
        assert_eq!(checked.symbol(f_sym).kind, SymbolKind::Function);
        assert_eq!(checked.references_of(f_sym).len(), 1);
    }

    #[test]
    fn ode_solve_checks_signatures_and_returns_ode_solution() {
        let src = r#"
use std.ode

fn rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> {
    [y[1], -25.0 * y[0]]
}

fn main() {
    let sol: OdeSolution = ode.solve(rhs, y0: [0.25, 0.0], t_span: (0.0 [s], 6.0 [s]))?
    let ts: Vec<float[s], ?> = sol.t
    let xs: Vec<float, ?> = sol.y[0]
    let x_end: float = xs[-1]
    print("${ts.len()} ${x_end}")
}
"#;
        let (prog, pdiags) = parse(FileId(0), src);
        assert!(!pdiags.has_errors(), "{:?}", pdiags);
        let (checked, tdiags) = check(&prog);
        assert!(!tdiags.has_errors(), "{:?}", tdiags);
        let sol = checked.symbols.iter().find(|s| s.name == "sol").unwrap();
        assert_eq!(sol.ty.to_string(), "OdeSolution");
    }
}
