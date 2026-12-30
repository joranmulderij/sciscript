//! Mid-level Intermediate Representation (MIR), physical unit erasure,
//! and compiler-native Forward-Mode Automatic Differentiation (dual numbers).

mod ad;
pub use ad::{AdRequestKind, synthesize_forward_ad_checked};

use std::collections::HashSet;

use indexmap::IndexMap;
use sciscript_ast::*;
use sciscript_diag::{DiagBag, Diagnostic};
use sciscript_span::Span;
use sciscript_ty::{CheckedProgram, Ty};
use sciscript_units::{UnitRegistry, UnitScale};

/// Low-level erased MIR scalar/handle types (all physical units erased to raw `F64`!).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum MirTy {
    I64,
    F64,
    Bool,
    /// Reference-counted heap object pointer (starts with `RcHeader`: Vec, Mat, Str, Tuple, Struct, `@drop` Extern).
    Ptr,
    /// Non-RC raw pointer (function pointers `FnAddr` and unmanaged `extern type` handles without `@drop`).
    RawPtr,
    Void,
}

impl MirTy {
    #[inline]
    pub fn is_rc(self) -> bool {
        matches!(self, MirTy::Ptr)
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct LocalId(pub u32);

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct BlockId(pub u32);

#[derive(Clone, Debug)]
pub struct MirModule {
    pub functions: Vec<MirFunction>,
    pub strings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct MirFunction {
    pub name: String,
    pub params: Vec<(LocalId, MirTy)>,
    pub ret_ty: MirTy,
    pub locals: Vec<MirTy>,
    pub blocks: Vec<MirBlock>,
    pub is_exported: bool,
    pub is_test: bool,
}

#[derive(Clone, Debug)]
pub struct MirBlock {
    pub id: BlockId,
    pub insts: Vec<MirInst>,
    pub term: MirTerm,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum MirBinOp {
    IAdd,
    ISub,
    IMul,
    IDiv,
    IRem,
    FAdd,
    FSub,
    FMul,
    FDiv,
    FPow,
    IEq,
    INe,
    ILt,
    ILe,
    IGt,
    IGe,
    FEq,
    FNe,
    FLt,
    FLe,
    FGt,
    FGe,
    IMin,
    IMax,
    FMin,
    FMax,
    And,
    Or,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum MirUnaryOp {
    INeg,
    FNeg,
    Not,
    I2F,
    B2F,
    F2I,
    Sin,
    Cos,
    Tan,
    Exp,
    Ln,
    Sqrt,
    Abs,
    Floor,
    Ceil,
}

#[derive(Clone, Debug)]
pub enum MirInst {
    ConstInt { dst: LocalId, val: i64 },
    ConstFloat { dst: LocalId, val: f64 },
    ConstBool { dst: LocalId, val: bool },
    ConstNull { dst: LocalId },
    Copy { dst: LocalId, src: LocalId },
    /// Identity in primal execution; zeroes tangent in Forward-Mode AD (`ad.stop_grad`).
    StopGrad { dst: LocalId, src: LocalId },
    Retain { src: LocalId },
    Release { src: LocalId },
    Unary { dst: LocalId, op: MirUnaryOp, src: LocalId },
    Binary { dst: LocalId, op: MirBinOp, lhs: LocalId, rhs: LocalId },
    /// Call another SciScript function by name.
    Call { dst: Option<LocalId>, callee: String, args: Vec<LocalId> },
    /// Call a `sciscript-rt` C-ABI runtime function by symbol name.
    RuntimeCall { dst: Option<LocalId>, symbol: String, args: Vec<LocalId>, ret_ty: MirTy },
    /// Print a static string constant from `MirModule::strings[str_id]`.
    PrintStr { str_id: u32 },
    /// Pass a static string constant `(ptr, len)` plus extra args to a runtime call
    /// (e.g. `sci_plot_new`, `sci_plot_save`, `sci_assert`).
    RuntimeCallWithStr {
        dst: Option<LocalId>,
        symbol: String,
        prefix_args: Vec<LocalId>,
        str_id: u32,
        ret_ty: MirTy,
    },
    /// Load the native function pointer address of a compiled SciScript function.
    FnAddr { dst: LocalId, name: String },
    /// Load the native function pointer address of an external C-ABI symbol (e.g. `@drop` destructor).
    ExternFnAddr { dst: LocalId, symbol: String },
    /// Inline numeric vector length read (`SciVec.len`).
    VecLen { dst: LocalId, vec: LocalId },
    /// Inline numeric vector element read (`SciVec[idx] -> f64`), supporting negative indices & bounds checks.
    VecGet { dst: LocalId, vec: LocalId, idx: LocalId },
    /// Inline numeric vector element write (`SciVec[idx] = val`).
    VecSet { vec: LocalId, idx: LocalId, val: LocalId },
    /// Inline object/string/nested-container vector length read (`SciObjVec.len`).
    ObjVecLen { dst: LocalId, vec: LocalId },
    /// Inline object/string/nested-container vector element read (`SciObjVec[idx] -> ptr`),
    /// retaining the element inline when `is_rc` is true.
    ObjVecGet { dst: LocalId, vec: LocalId, idx: LocalId, is_rc: bool },
    /// Inline matrix row count read (`SciMat.rows`).
    MatRows { dst: LocalId, mat: LocalId },
    /// Inline matrix column count read (`SciMat.cols`).
    MatCols { dst: LocalId, mat: LocalId },
    /// Inline matrix element read (`SciMat[row, col] -> f64`), supporting negative indices & bounds checks.
    MatGet { dst: LocalId, mat: LocalId, row: LocalId, col: LocalId },
    /// Inline matrix element write (`SciMat[row, col] = val`).
    MatSet { mat: LocalId, row: LocalId, col: LocalId, val: LocalId },
    /// Inline scalar tuple/struct/enum slot read (`F64`, `I64`, `Bool`, `RawPtr`) at constant index.
    TupleGetScalar { dst: LocalId, tup: LocalId, idx: u32, ty: MirTy },
    /// Inline RC-managed pointer tuple/struct/enum slot read at constant index (returns +1 owned ptr).
    TupleGetPtr { dst: LocalId, tup: LocalId, idx: u32 },
    /// Inline scalar tuple/struct/enum slot write (`F64`, `I64`, `Bool`, `RawPtr`) at constant index.
    TupleSetScalar { tup: LocalId, idx: u32, val: LocalId, ty: MirTy },
    /// Branchless conditional selection (`cond ? then_val : else_val`).
    Select { dst: LocalId, cond: LocalId, then_val: LocalId, else_val: LocalId },
    /// Cold runtime equality check used for fused broadcast shape verification (`kind`: 0=vec len, 1=mat rows, 2=mat cols).
    CheckEq { lhs: LocalId, rhs: LocalId, kind: u8 },
}

#[derive(Clone, Debug)]
pub enum MirTerm {
    Return(Option<LocalId>),
    Jump(BlockId),
    Branch {
        cond: LocalId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
}

#[derive(Copy, Clone)]
enum MatAxisLowered {
    Scalar(LocalId),
    Range((LocalId, LocalId, LocalId, LocalId, LocalId)),
    Indices(LocalId),
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum BroadcastKind {
    Vec,
    Mat,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ReduceOp {
    Sum,
    Min,
    Max,
}

#[derive(Copy, Clone)]
enum BroadcastUnaryOp {
    Neg,
    Sin,
    Cos,
    Tan,
    Exp,
    Ln,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Log10,
}

enum BroadcastNode {
    Leaf(LocalId),
    Scalar(LocalId, Option<f64>),
    Unary {
        op: BroadcastUnaryOp,
        child: Box<BroadcastNode>,
    },
    Binary {
        op: MirBinOp,
        lhs: Box<BroadcastNode>,
        rhs: Box<BroadcastNode>,
    },
}

fn const_f64_expr(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Int(n) => Some(*n as f64),
        ExprKind::Float(f) => Some(*f),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => const_f64_expr(inner).map(|v| -v),
        _ => None,
    }
}

fn is_float_cmp_op(op: MirBinOp) -> bool {
    matches!(
        op,
        MirBinOp::FEq
            | MirBinOp::FNe
            | MirBinOp::FLt
            | MirBinOp::FLe
            | MirBinOp::FGt
            | MirBinOp::FGe
    )
}

fn is_matching_numeric_container(ty: &Ty, kind: BroadcastKind) -> bool {
    match kind {
        BroadcastKind::Vec => matches!(ty, Ty::Vec(e, _) if e.is_numeric()),
        BroadcastKind::Mat => matches!(ty, Ty::Mat(e, _, _) if e.is_numeric()),
    }
}

fn is_matching_broadcast_container(ty: &Ty, kind: BroadcastKind) -> bool {
    match kind {
        BroadcastKind::Vec => matches!(ty, Ty::Vec(e, _) if e.is_numeric() || **e == Ty::Bool),
        BroadcastKind::Mat => matches!(ty, Ty::Mat(e, _, _) if e.is_numeric() || **e == Ty::Bool),
    }
}

fn broadcast_bin_op(op: BinaryOp, lt: &Ty, rt: &Ty, kind: BroadcastKind) -> Option<MirBinOp> {
    if is_matching_numeric_container(lt, kind) && is_matching_numeric_container(rt, kind) {
        match op {
            BinaryOp::Add | BinaryOp::DotAdd => Some(MirBinOp::FAdd),
            BinaryOp::Sub | BinaryOp::DotSub => Some(MirBinOp::FSub),
            BinaryOp::DotMul => Some(MirBinOp::FMul),
            BinaryOp::DotDiv => Some(MirBinOp::FDiv),
            BinaryOp::DotPow => Some(MirBinOp::FPow),
            BinaryOp::DotEq => Some(MirBinOp::FEq),
            BinaryOp::DotNe => Some(MirBinOp::FNe),
            BinaryOp::DotLt => Some(MirBinOp::FLt),
            BinaryOp::DotLe => Some(MirBinOp::FLe),
            BinaryOp::DotGt => Some(MirBinOp::FGt),
            BinaryOp::DotGe => Some(MirBinOp::FGe),
            _ => None,
        }
    } else if (is_matching_numeric_container(lt, kind) && rt.is_numeric())
        || (lt.is_numeric() && is_matching_numeric_container(rt, kind))
    {
        match op {
            BinaryOp::Mul | BinaryOp::DotMul => Some(MirBinOp::FMul),
            BinaryOp::Div | BinaryOp::DotDiv => Some(MirBinOp::FDiv),
            BinaryOp::DotAdd => Some(MirBinOp::FAdd),
            BinaryOp::DotSub => Some(MirBinOp::FSub),
            BinaryOp::DotPow => Some(MirBinOp::FPow),
            BinaryOp::DotEq => Some(MirBinOp::FEq),
            BinaryOp::DotNe => Some(MirBinOp::FNe),
            BinaryOp::DotLt => Some(MirBinOp::FLt),
            BinaryOp::DotLe => Some(MirBinOp::FLe),
            BinaryOp::DotGt => Some(MirBinOp::FGt),
            BinaryOp::DotGe => Some(MirBinOp::FGe),
            _ => None,
        }
    } else if (is_matching_broadcast_container(lt, kind) && is_matching_broadcast_container(rt, kind))
        || (is_matching_broadcast_container(lt, kind) && (rt.is_numeric() || *rt == Ty::Bool))
        || ((lt.is_numeric() || *lt == Ty::Bool) && is_matching_broadcast_container(rt, kind))
    {
        match op {
            BinaryOp::DotEq => Some(MirBinOp::FEq),
            BinaryOp::DotNe => Some(MirBinOp::FNe),
            BinaryOp::DotLt => Some(MirBinOp::FLt),
            BinaryOp::DotLe => Some(MirBinOp::FLe),
            BinaryOp::DotGt => Some(MirBinOp::FGt),
            BinaryOp::DotGe => Some(MirBinOp::FGe),
            _ => None,
        }
    } else {
        None
    }
}

fn broadcast_call_op<'a>(
    callee: &Expr,
    args: &'a [CallArg],
    broadcast: bool,
) -> Option<(BroadcastUnaryOp, &'a Expr)> {
    if !broadcast || args.len() != 1 {
        return None;
    }
    if let ExprKind::Ident(name) = &callee.kind {
        let op = match name.as_str() {
            "sin" => BroadcastUnaryOp::Sin,
            "cos" => BroadcastUnaryOp::Cos,
            "tan" => BroadcastUnaryOp::Tan,
            "exp" => BroadcastUnaryOp::Exp,
            "ln" => BroadcastUnaryOp::Ln,
            "sqrt" => BroadcastUnaryOp::Sqrt,
            "abs" => BroadcastUnaryOp::Abs,
            "floor" => BroadcastUnaryOp::Floor,
            "ceil" => BroadcastUnaryOp::Ceil,
            "log10" => BroadcastUnaryOp::Log10,
            _ => return None,
        };
        return Some((op, &args[0].value));
    }
    None
}

// ============================================================================
// AST + CheckedProgram -> MIR Lowering (Package-Agnostic, Unit-Erased, AD Pass)
// ============================================================================

#[derive(Clone)]
struct LoweredFnSig {
    mir_name: String,
    params: Vec<Param>,
    param_tys: Vec<Ty>,
    ret_ty: Ty,
    /// If `Some(sym)`, this is an `extern "C" fn` lowered directly to `MirInst::RuntimeCall`.
    extern_symbol: Option<String>,
    /// Whether this signature originated from an external `.sci` package (so default expr spans belong to that package).
    from_pkg: bool,
    /// Canonical package name if `from_pkg` is true.
    pkg_name: Option<String>,
    /// True for static/associated `impl` methods without a `self` receiver.
    is_static: bool,
}

pub fn lower_program(prog: &Program, checked: &CheckedProgram) -> MirModule {
    lower_program_with_packages(prog, checked, &[])
}

pub fn lower_program_checked(prog: &Program, checked: &CheckedProgram) -> (MirModule, DiagBag) {
    lower_program_with_packages_checked(prog, checked, &[])
}

pub fn lower_program_with_packages(
    prog: &Program,
    checked: &CheckedProgram,
    packages: &[PackageSource],
) -> MirModule {
    lower_program_with_packages_checked(prog, checked, packages).0
}

pub fn lower_program_with_packages_checked(
    prog: &Program,
    checked: &CheckedProgram,
    packages: &[PackageSource],
) -> (MirModule, DiagBag) {
    let mut ctx = LowerCtx {
        checked,
        strings: Vec::new(),
        functions: Vec::new(),
        ad_requests: Vec::new(),
        diags: DiagBag::new(),
        user_fns: IndexMap::new(),
        pkg_fns: IndexMap::new(),
        pkg_private_fns: IndexMap::new(),
        pkg_imported_fns: IndexMap::new(),
        pkg_imported_consts: IndexMap::new(),
        pkg_module_aliases: IndexMap::new(),
        method_fns: IndexMap::new(),
        module_consts: IndexMap::new(),
        imported_fns: IndexMap::new(),
        imported_consts: IndexMap::new(),
        user_consts: IndexMap::new(),
        struct_defaults: IndexMap::new(),
        cur_pkg: None,
        in_pkg_expr: false,
        units: UnitRegistry::new(),
        generic_fn_decls: IndexMap::new(),
        monomorphized_sigs: IndexMap::new(),
    };

    // 1. Register all package declarations (`extern fn`, `pub fn`, private `fn`, `impl` methods, `const`)
    for pkg in packages {
        let mod_info = checked.modules.get(&pkg.name);
        let mut priv_map: IndexMap<String, LoweredFnSig> = IndexMap::new();

        for item in &pkg.program.items {
            match &item.kind {
                ItemKind::ExternFn(ef) => {
                    let param_tys: Vec<Ty> = ef
                        .params
                        .iter()
                        .map(|p| resolve_ast_ty_for_mir(&p.ty, checked))
                        .collect();
                    let ret_ty = ef
                        .ret_ty
                        .as_ref()
                        .map(|t| resolve_ast_ty_for_mir(t, checked))
                        .unwrap_or(Ty::Unit);
                    let sig = LoweredFnSig {
                        mir_name: ef.symbol.clone(),
                        params: ef.params.clone(),
                        param_tys,
                        ret_ty,
                        extern_symbol: Some(ef.symbol.clone()),
                        from_pkg: true,
                        pkg_name: Some(pkg.name.clone()),
                        is_static: false,
                    };
                    priv_map.insert(ef.name.clone(), sig.clone());
                    if item.is_pub {
                        ctx.pkg_fns.insert((pkg.name.clone(), ef.name.clone()), sig);
                    }
                }
                ItemKind::Fn(f) if !item.attrs.iter().any(|a| a.name == "test") => {
                    let mir_name = format!("__pkg_{}__{}", pkg.name, f.name);
                    let (param_tys, ret_ty) = mod_info
                        .and_then(|m| m.functions.get(&f.name))
                        .map(|c| {
                            (
                                c.params.iter().map(|p| p.ty.clone()).collect(),
                                c.ret.clone(),
                            )
                        })
                        .unwrap_or_else(|| {
                            (
                                f.params
                                    .iter()
                                    .map(|p| resolve_ast_ty_for_mir(&p.ty, checked))
                                    .collect(),
                                f.ret_ty
                                    .as_ref()
                                    .map(|t| resolve_ast_ty_for_mir(t, checked))
                                    .unwrap_or(Ty::Unit),
                            )
                        });
                    let sig = LoweredFnSig {
                        mir_name: mir_name.clone(),
                        params: f.params.clone(),
                        param_tys,
                        ret_ty,
                        extern_symbol: None,
                        from_pkg: true,
                        pkg_name: Some(pkg.name.clone()),
                        is_static: false,
                    };
                    if has_type_generics(f) {
                        ctx.generic_fn_decls.insert(mir_name, f.clone());
                    }
                    priv_map.insert(f.name.clone(), sig.clone());
                    if item.is_pub {
                        ctx.pkg_fns.insert((pkg.name.clone(), f.name.clone()), sig);
                    }
                }
                ItemKind::Const(c) => {
                    let cty = mod_info
                        .and_then(|m| m.consts.get(&c.name))
                        .map(|ci| ci.ty.clone())
                        .unwrap_or_else(|| resolve_ast_ty_for_mir(&c.ty, checked));
                    ctx.module_consts
                        .insert((pkg.name.clone(), c.name.clone()), (c.value.clone(), cty));
                }
                ItemKind::Struct(s) => {
                    let mut defs = IndexMap::new();
                    for f in &s.fields {
                        if let Some(def) = &f.default {
                            defs.insert(f.name.clone(), (def.clone(), Some(pkg.name.clone())));
                        }
                    }
                    if !defs.is_empty() {
                        ctx.struct_defaults.insert(s.name.clone(), defs);
                    }
                }
                ItemKind::Impl(imp) => {
                    let impl_has_type_generics = imp
                        .generics
                        .iter()
                        .any(|g| matches!(g.kind, GenericParamKind::Type));
                    if let TypeKind::Path { name: tname, args: targs } = &imp.target_ty.kind {
                        let impl_key = if impl_has_type_generics || targs.is_empty() {
                            tname.clone()
                        } else {
                            let arg_strs: Vec<String> = targs
                                .iter()
                                .filter_map(|a| match a {
                                    TypeArg::Type(t) => Some(resolve_ast_ty_for_mir(t, checked).to_string()),
                                    _ => None,
                                })
                                .collect();
                            if arg_strs.is_empty() {
                                tname.clone()
                            } else {
                                format!("{tname}<{}>", arg_strs.join(", "))
                            }
                        };
                        let sanitized_key = sanitize_mir_sym(&impl_key);
                        for m in &imp.methods {
                            let mir_name = format!("__method_{sanitized_key}__{}", m.name);
                            let has_self = m.params.first().is_some_and(|p| p.name == "self");
                            let params_no_self: Vec<Param> = m
                                .params
                                .iter()
                                .enumerate()
                                .filter(|(i, p)| !(*i == 0 && p.name == "self"))
                                .map(|(_, p)| p.clone())
                                .collect();
                            let (param_tys, ret_ty) = checked
                                .lookup_method(&impl_key, &m.name)
                                .or_else(|| checked.lookup_method(tname, &m.name))
                                .map(|c| {
                                    (
                                        c.params.iter().map(|p| p.ty.clone()).collect(),
                                        c.ret.clone(),
                                    )
                                })
                                .unwrap_or_else(|| {
                                    (
                                        params_no_self
                                            .iter()
                                            .map(|p| resolve_ast_ty_for_mir(&p.ty, checked))
                                            .collect(),
                                        m.ret_ty
                                            .as_ref()
                                            .map(|t| resolve_ast_ty_for_mir(t, checked))
                                            .unwrap_or(Ty::Unit),
                                    )
                                });
                            if impl_has_type_generics || has_type_generics(m) {
                                let mut decl = m.clone();
                                let mut combined = imp.generics.clone();
                                combined.extend(decl.generics.clone());
                                decl.generics = combined;
                                ctx.generic_fn_decls.insert(mir_name.clone(), decl);
                            }
                            ctx.method_fns.insert(
                                (impl_key.clone(), m.name.clone()),
                                LoweredFnSig {
                                    mir_name,
                                    params: params_no_self,
                                    param_tys,
                                    ret_ty,
                                    extern_symbol: None,
                                    from_pkg: true,
                                    pkg_name: Some(pkg.name.clone()),
                                    is_static: !has_self,
                                },
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        ctx.pkg_private_fns.insert(pkg.name.clone(), priv_map);
    }

    // 1b. Resolve each package's own `use` imports (aliases, imported fns, imported consts)
    for pkg in packages {
        let mut p_imp_fns: IndexMap<String, LoweredFnSig> = IndexMap::new();
        let mut p_imp_consts: IndexMap<String, (Expr, Ty, String)> = IndexMap::new();
        let mut p_aliases: IndexMap<String, String> = IndexMap::new();
        for item in &pkg.program.items {
            if let ItemKind::Use(u) = &item.kind {
                for target_pkg in packages {
                    let mut direct: Vec<(String, String)> = Vec::new();
                    let exact_mod = target_pkg.path == u.path
                        || (u.path.len() == 1
                            && target_pkg.name == u.path[0]
                            && target_pkg.path.first().map(String::as_str) != Some("std"));
                    let single_item = (u.path.len() == target_pkg.path.len() + 1
                        && u.path[..target_pkg.path.len()] == target_pkg.path[..])
                        || (u.path.len() == 2
                            && target_pkg.name == u.path[0]
                            && target_pkg.path.first().map(String::as_str) != Some("std"));
                    if exact_mod {
                        if let Some(list) = &u.imports {
                            for item_name in list {
                                if item_name == "self" {
                                    let local = u
                                        .alias
                                        .clone()
                                        .unwrap_or_else(|| target_pkg.name.clone());
                                    p_aliases.insert(local, target_pkg.name.clone());
                                } else {
                                    direct.push((item_name.clone(), item_name.clone()));
                                }
                            }
                        } else {
                            let local = u
                                .alias
                                .clone()
                                .unwrap_or_else(|| target_pkg.name.clone());
                            p_aliases.insert(local, target_pkg.name.clone());
                        }
                    } else if single_item {
                        if let Some(last) = u.path.last() {
                            let local = u.alias.clone().unwrap_or_else(|| last.clone());
                            direct.push((last.clone(), local));
                        }
                    }
                    for (item_name, local_name) in direct {
                        if let Some(sig) = ctx
                            .pkg_fns
                            .get(&(target_pkg.name.clone(), item_name.clone()))
                            .cloned()
                        {
                            p_imp_fns.insert(local_name.clone(), sig);
                        }
                        if let Some((cexpr, cty)) = ctx
                            .module_consts
                            .get(&(target_pkg.name.clone(), item_name))
                            .cloned()
                        {
                            p_imp_consts
                                .insert(local_name, (cexpr, cty, target_pkg.name.clone()));
                        }
                    }
                }
            }
        }
        ctx.pkg_imported_fns.insert(pkg.name.clone(), p_imp_fns);
        ctx.pkg_imported_consts
            .insert(pkg.name.clone(), p_imp_consts);
        ctx.pkg_module_aliases.insert(pkg.name.clone(), p_aliases);
    }

    // 2. Register user program functions, extern fns, impl methods, and direct `use` imports
    for item in &prog.items {
        match &item.kind {
            ItemKind::Use(u) => {
                // Match `use pkg.{f1, f2}` or `use pkg.f1` (with optional `as alias`)
                for pkg in packages {
                    let mut direct: Vec<(String, String)> = Vec::new();
                    if pkg.path == u.path {
                        if let Some(list) = &u.imports {
                            for item_name in list {
                                if item_name != "self" {
                                    direct.push((item_name.clone(), item_name.clone()));
                                }
                            }
                        }
                    } else if u.path.len() == pkg.path.len() + 1
                        && u.path[..pkg.path.len()] == pkg.path[..]
                    {
                        if let Some(last) = u.path.last() {
                            let local = u.alias.clone().unwrap_or_else(|| last.clone());
                            direct.push((last.clone(), local));
                        }
                    }
                    for (item_name, local_name) in direct {
                        if let Some(sig) = ctx.pkg_fns.get(&(pkg.name.clone(), item_name.clone())).cloned() {
                            ctx.imported_fns.insert(local_name.clone(), sig);
                        }
                        if let Some((cexpr, cty)) = ctx.module_consts.get(&(pkg.name.clone(), item_name)).cloned() {
                            ctx.imported_consts.insert(local_name, (cexpr, cty, pkg.name.clone()));
                        }
                    }
                }
            }
            ItemKind::Fn(f) => {
                let info = checked.functions.get(&f.name);
                let param_tys = info
                    .map(|i| i.params.iter().map(|(_, t)| t.clone()).collect())
                    .unwrap_or_else(|| {
                        f.params
                            .iter()
                            .map(|p| resolve_ast_ty_for_mir(&p.ty, checked))
                            .collect()
                    });
                let ret_ty = info
                    .map(|i| i.ret.clone())
                    .unwrap_or_else(|| {
                        f.ret_ty
                            .as_ref()
                            .map(|t| resolve_ast_ty_for_mir(t, checked))
                            .unwrap_or(Ty::Unit)
                    });
                if has_type_generics(f) {
                    ctx.generic_fn_decls.insert(f.name.clone(), f.clone());
                }
                ctx.user_fns.insert(
                    f.name.clone(),
                    LoweredFnSig {
                        mir_name: f.name.clone(),
                        params: f.params.clone(),
                        param_tys,
                        ret_ty,
                        extern_symbol: None,
                        from_pkg: false,
                        pkg_name: None,
                        is_static: false,
                    },
                );
            }
            ItemKind::ExternFn(ef) => {
                let info = checked.extern_fns.get(&ef.name);
                let param_tys = info
                    .map(|c| c.params.iter().map(|p| p.ty.clone()).collect())
                    .unwrap_or_else(|| {
                        ef.params
                            .iter()
                            .map(|p| resolve_ast_ty_for_mir(&p.ty, checked))
                            .collect()
                    });
                let ret_ty = info
                    .map(|c| c.ret.clone())
                    .unwrap_or_else(|| {
                        ef.ret_ty
                            .as_ref()
                            .map(|t| resolve_ast_ty_for_mir(t, checked))
                            .unwrap_or(Ty::Unit)
                    });
                ctx.user_fns.insert(
                    ef.name.clone(),
                    LoweredFnSig {
                        mir_name: ef.symbol.clone(),
                        params: ef.params.clone(),
                        param_tys,
                        ret_ty,
                        extern_symbol: Some(ef.symbol.clone()),
                        from_pkg: false,
                        pkg_name: None,
                        is_static: false,
                    },
                );
            }
            ItemKind::Const(c) => {
                let cty = resolve_ast_ty_for_mir(&c.ty, checked);
                ctx.user_consts
                    .insert(c.name.clone(), (c.value.clone(), cty));
            }
            ItemKind::Struct(s) => {
                let mut defs = IndexMap::new();
                for f in &s.fields {
                    if let Some(def) = &f.default {
                        defs.insert(f.name.clone(), (def.clone(), None));
                    }
                }
                if !defs.is_empty() {
                    ctx.struct_defaults.insert(s.name.clone(), defs);
                }
            }
            ItemKind::Impl(imp) => {
                let impl_has_type_generics = imp
                    .generics
                    .iter()
                    .any(|g| matches!(g.kind, GenericParamKind::Type));
                if let TypeKind::Path { name: tname, args: targs } = &imp.target_ty.kind {
                    let impl_key = if impl_has_type_generics || targs.is_empty() {
                        tname.clone()
                    } else {
                        let arg_strs: Vec<String> = targs
                            .iter()
                            .filter_map(|a| match a {
                                TypeArg::Type(t) => Some(resolve_ast_ty_for_mir(t, checked).to_string()),
                                _ => None,
                            })
                            .collect();
                        if arg_strs.is_empty() {
                            tname.clone()
                        } else {
                            format!("{tname}<{}>", arg_strs.join(", "))
                        }
                    };
                    let sanitized_key = sanitize_mir_sym(&impl_key);
                    for m in &imp.methods {
                        let mir_name = format!("__method_{sanitized_key}__{}", m.name);
                        let has_self = m.params.first().is_some_and(|p| p.name == "self");
                        let params_no_self: Vec<Param> = m
                            .params
                            .iter()
                            .enumerate()
                            .filter(|(i, p)| !(*i == 0 && p.name == "self"))
                            .map(|(_, p)| p.clone())
                            .collect();
                        let (param_tys, ret_ty) = checked
                            .lookup_method(&impl_key, &m.name)
                            .or_else(|| checked.lookup_method(tname, &m.name))
                            .map(|c| {
                                (
                                    c.params.iter().map(|p| p.ty.clone()).collect(),
                                    c.ret.clone(),
                                )
                            })
                            .unwrap_or_else(|| {
                                (
                                    params_no_self
                                        .iter()
                                        .map(|p| resolve_ast_ty_for_mir(&p.ty, checked))
                                        .collect(),
                                    m.ret_ty
                                        .as_ref()
                                        .map(|t| resolve_ast_ty_for_mir(t, checked))
                                        .unwrap_or(Ty::Unit),
                                )
                            });
                        if impl_has_type_generics || has_type_generics(m) {
                            let mut decl = m.clone();
                            let mut combined = imp.generics.clone();
                            combined.extend(decl.generics.clone());
                            decl.generics = combined;
                            ctx.generic_fn_decls.insert(mir_name.clone(), decl);
                        }
                        ctx.method_fns.insert(
                            (impl_key.clone(), m.name.clone()),
                            LoweredFnSig {
                                mir_name,
                                params: params_no_self,
                                param_tys,
                                ret_ty,
                                extern_symbol: None,
                                from_pkg: false,
                                pkg_name: None,
                                is_static: !has_self,
                            },
                        );
                    }
                }
            }
            _ => {}
        }
    }

    // 3. Lower package functions & impl methods into regular MIR functions
    for pkg in packages {
        ctx.cur_pkg = Some(pkg.name.clone());
        ctx.in_pkg_expr = true;
        for item in &pkg.program.items {
            match &item.kind {
                ItemKind::Fn(f) if !item.attrs.iter().any(|a| a.name == "test") => {
                    if has_type_generics(f) {
                        continue;
                    }
                    let sig = ctx
                        .pkg_private_fns
                        .get(&pkg.name)
                        .and_then(|m| m.get(&f.name))
                        .cloned();
                    if let Some(s) = sig {
                        let mir_fn = ctx.lower_fn_with_sig(
                            f,
                            &s.mir_name,
                            None,
                            &s.param_tys,
                            &s.ret_ty,
                            false,
                            false,
                        );
                        ctx.functions.push(mir_fn);
                    }
                }
                ItemKind::Impl(imp) => {
                    if let TypeKind::Path { name: tname, .. } = &imp.target_ty.kind {
                        let impl_has_type_generics = imp
                            .generics
                            .iter()
                            .any(|g| matches!(g.kind, GenericParamKind::Type));
                        let self_ty = resolve_impl_self_ty(tname, checked);
                        for m in &imp.methods {
                            if impl_has_type_generics || has_type_generics(m) {
                                continue;
                            }
                            if let Some(s) =
                                ctx.method_fns.get(&(tname.clone(), m.name.clone())).cloned()
                            {
                                let self_param = if s.is_static {
                                    None
                                } else {
                                    Some(self_ty.clone())
                                };
                                let mir_fn = ctx.lower_fn_with_sig(
                                    m,
                                    &s.mir_name,
                                    self_param,
                                    &s.param_tys,
                                    &s.ret_ty,
                                    false,
                                    false,
                                );
                                ctx.functions.push(mir_fn);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    ctx.cur_pkg = None;
    ctx.in_pkg_expr = false;

    // 4. Lower every top-level user function & user impl method
    for item in &prog.items {
        match &item.kind {
            ItemKind::Fn(f) => {
                if has_type_generics(f) {
                    continue;
                }
                let is_test = item.attrs.iter().any(|a| a.name == "test");
                let is_exported = f.name == "main" || is_test || item.is_pub;
                let mir_fn = ctx.lower_fn(f, is_exported, is_test);
                ctx.functions.push(mir_fn);
            }
            ItemKind::Impl(imp) => {
                let impl_has_type_generics = imp
                    .generics
                    .iter()
                    .any(|g| matches!(g.kind, GenericParamKind::Type));
                if let TypeKind::Path { name: tname, args: targs } = &imp.target_ty.kind {
                    let impl_key = if impl_has_type_generics || targs.is_empty() {
                        tname.clone()
                    } else {
                        let arg_strs: Vec<String> = targs
                            .iter()
                            .filter_map(|a| match a {
                                TypeArg::Type(t) => Some(resolve_ast_ty_for_mir(t, checked).to_string()),
                                _ => None,
                            })
                            .collect();
                        if arg_strs.is_empty() {
                            tname.clone()
                        } else {
                            format!("{tname}<{}>", arg_strs.join(", "))
                        }
                    };
                    let self_ty = resolve_impl_self_ty(&impl_key, checked);
                    for m in &imp.methods {
                        if impl_has_type_generics || has_type_generics(m) {
                            continue;
                        }
                        if let Some(s) =
                            ctx.method_fns.get(&(impl_key.clone(), m.name.clone())).cloned()
                        {
                            let self_param = if s.is_static {
                                None
                            } else {
                                Some(self_ty.clone())
                            };
                            let mir_fn = ctx.lower_fn_with_sig(
                                m,
                                &s.mir_name,
                                self_param,
                                &s.param_tys,
                                &s.ret_ty,
                                false,
                                false,
                            );
                            ctx.functions.push(mir_fn);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 5. Run interprocedural Forward-Mode Automatic Differentiation MIR pass for every AD request!
    let ad_reqs = std::mem::take(&mut ctx.ad_requests);
    ad::run_ad_pass(&mut ctx.functions, ad_reqs, &mut ctx.diags);

    // 6. Insert deterministic reference counting (`Retain` / `Release`) across all MIR functions.
    for func in &mut ctx.functions {
        insert_rc_pass(func);
    }

    (
        MirModule {
            functions: ctx.functions,
            strings: ctx.strings,
        },
        ctx.diags,
    )
}

fn resolve_ast_ty_for_mir(ty: &TypeExpr, checked: &CheckedProgram) -> Ty {
    match &ty.kind {
        TypeKind::Unit { inner, .. } => resolve_ast_ty_for_mir(inner, checked),
        TypeKind::Tuple(elems) if elems.is_empty() => Ty::Unit,
        TypeKind::Tuple(elems) => Ty::Tuple(
            elems
                .iter()
                .map(|e| resolve_ast_ty_for_mir(e, checked))
                .collect(),
        ),
        TypeKind::Fn { params, ret } => {
            let ps: Vec<Ty> = params
                .iter()
                .map(|p| resolve_ast_ty_for_mir(p, checked))
                .collect();
            let pm = vec![false; ps.len()];
            Ty::Fn {
                params: ps,
                param_muts: pm,
                ret: Box::new(resolve_ast_ty_for_mir(ret, checked)),
            }
        }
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
                        TypeArg::Type(t) => Some(resolve_ast_ty_for_mir(t, checked)),
                        _ => None,
                    })
                    .unwrap_or_else(Ty::float_dimless);
                Ty::Vec(Box::new(elem), sciscript_ty::ShapeDim::Dynamic)
            }
            "Mat" => {
                let elem = args
                    .first()
                    .and_then(|a| match a {
                        TypeArg::Type(t) => Some(resolve_ast_ty_for_mir(t, checked)),
                        _ => None,
                    })
                    .unwrap_or_else(Ty::float_dimless);
                Ty::Mat(
                    Box::new(elem),
                    sciscript_ty::ShapeDim::Dynamic,
                    sciscript_ty::ShapeDim::Dynamic,
                )
            }
            "Option" => {
                let inner = args
                    .first()
                    .and_then(|a| match a {
                        TypeArg::Type(t) => Some(resolve_ast_ty_for_mir(t, checked)),
                        _ => None,
                    })
                    .unwrap_or(Ty::Unit);
                Ty::Option(Box::new(inner))
            }
            "Result" => {
                let ok = args
                    .first()
                    .and_then(|a| match a {
                        TypeArg::Type(t) => Some(resolve_ast_ty_for_mir(t, checked)),
                        _ => None,
                    })
                    .unwrap_or(Ty::Unit);
                let err = args
                    .get(1)
                    .and_then(|a| match a {
                        TypeArg::Type(t) => Some(resolve_ast_ty_for_mir(t, checked)),
                        _ => None,
                    })
                    .unwrap_or(Ty::Str);
                Ty::Result(Box::new(ok), Box::new(err))
            }
            other => {
                let canonical = other.rsplit('.').next().unwrap_or(other);
                if checked.structs.contains_key(canonical) {
                    Ty::Struct(canonical.to_string())
                } else if checked.enums.contains_key(canonical) {
                    Ty::Enum(canonical.to_string())
                } else {
                    Ty::Handle(canonical.to_string())
                }
            }
        },
    }
}

struct LowerCtx<'a> {
    checked: &'a CheckedProgram,
    strings: Vec<String>,
    functions: Vec<MirFunction>,
    ad_requests: Vec<(AdRequestKind, String, String, Span)>,
    diags: DiagBag,
    user_fns: IndexMap<String, LoweredFnSig>,
    pkg_fns: IndexMap<(String, String), LoweredFnSig>,
    pkg_private_fns: IndexMap<String, IndexMap<String, LoweredFnSig>>,
    pkg_imported_fns: IndexMap<String, IndexMap<String, LoweredFnSig>>,
    pkg_imported_consts: IndexMap<String, IndexMap<String, (Expr, Ty, String)>>,
    pkg_module_aliases: IndexMap<String, IndexMap<String, String>>,
    method_fns: IndexMap<(String, String), LoweredFnSig>,
    module_consts: IndexMap<(String, String), (Expr, Ty)>,
    imported_fns: IndexMap<String, LoweredFnSig>,
    imported_consts: IndexMap<String, (Expr, Ty, String)>,
    user_consts: IndexMap<String, (Expr, Ty)>,
    struct_defaults: IndexMap<String, IndexMap<String, (Expr, Option<String>)>>,
    cur_pkg: Option<String>,
    in_pkg_expr: bool,
    units: UnitRegistry,
    /// Generic function ASTs (those with `GenericParamKind::Type` params), keyed by base `mir_name`.
    generic_fn_decls: IndexMap<String, FnDecl>,
    /// Cache of already-monomorphized generic functions, keyed by mangled `mir_name`.
    monomorphized_sigs: IndexMap<String, LoweredFnSig>,
}

fn has_type_generics(f: &FnDecl) -> bool {
    f.generics
        .iter()
        .any(|g| matches!(g.kind, GenericParamKind::Type))
}

fn sanitize_mir_sym(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn resolve_impl_self_ty(tname: &str, checked: &CheckedProgram) -> Ty {
    match tname {
        "float" => Ty::float_dimless(),
        "int" => Ty::Int,
        "bool" => Ty::Bool,
        "str" => Ty::Str,
        _ if checked.structs.contains_key(tname) => Ty::Struct(tname.to_owned()),
        _ if checked.enums.contains_key(tname) => Ty::Enum(tname.to_owned()),
        _ => Ty::Handle(tname.to_owned()),
    }
}

fn ty_impl_key_for_mir(ty: &Ty) -> Option<String> {
    match ty {
        Ty::Struct(s) | Ty::Enum(s) => Some(s.clone()),
        Ty::Handle(h) if !h.starts_with("mod:") && !h.starts_with("type:") => Some(h.clone()),
        Ty::Float(_) | Ty::DimFloat(_) => Some("float".into()),
        Ty::Int => Some("int".into()),
        Ty::Bool => Some("bool".into()),
        Ty::Str => Some("str".into()),
        _ => None,
    }
}

fn subst_ty(ty: &Ty, subst: &IndexMap<String, Ty>) -> Ty {
    if subst.is_empty() {
        return ty.clone();
    }
    match ty {
        Ty::TypeParam(name) => subst.get(name).cloned().unwrap_or_else(|| ty.clone()),
        Ty::Vec(elem, d) => Ty::Vec(Box::new(subst_ty(elem, subst)), d.clone()),
        Ty::Mat(elem, r, c) => Ty::Mat(Box::new(subst_ty(elem, subst)), r.clone(), c.clone()),
        Ty::Option(inner) => Ty::Option(Box::new(subst_ty(inner, subst))),
        Ty::Result(ok, err) => {
            Ty::Result(Box::new(subst_ty(ok, subst)), Box::new(subst_ty(err, subst)))
        }
        Ty::Tuple(elems) => Ty::Tuple(elems.iter().map(|e| subst_ty(e, subst)).collect()),
        Ty::Fn {
            params,
            param_muts,
            ret,
        } => Ty::Fn {
            params: params.iter().map(|p| subst_ty(p, subst)).collect(),
            param_muts: param_muts.clone(),
            ret: Box::new(subst_ty(ret, subst)),
        },
        Ty::Struct(name) => {
            if let Some((base, args)) = sciscript_ty::split_generic_name(name) {
                let mut changed = false;
                let new_args: Vec<String> = args
                    .iter()
                    .map(|a| {
                        if let Some(sub) = subst.get(*a) {
                            changed = true;
                            sub.to_string()
                        } else {
                            a.to_string()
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
            if let Some((base, args)) = sciscript_ty::split_generic_name(name) {
                let mut changed = false;
                let new_args: Vec<String> = args
                    .iter()
                    .map(|a| {
                        if let Some(sub) = subst.get(*a) {
                            changed = true;
                            sub.to_string()
                        } else {
                            a.to_string()
                        }
                    })
                    .collect();
                if changed {
                    return Ty::Enum(format!("{base}<{}>", new_args.join(", ")));
                }
            }
            ty.clone()
        }
        _ => ty.clone(),
    }
}

fn unify_mir_ty(pattern: &Ty, concrete: &Ty, subst: &mut IndexMap<String, Ty>) {
    match (pattern, concrete) {
        (Ty::TypeParam(name), c) if !matches!(c, Ty::TypeParam(_) | Ty::Error | Ty::Never) => {
            subst.entry(name.clone()).or_insert_with(|| c.clone());
        }
        (Ty::Vec(a, _), Ty::Vec(b, _)) => unify_mir_ty(a, b, subst),
        (Ty::Mat(a, _, _), Ty::Mat(b, _, _)) => unify_mir_ty(a, b, subst),
        (Ty::Option(a), Ty::Option(b)) => unify_mir_ty(a, b, subst),
        (Ty::Result(a1, a2), Ty::Result(b1, b2)) => {
            unify_mir_ty(a1, b1, subst);
            unify_mir_ty(a2, b2, subst);
        }
        (Ty::Tuple(as_), Ty::Tuple(bs)) => {
            for (a, b) in as_.iter().zip(bs.iter()) {
                unify_mir_ty(a, b, subst);
            }
        }
        (
            Ty::Fn {
                params: ap,
                ret: ar,
                ..
            },
            Ty::Fn {
                params: bp,
                ret: br,
                ..
            },
        ) => {
            for (a, b) in ap.iter().zip(bp.iter()) {
                unify_mir_ty(a, b, subst);
            }
            unify_mir_ty(ar, br, subst);
        }
        (Ty::Struct(ps), Ty::Struct(as_)) | (Ty::Enum(ps), Ty::Enum(as_)) if ps != as_ => {
            if let (Some((pb, pargs)), Some((ab, aargs))) = (
                sciscript_ty::split_generic_name(ps),
                sciscript_ty::split_generic_name(as_),
            ) {
                if pb == ab && pargs.len() == aargs.len() {
                    for (pa, aa) in pargs.iter().zip(aargs.iter()) {
                        let pt = parse_mir_ty_arg(pa, true);
                        let at = parse_mir_ty_arg(aa, false);
                        unify_mir_ty(&pt, &at, subst);
                    }
                }
            }
        }
        _ => {}
    }
}

fn parse_mir_ty_arg(s: &str, allow_type_param: bool) -> Ty {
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

fn mangle_mir_ty(ty: &Ty) -> String {
    match ty {
        Ty::Int => "int".into(),
        Ty::Float(_) | Ty::DimFloat(_) => "float".into(),
        Ty::Bool => "bool".into(),
        Ty::Str => "str".into(),
        Ty::Unit => "unit".into(),
        Ty::Struct(s) | Ty::Enum(s) | Ty::Handle(s) => s.clone(),
        Ty::Vec(e, _) => format!("Vec_{}", mangle_mir_ty(e)),
        Ty::Mat(e, _, _) => format!("Mat_{}", mangle_mir_ty(e)),
        Ty::Option(e) => format!("Option_{}", mangle_mir_ty(e)),
        Ty::Result(ok, err) => format!("Result_{}_{}", mangle_mir_ty(ok), mangle_mir_ty(err)),
        Ty::Tuple(es) => format!(
            "Tuple_{}",
            es.iter().map(mangle_mir_ty).collect::<Vec<_>>().join("_")
        ),
        _ => "any".into(),
    }
}

impl<'a> LowerCtx<'a> {
    fn intern_str(&mut self, s: String) -> u32 {
        let id = self.strings.len() as u32;
        self.strings.push(s);
        id
    }

    fn request_ad(&mut self, kind: AdRequestKind, fn_name: &str, span: Span) -> String {
        let out_name = match kind {
            AdRequestKind::Deriv => format!("{fn_name}__jvp"),
            AdRequestKind::ValueAndDeriv => format!("{fn_name}__jvp_pair"),
            AdRequestKind::Grad => format!("{fn_name}__grad"),
            AdRequestKind::ValueAndGrad => format!("{fn_name}__value_and_grad"),
            AdRequestKind::ProblemValueAndGrad => format!("{fn_name}__problem_vag"),
        };
        if !self
            .ad_requests
            .iter()
            .any(|(k, _, out, _)| *k == kind && out == &out_name)
        {
            self.ad_requests
                .push((kind, fn_name.to_string(), out_name.clone(), span));
        }
        out_name
    }

    fn extern_drop_sym(&self, ty: &Ty) -> Option<String> {
        match ty {
            Ty::Handle(name) => self
                .checked
                .extern_types
                .get(name)
                .and_then(|info| info.drop_sym.clone()),
            _ => None,
        }
    }

    fn is_obj_vec(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Vec(elem, _) => matches!(self.mir_ty_of(elem), MirTy::Ptr | MirTy::RawPtr),
            _ => false,
        }
    }

    fn obj_vec_elem_is_rc(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Vec(elem, _) => self.mir_ty_of(elem).is_rc(),
            _ => false,
        }
    }

    fn mir_ty_of(&self, ty: &Ty) -> MirTy {
        match ty {
            Ty::Int => MirTy::I64,
            Ty::Float(_) | Ty::DimFloat(_) => MirTy::F64, // Physical units erased!
            Ty::Bool => MirTy::Bool,
            Ty::Unit | Ty::Never | Ty::Error => MirTy::Void,
            Ty::Fn { .. } => MirTy::RawPtr,
            Ty::Handle(name) => {
                if self.checked.structs.contains_key(name)
                    || self.checked.enums.contains_key(name)
                    || self
                        .checked
                        .extern_types
                        .get(name)
                        .and_then(|info| info.drop_sym.as_ref())
                        .is_some()
                {
                    MirTy::Ptr
                } else {
                    MirTy::RawPtr
                }
            }
            _ => MirTy::Ptr,
        }
    }

    fn lower_fn(&mut self, f: &FnDecl, is_exported: bool, is_test: bool) -> MirFunction {
        let info = self.checked.functions.get(&f.name);
        let param_tys: Vec<Ty> = info
            .map(|i| i.params.iter().map(|(_, t)| t.clone()).collect())
            .unwrap_or_else(|| {
                f.params
                    .iter()
                    .map(|p| resolve_ast_ty_for_mir(&p.ty, self.checked))
                    .collect()
            });
        let ret_ty = info.map(|i| i.ret.clone()).unwrap_or(Ty::Unit);
        self.lower_fn_with_sig(f, &f.name, None, &param_tys, &ret_ty, is_exported, is_test)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_fn_with_sig(
        &mut self,
        f: &FnDecl,
        mir_name: &str,
        self_ty: Option<Ty>,
        param_tys: &[Ty],
        ret_ty_ast: &Ty,
        is_exported: bool,
        is_test: bool,
    ) -> MirFunction {
        self.lower_fn_with_sig_and_subst(
            f,
            mir_name,
            self_ty,
            param_tys,
            ret_ty_ast,
            is_exported,
            is_test,
            IndexMap::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_fn_with_sig_and_subst(
        &mut self,
        f: &FnDecl,
        mir_name: &str,
        self_ty: Option<Ty>,
        param_tys: &[Ty],
        ret_ty_ast: &Ty,
        is_exported: bool,
        is_test: bool,
        type_subst: IndexMap<String, Ty>,
    ) -> MirFunction {
        let ret_ty = self.mir_ty_of(ret_ty_ast);
        let mut b = FnBuilder::new(self, mir_name, ret_ty, is_exported, is_test);
        b.type_subst = type_subst;

        let mut non_self_idx = 0usize;
        for (idx, p) in f.params.iter().enumerate() {
            let pty = if idx == 0 && p.name == "self" {
                self_ty.clone().unwrap_or_else(|| Ty::Handle("Self".into()))
            } else {
                let t = param_tys
                    .get(non_self_idx)
                    .cloned()
                    .unwrap_or_else(Ty::float_dimless);
                non_self_idx += 1;
                t
            };
            let mty = b.ctx.mir_ty_of(&pty);
            let local = b.new_local(mty);
            b.params.push((local, mty));
            b.bind_var(p.name.clone(), local, pty);
        }

        let tail = b.lower_block(&f.body);
        if !b.cur_block_terminated {
            let ret_val = if ret_ty == MirTy::Void {
                None
            } else {
                Some(
                    tail.map(|(l, t)| {
                        if ret_ty == MirTy::F64 {
                            b.ensure_f64(l, &t)
                        } else {
                            l
                        }
                    })
                    .unwrap_or_else(|| {
                        let z = b.new_local(ret_ty);
                        match ret_ty {
                            MirTy::I64 => b.emit(MirInst::ConstInt { dst: z, val: 0 }),
                            MirTy::F64 => b.emit(MirInst::ConstFloat { dst: z, val: 0.0 }),
                            MirTy::Bool => b.emit(MirInst::ConstBool { dst: z, val: false }),
                            MirTy::Ptr | MirTy::RawPtr | MirTy::Void => {}
                        }
                        z
                    }),
                )
            };
            b.terminate(MirTerm::Return(ret_val));
        }

        b.finish()
    }
}

struct FnBuilder<'a, 'b> {
    ctx: &'b mut LowerCtx<'a>,
    name: String,
    params: Vec<(LocalId, MirTy)>,
    ret_ty: MirTy,
    locals: Vec<MirTy>,
    blocks: Vec<MirBlock>,
    cur_block: BlockId,
    cur_block_terminated: bool,
    scopes: Vec<IndexMap<String, (LocalId, Ty)>>,
    /// Stack of `(continue_bb, break_bb)` targets for active loops.
    loop_stack: Vec<(BlockId, BlockId)>,
    /// Active type parameter substitutions when monomorphizing a generic function.
    type_subst: IndexMap<String, Ty>,
    is_exported: bool,
    is_test: bool,
}

impl<'a, 'b> FnBuilder<'a, 'b> {
    fn new(
        ctx: &'b mut LowerCtx<'a>,
        name: &str,
        ret_ty: MirTy,
        is_exported: bool,
        is_test: bool,
    ) -> Self {
        let entry = MirBlock {
            id: BlockId(0),
            insts: Vec::new(),
            term: MirTerm::Return(None),
        };
        Self {
            ctx,
            name: name.to_string(),
            params: Vec::new(),
            ret_ty,
            locals: Vec::new(),
            blocks: vec![entry],
            cur_block: BlockId(0),
            cur_block_terminated: false,
            scopes: vec![IndexMap::new()],
            loop_stack: Vec::new(),
            type_subst: IndexMap::new(),
            is_exported,
            is_test,
        }
    }

    fn new_local(&mut self, ty: MirTy) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(ty);
        id
    }

    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(MirBlock {
            id,
            insts: Vec::new(),
            term: MirTerm::Return(None),
        });
        id
    }

    fn switch_to(&mut self, bb: BlockId) {
        self.cur_block = bb;
        self.cur_block_terminated = false;
    }

    fn emit(&mut self, inst: MirInst) {
        if !self.cur_block_terminated {
            self.blocks[self.cur_block.0 as usize].insts.push(inst);
        }
    }

    fn emit_default_val(&mut self, mty: MirTy) -> Option<LocalId> {
        match mty {
            MirTy::Void => None,
            MirTy::I64 => {
                let d = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: d, val: 0 });
                Some(d)
            }
            MirTy::F64 => {
                let d = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat { dst: d, val: 0.0 });
                Some(d)
            }
            MirTy::Bool => {
                let d = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: d, val: false });
                Some(d)
            }
            MirTy::Ptr | MirTy::RawPtr => {
                let d = self.new_local(mty);
                self.emit(MirInst::ConstNull { dst: d });
                Some(d)
            }
        }
    }

    fn emit_panic_return(&mut self) {
        let ret_val = self.emit_default_val(self.ret_ty);
        self.terminate(MirTerm::Return(ret_val));
    }

    fn emit_option_none(&mut self) -> LocalId {
        let two = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: two, val: 2 });
        let ptr = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(ptr),
            symbol: "sci_tuple_new".into(),
            args: vec![two],
            ret_ty: MirTy::Ptr,
        });
        let tag = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: tag, val: 0 });
        self.emit_tuple_set(ptr, 0, tag, MirTy::I64);
        ptr
    }

    fn emit_tagged_pair(&mut self, tag_val: i64, payload: LocalId, payload_ty: &Ty) -> LocalId {
        let two = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: two, val: 2 });
        let ptr = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(ptr),
            symbol: "sci_tuple_new".into(),
            args: vec![two],
            ret_ty: MirTy::Ptr,
        });
        let tag = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt {
            dst: tag,
            val: tag_val,
        });
        self.emit_tuple_set(ptr, 0, tag, MirTy::I64);
        let pmty = self.ctx.mir_ty_of(payload_ty);
        if pmty != MirTy::Void {
            let pval = if pmty == MirTy::F64 {
                self.ensure_f64(payload, payload_ty)
            } else {
                payload
            };
            self.emit_tuple_set(ptr, 1, pval, pmty);
        }
        ptr
    }

    fn emit_value_eq(&mut self, lv: LocalId, lt: &Ty, rv: LocalId, rt: &Ty) -> LocalId {
        match (lt, rt) {
            (Ty::Unit, Ty::Unit) | (Ty::Never, _) | (_, Ty::Never) => {
                let d = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: d, val: true });
                d
            }
            (Ty::Int, Ty::Int) => {
                let d = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: d,
                    op: MirBinOp::IEq,
                    lhs: lv,
                    rhs: rv,
                });
                d
            }
            (Ty::Bool, Ty::Bool) => {
                let d = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: d,
                    op: MirBinOp::IEq,
                    lhs: lv,
                    rhs: rv,
                });
                d
            }
            (Ty::Str, Ty::Str) => {
                let d = self.new_local(MirTy::Bool);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(d),
                    symbol: "sci_str_eq".into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Bool,
                });
                d
            }
            (Ty::Mat(_, _, _), Ty::Mat(_, _, _)) => {
                let d = self.new_local(MirTy::Bool);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(d),
                    symbol: "sci_mat_eq".into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Bool,
                });
                d
            }
            (Ty::Vec(e1, _), Ty::Vec(e2, _)) => {
                let sym = if **e1 == Ty::Str && **e2 == Ty::Str {
                    "sci_str_vec_eq"
                } else if self.ctx.is_obj_vec(lt) {
                    "sci_obj_vec_eq"
                } else {
                    "sci_vec_eq"
                };
                let d = self.new_local(MirTy::Bool);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(d),
                    symbol: sym.into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Bool,
                });
                d
            }
            (Ty::Tuple(ts1), Ty::Tuple(ts2)) if ts1.len() == ts2.len() => {
                if ts1.is_empty() {
                    let d = self.new_local(MirTy::Bool);
                    self.emit(MirInst::ConstBool { dst: d, val: true });
                    return d;
                }
                let res = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: res, val: false });
                let done_bb = self.new_block();
                for (idx, (t1, t2)) in ts1.iter().zip(ts2.iter()).enumerate() {
                    let lp = self.load_tuple_slot(lv, idx, t1);
                    let rp = self.load_tuple_slot(rv, idx, t2);
                    let eq = self.emit_value_eq(lp, t1, rp, t2);
                    if idx + 1 == ts1.len() {
                        self.emit(MirInst::Copy { dst: res, src: eq });
                        self.terminate(MirTerm::Jump(done_bb));
                    } else {
                        let next_bb = self.new_block();
                        self.terminate(MirTerm::Branch {
                            cond: eq,
                            then_bb: next_bb,
                            else_bb: done_bb,
                        });
                        self.switch_to(next_bb);
                    }
                }
                self.switch_to(done_bb);
                res
            }
            (Ty::Option(e1), Ty::Option(e2)) => {
                let ltag = self.emit_tuple_get(lv, 0, MirTy::I64);
                let rtag = self.emit_tuple_get(rv, 0, MirTy::I64);
                let tags_eq = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: tags_eq,
                    op: MirBinOp::IEq,
                    lhs: ltag,
                    rhs: rtag,
                });
                let res = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool {
                    dst: res,
                    val: false,
                });
                let check_some_bb = self.new_block();
                let payload_bb = self.new_block();
                let none_bb = self.new_block();
                let done_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: tags_eq,
                    then_bb: check_some_bb,
                    else_bb: done_bb,
                });
                self.switch_to(check_some_bb);
                let one = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: one, val: 1 });
                let is_some = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: is_some,
                    op: MirBinOp::IEq,
                    lhs: ltag,
                    rhs: one,
                });
                self.terminate(MirTerm::Branch {
                    cond: is_some,
                    then_bb: payload_bb,
                    else_bb: none_bb,
                });
                self.switch_to(none_bb);
                self.emit(MirInst::ConstBool {
                    dst: res,
                    val: true,
                });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(payload_bb);
                let inner_ty = if **e1 != Ty::Never { e1.as_ref() } else { e2.as_ref() };
                let lp = self.load_tuple_slot(lv, 1, inner_ty);
                let rp = self.load_tuple_slot(rv, 1, inner_ty);
                let peq = self.emit_value_eq(lp, inner_ty, rp, inner_ty);
                self.emit(MirInst::Copy { dst: res, src: peq });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(done_bb);
                res
            }
            (Ty::Result(ok1, err1), Ty::Result(ok2, err2)) => {
                let ltag = self.emit_tuple_get(lv, 0, MirTy::I64);
                let rtag = self.emit_tuple_get(rv, 0, MirTy::I64);
                let tags_eq = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: tags_eq,
                    op: MirBinOp::IEq,
                    lhs: ltag,
                    rhs: rtag,
                });
                let res = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool {
                    dst: res,
                    val: false,
                });
                let check_ok_bb = self.new_block();
                let ok_bb = self.new_block();
                let err_bb = self.new_block();
                let done_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: tags_eq,
                    then_bb: check_ok_bb,
                    else_bb: done_bb,
                });
                self.switch_to(check_ok_bb);
                let one = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: one, val: 1 });
                let is_ok = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: is_ok,
                    op: MirBinOp::IEq,
                    lhs: ltag,
                    rhs: one,
                });
                self.terminate(MirTerm::Branch {
                    cond: is_ok,
                    then_bb: ok_bb,
                    else_bb: err_bb,
                });
                self.switch_to(ok_bb);
                let ok_ty = if **ok1 != Ty::Never { ok1.as_ref() } else { ok2.as_ref() };
                let lo = self.load_tuple_slot(lv, 1, ok_ty);
                let ro = self.load_tuple_slot(rv, 1, ok_ty);
                let oeq = self.emit_value_eq(lo, ok_ty, ro, ok_ty);
                self.emit(MirInst::Copy { dst: res, src: oeq });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(err_bb);
                let err_ty = if **err1 != Ty::Never { err1.as_ref() } else { err2.as_ref() };
                let le = self.load_tuple_slot(lv, 1, err_ty);
                let re = self.load_tuple_slot(rv, 1, err_ty);
                let eeq = self.emit_value_eq(le, err_ty, re, err_ty);
                self.emit(MirInst::Copy { dst: res, src: eeq });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(done_bb);
                res
            }
            _ => {
                let lf = self.ensure_f64(lv, lt);
                let rf = self.ensure_f64(rv, rt);
                let d = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: d,
                    op: MirBinOp::FEq,
                    lhs: lf,
                    rhs: rf,
                });
                d
            }
        }
    }

    fn terminate(&mut self, term: MirTerm) {
        if !self.cur_block_terminated {
            self.blocks[self.cur_block.0 as usize].term = term;
            self.cur_block_terminated = true;
        }
    }

    fn bind_var(&mut self, name: String, local: LocalId, ty: Ty) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, (local, ty));
        }
    }

    fn lookup_var(&self, name: &str) -> Option<(LocalId, Ty)> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    fn finish(self) -> MirFunction {
        MirFunction {
            name: self.name,
            params: self.params,
            ret_ty: self.ret_ty,
            locals: self.locals,
            blocks: self.blocks,
            is_exported: self.is_exported,
            is_test: self.is_test,
        }
    }

    fn ensure_f64(&mut self, local: LocalId, _ty: &Ty) -> LocalId {
        match self.locals[local.0 as usize] {
            MirTy::I64 => {
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::Unary {
                    dst,
                    op: MirUnaryOp::I2F,
                    src: local,
                });
                dst
            }
            MirTy::Bool => {
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::Unary {
                    dst,
                    op: MirUnaryOp::B2F,
                    src: local,
                });
                dst
            }
            _ => local,
        }
    }

    fn emit_tuple_get(&mut self, tup: LocalId, idx: u32, mty: MirTy) -> LocalId {
        let dst = self.new_local(mty);
        match mty {
            MirTy::F64 | MirTy::I64 | MirTy::Bool | MirTy::RawPtr => {
                self.emit(MirInst::TupleGetScalar {
                    dst,
                    tup,
                    idx,
                    ty: mty,
                });
            }
            MirTy::Ptr => {
                self.emit(MirInst::TupleGetPtr { dst, tup, idx });
            }
            MirTy::Void => {}
        }
        dst
    }

    fn emit_tuple_set(&mut self, tup: LocalId, idx: u32, val: LocalId, mty: MirTy) {
        match mty {
            MirTy::F64 | MirTy::I64 | MirTy::Bool | MirTy::RawPtr => {
                self.emit(MirInst::TupleSetScalar {
                    tup,
                    idx,
                    val,
                    ty: mty,
                });
            }
            _ => {
                let iloc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: iloc,
                    val: idx as i64,
                });
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_tuple_set_ptr".into(),
                    args: vec![tup, iloc, val],
                    ret_ty: MirTy::Void,
                });
            }
        }
    }

    fn lower_block(&mut self, blk: &Block) -> Option<(LocalId, Ty)> {
        self.scopes.push(IndexMap::new());
        for stmt in &blk.stmts {
            self.lower_stmt(stmt);
        }
        let res = blk.tail.as_ref().and_then(|e| self.lower_expr(e));
        self.scopes.pop();
        res
    }

    fn lookup_expr_ty(&self, span: Span) -> Option<Ty> {
        let ty = if self.ctx.in_pkg_expr {
            self.ctx
                .cur_pkg
                .as_ref()
                .and_then(|p| self.ctx.checked.pkg_expr_types.get(p))
                .and_then(|m| m.get(&(span.start, span.end)))
                .cloned()
        } else {
            self.ctx
                .checked
                .expr_types
                .get(&(span.start, span.end))
                .cloned()
        }?;
        if self.type_subst.is_empty() {
            Some(ty)
        } else {
            Some(subst_ty(&ty, &self.type_subst))
        }
    }

    fn expr_concrete_ty(&self, expr: &Expr) -> Option<Ty> {
        self.lookup_expr_ty(expr.span).or_else(|| {
            if let ExprKind::Ident(n) = &expr.kind {
                self.lookup_var(n).map(|(_, t)| t)
            } else {
                None
            }
        })
    }

    fn resolve_mod_canonical(&self, name: &str) -> Option<String> {
        if self.ctx.in_pkg_expr {
            if let Some(canonical) = self
                .ctx
                .cur_pkg
                .as_ref()
                .and_then(|p| self.ctx.pkg_module_aliases.get(p))
                .and_then(|m| m.get(name))
                .cloned()
            {
                return Some(canonical);
            }
        }
        self.ctx
            .checked
            .resolve_module(name)
            .map(|mi| mi.name.clone())
    }

    fn lower_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Let { pat, ty, value } => {
                // Fast path: destructured `let (r, c) = mat.shape()` avoids heap-allocating a SciTuple.
                if let (
                    Pattern::Tuple {
                        elems: pats,
                        rest_pos: None,
                        ..
                    },
                    ExprKind::Call {
                        callee,
                        args,
                        broadcast: false,
                    },
                ) = (pat, &value.kind)
                {
                    if pats.len() == 2 && args.is_empty() {
                        if let ExprKind::Field { target, name, .. } = &callee.kind {
                            if name == "shape"
                                && matches!(
                                    self.lookup_expr_ty(target.span),
                                    Some(Ty::Mat(_, _, _))
                                )
                            {
                                if let Some((mat, _)) = self.lower_expr(target) {
                                    let r = self.new_local(MirTy::I64);
                                    let c = self.new_local(MirTy::I64);
                                    self.emit(MirInst::MatRows { dst: r, mat });
                                    self.emit(MirInst::MatCols { dst: c, mat });
                                    self.bind_pattern(&pats[0], r, Ty::Int);
                                    self.bind_pattern(&pats[1], c, Ty::Int);
                                    return;
                                }
                            }
                        }
                    }
                }
                if let Some((mut val, mut val_ty)) = self.lower_expr(value) {
                    let expected_ty = match pat {
                        Pattern::Ident(_, span) => self.lookup_expr_ty(*span),
                        _ => None,
                    }
                    .or_else(|| {
                        ty.as_ref()
                            .map(|t| subst_ty(&resolve_ast_ty_for_mir(t, self.ctx.checked), &self.type_subst))
                    });
                    if let Some(exp) = expected_ty {
                        if matches!(exp, Ty::Float(_) | Ty::DimFloat(_)) {
                            val = self.ensure_f64(val, &val_ty);
                            val_ty = exp;
                        }
                    }
                    self.bind_pattern(pat, val, val_ty);
                }
            }
            StmtKind::Var {
                name,
                name_span,
                ty,
                value,
            } => {
                if let Some((mut val, mut val_ty)) = self.lower_expr(value) {
                    let expected_ty = self
                        .lookup_expr_ty(*name_span)
                        .or_else(|| {
                        ty.as_ref()
                            .map(|t| subst_ty(&resolve_ast_ty_for_mir(t, self.ctx.checked), &self.type_subst))
                    });
                    if let Some(exp) = expected_ty {
                        if matches!(exp, Ty::Float(_) | Ty::DimFloat(_)) {
                            val = self.ensure_f64(val, &val_ty);
                            val_ty = exp;
                        }
                    }
                    let mty = self.locals[val.0 as usize];
                    let slot = self.new_local(mty);
                    self.emit(MirInst::Copy { dst: slot, src: val });
                    self.bind_var(name.clone(), slot, val_ty);
                }
            }
            StmtKind::Return(opt) => {
                let rv = opt.as_ref().and_then(|e| self.lower_expr(e)).map(|(l, t)| {
                    if self.ret_ty == MirTy::F64 {
                        self.ensure_f64(l, &t)
                    } else {
                        l
                    }
                });
                self.terminate(MirTerm::Return(rv));
            }
            StmtKind::Assert { cond, message } => {
                if let Some((c, _)) = self.lower_expr(cond) {
                    let msg = match message {
                        Some(Expr {
                            kind: ExprKind::Str(s),
                            ..
                        }) if !s.is_empty() => format!("SciScript assertion failed: {s}"),
                        _ => "SciScript assertion failed".to_string(),
                    };
                    let str_id = self.ctx.intern_str(msg);
                    let ok_bb = self.new_block();
                    let fail_bb = self.new_block();
                    self.terminate(MirTerm::Branch {
                        cond: c,
                        then_bb: ok_bb,
                        else_bb: fail_bb,
                    });
                    self.switch_to(fail_bb);
                    self.emit(MirInst::RuntimeCallWithStr {
                        dst: None,
                        symbol: "sci_panic_static".into(),
                        prefix_args: Vec::new(),
                        str_id,
                        ret_ty: MirTy::Void,
                    });
                    self.terminate(MirTerm::Jump(ok_bb));
                    self.switch_to(ok_bb);
                }
            }
            StmtKind::While { cond, body } => {
                let head_bb = self.new_block();
                let body_bb = self.new_block();
                let exit_bb = self.new_block();
                self.terminate(MirTerm::Jump(head_bb));

                self.switch_to(head_bb);
                let (c, _) = self.lower_expr(cond).unwrap_or_else(|| {
                    let d = self.new_local(MirTy::Bool);
                    self.emit(MirInst::ConstBool { dst: d, val: false });
                    (d, Ty::Bool)
                });
                self.terminate(MirTerm::Branch {
                    cond: c,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                self.switch_to(body_bb);
                self.loop_stack.push((head_bb, exit_bb));
                self.lower_block(body);
                self.loop_stack.pop();
                self.terminate(MirTerm::Jump(head_bb));

                self.switch_to(exit_bb);
            }
            StmtKind::For { pat, iter, body } => {
                if let ExprKind::Range {
                    start,
                    end,
                    inclusive,
                } = &iter.kind
                {
                    let (Some((s_val, _)), Some((e_val, _))) =
                        (self.lower_expr(start), self.lower_expr(end))
                    else {
                        return;
                    };
                    let idx_local = self.new_local(MirTy::I64);
                    self.emit(MirInst::Copy {
                        dst: idx_local,
                        src: s_val,
                    });

                    let head_bb = self.new_block();
                    let body_bb = self.new_block();
                    let step_bb = self.new_block();
                    let exit_bb = self.new_block();
                    self.terminate(MirTerm::Jump(head_bb));

                    self.switch_to(head_bb);
                    let cmp = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst: cmp,
                        op: if *inclusive {
                            MirBinOp::ILe
                        } else {
                            MirBinOp::ILt
                        },
                        lhs: idx_local,
                        rhs: e_val,
                    });
                    self.terminate(MirTerm::Branch {
                        cond: cmp,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    });

                    self.switch_to(body_bb);
                    self.scopes.push(IndexMap::new());
                    self.bind_pattern(pat, idx_local, Ty::Int);
                    self.loop_stack.push((step_bb, exit_bb));
                    self.lower_block(body);
                    self.loop_stack.pop();
                    self.scopes.pop();
                    self.terminate(MirTerm::Jump(step_bb));

                    self.switch_to(step_bb);
                    let one = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: one, val: 1 });
                    let next = self.new_local(MirTy::I64);
                    self.emit(MirInst::Binary {
                        dst: next,
                        op: MirBinOp::IAdd,
                        lhs: idx_local,
                        rhs: one,
                    });
                    self.emit(MirInst::Copy {
                        dst: idx_local,
                        src: next,
                    });
                    self.terminate(MirTerm::Jump(head_bb));

                    self.switch_to(exit_bb);
                } else if let Some((vec_ptr, vec_ty)) = self.lower_expr(iter) {
                    let elem_ty = match &vec_ty {
                        Ty::Vec(inner, _) => (**inner).clone(),
                        _ => return,
                    };
                    let len_loc = self.emit_vec_len(vec_ptr, &vec_ty);
                    let idx_local = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt {
                        dst: idx_local,
                        val: 0,
                    });

                    let head_bb = self.new_block();
                    let body_bb = self.new_block();
                    let step_bb = self.new_block();
                    let exit_bb = self.new_block();
                    self.terminate(MirTerm::Jump(head_bb));

                    self.switch_to(head_bb);
                    let cmp = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst: cmp,
                        op: MirBinOp::ILt,
                        lhs: idx_local,
                        rhs: len_loc,
                    });
                    self.terminate(MirTerm::Branch {
                        cond: cmp,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    });

                    self.switch_to(body_bb);
                    let elem_val = self.emit_vec_elem_get(vec_ptr, &vec_ty, idx_local);
                    self.scopes.push(IndexMap::new());
                    self.bind_pattern(pat, elem_val, elem_ty);
                    self.loop_stack.push((step_bb, exit_bb));
                    self.lower_block(body);
                    self.loop_stack.pop();
                    self.scopes.pop();
                    self.terminate(MirTerm::Jump(step_bb));

                    self.switch_to(step_bb);
                    let one = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: one, val: 1 });
                    let next = self.new_local(MirTy::I64);
                    self.emit(MirInst::Binary {
                        dst: next,
                        op: MirBinOp::IAdd,
                        lhs: idx_local,
                        rhs: one,
                    });
                    self.emit(MirInst::Copy {
                        dst: idx_local,
                        src: next,
                    });
                    self.terminate(MirTerm::Jump(head_bb));

                    self.switch_to(exit_bb);
                }
            }
            StmtKind::Expr(e) => {
                self.lower_expr(e);
            }
            StmtKind::Break => {
                if let Some(&(_, break_bb)) = self.loop_stack.last() {
                    self.terminate(MirTerm::Jump(break_bb));
                }
            }
            StmtKind::Continue => {
                if let Some(&(cont_bb, _)) = self.loop_stack.last() {
                    self.terminate(MirTerm::Jump(cont_bb));
                }
            }
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> Option<(LocalId, Ty)> {
        let inferred_ty = self
            .lookup_expr_ty(expr.span)
            .unwrap_or_else(Ty::float_dimless);

        // Phase 2: Fuse arbitrary trees of elementwise numeric Vec/Mat broadcasts into a single MIR loop.
        if let Some(fused) = self.try_lower_fused_broadcast(expr, &inferred_ty) {
            return Some(fused);
        }

        match &expr.kind {
            ExprKind::Int(n) => {
                let dst = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst, val: *n });
                Some((dst, Ty::Int))
            }
            ExprKind::Float(x) => {
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat { dst, val: *x });
                Some((dst, Ty::float_dimless()))
            }
            ExprKind::Bool(b) => {
                let dst = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst, val: *b });
                Some((dst, Ty::Bool))
            }
            ExprKind::Str(s) => {
                let str_id = self.ctx.intern_str(s.clone());
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCallWithStr {
                    dst: Some(dst),
                    symbol: "sci_str_new".into(),
                    prefix_args: vec![],
                    str_id,
                    ret_ty: MirTy::Ptr,
                });
                Some((dst, Ty::Str))
            }
            ExprKind::InterpStr(parts) => {
                let mut acc: Option<LocalId> = None;
                for p in parts {
                    let piece = match p {
                        InterpPart::Literal(s) => {
                            let str_id = self.ctx.intern_str(s.clone());
                            let d = self.new_local(MirTy::Ptr);
                            self.emit(MirInst::RuntimeCallWithStr {
                                dst: Some(d),
                                symbol: "sci_str_new".into(),
                                prefix_args: vec![],
                                str_id,
                                ret_ty: MirTy::Ptr,
                            });
                            Some(d)
                        }
                        InterpPart::Expr { expr, format_spec } => {
                            self.lower_expr(expr).map(|(val, ty)| {
                                self.lower_val_to_str(val, &ty, format_spec.as_deref())
                            })
                        }
                    };
                    if let Some(piece_loc) = piece {
                        acc = match acc {
                            None => Some(piece_loc),
                            Some(prev) => {
                                let merged = self.new_local(MirTy::Ptr);
                                self.emit(MirInst::RuntimeCall {
                                    dst: Some(merged),
                                    symbol: "sci_str_concat".into(),
                                    args: vec![prev, piece_loc],
                                    ret_ty: MirTy::Ptr,
                                });
                                Some(merged)
                            }
                        };
                    }
                }
                let dst = acc.unwrap_or_else(|| {
                    let str_id = self.ctx.intern_str(String::new());
                    let d = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCallWithStr {
                        dst: Some(d),
                        symbol: "sci_str_new".into(),
                        prefix_args: vec![],
                        str_id,
                        ret_ty: MirTy::Ptr,
                    });
                    d
                });
                Some((dst, Ty::Str))
            }
            ExprKind::Ident(name) => {
                if let Some((loc, ty)) = self.lookup_var(name) {
                    return Some((loc, ty));
                }
                match name.as_str() {
                    "PI" => {
                        let dst = self.new_local(MirTy::F64);
                        self.emit(MirInst::ConstFloat {
                            dst,
                            val: std::f64::consts::PI,
                        });
                        Some((dst, Ty::float_dimless()))
                    }
                    "TAU" => {
                        let dst = self.new_local(MirTy::F64);
                        self.emit(MirInst::ConstFloat {
                            dst,
                            val: std::f64::consts::TAU,
                        });
                        Some((dst, Ty::float_dimless()))
                    }
                    "E" => {
                        let dst = self.new_local(MirTy::F64);
                        self.emit(MirInst::ConstFloat {
                            dst,
                            val: std::f64::consts::E,
                        });
                        Some((dst, Ty::float_dimless()))
                    }
                    "None" => {
                        let ptr = self.emit_option_none();
                        Some((ptr, inferred_ty))
                    }
                    _ => {
                        // Package-local or package-imported constant referenced inside a package function
                        if let Some(pkg) = self.ctx.cur_pkg.clone() {
                            if let Some((expr, cty)) = self
                                .ctx
                                .module_consts
                                .get(&(pkg.clone(), name.clone()))
                                .cloned()
                            {
                                let (val, vty) = self.lower_expr(&expr)?;
                                let val = if matches!(cty, Ty::Float(_) | Ty::DimFloat(_)) {
                                    self.ensure_f64(val, &vty)
                                } else {
                                    val
                                };
                                return Some((val, cty));
                            }
                            if let Some((expr, cty, target_pkg)) = self
                                .ctx
                                .pkg_imported_consts
                                .get(&pkg)
                                .and_then(|m| m.get(name))
                                .cloned()
                            {
                                let prev_in = self.ctx.in_pkg_expr;
                                let prev_pkg = self.ctx.cur_pkg.replace(target_pkg);
                                self.ctx.in_pkg_expr = true;
                                let res = self.lower_expr(&expr);
                                self.ctx.cur_pkg = prev_pkg;
                                self.ctx.in_pkg_expr = prev_in;
                                let (val, vty) = res?;
                                let val = if matches!(cty, Ty::Float(_) | Ty::DimFloat(_)) {
                                    self.ensure_f64(val, &vty)
                                } else {
                                    val
                                };
                                return Some((val, cty));
                            }
                        }
                        // Top-level constant defined in the current file
                        if let Some((expr, cty)) = self.ctx.user_consts.get(name).cloned() {
                            let (val, vty) = self.lower_expr(&expr)?;
                            let val = if matches!(cty, Ty::Float(_) | Ty::DimFloat(_)) {
                                self.ensure_f64(val, &vty)
                            } else {
                                val
                            };
                            return Some((val, cty));
                        }
                        // Directly imported package constant (`use pkg.CONST` or `use pkg.{CONST}`)
                        if let Some((expr, cty, target_pkg)) =
                            self.ctx.imported_consts.get(name).cloned()
                        {
                            let prev_in = self.ctx.in_pkg_expr;
                            let prev_pkg = self.ctx.cur_pkg.replace(target_pkg);
                            self.ctx.in_pkg_expr = true;
                            let res = self.lower_expr(&expr);
                            self.ctx.cur_pkg = prev_pkg;
                            self.ctx.in_pkg_expr = prev_in;
                            let (val, vty) = res?;
                            let val = if matches!(cty, Ty::Float(_) | Ty::DimFloat(_)) {
                                self.ensure_f64(val, &vty)
                            } else {
                                val
                            };
                            return Some((val, cty));
                        }
                        // Function passed as a first-class value (e.g. callback to `ode.solve`)
                        if let Some(sig) = self.ctx.user_fns.get(name).cloned() {
                            let dst = self.new_local(MirTy::RawPtr);
                            self.emit(MirInst::FnAddr {
                                dst,
                                name: sig.mir_name,
                            });
                            return Some((
                                dst,
                                Ty::Fn {
                                    param_muts: sig.params.iter().map(|p| p.is_mut).collect(),
                                    params: sig.param_tys,
                                    ret: Box::new(sig.ret_ty),
                                },
                            ));
                        }
                        None
                    }
                }
            }
            ExprKind::UnitAttach { expr: inner, unit } => {
                let (val, ty) = self.lower_expr(inner)?;
                let scale = self.resolve_unit_scale(expr.span.start, expr.span.end, unit);
                let scaled = self.apply_unit_scale(val, &ty, scale, false);
                Some((scaled, inferred_ty))
            }
            ExprKind::UnitConvert { expr: inner, unit } => {
                let (val, ty) = self.lower_expr(inner)?;
                let scale = self.resolve_unit_scale(expr.span.start, expr.span.end, unit);
                let converted = self.apply_unit_scale(val, &ty, scale, true);
                Some((converted, inferred_ty))
            }
            ExprKind::Cast { expr: inner, .. } => {
                let (val, _src_ty) = self.lower_expr(inner)?;
                let src_mty = self.locals[val.0 as usize];
                if src_mty == MirTy::I64 && matches!(inferred_ty, Ty::Float(_)) {
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::Unary {
                        dst,
                        op: MirUnaryOp::I2F,
                        src: val,
                    });
                    Some((dst, inferred_ty))
                } else if src_mty == MirTy::F64 && inferred_ty == Ty::Int {
                    let dst = self.new_local(MirTy::I64);
                    self.emit(MirInst::Unary {
                        dst,
                        op: MirUnaryOp::F2I,
                        src: val,
                    });
                    Some((dst, Ty::Int))
                } else {
                    Some((val, inferred_ty))
                }
            }
            ExprKind::Unary { op, expr: inner } => {
                let (src, ty) = self.lower_expr(inner)?;
                match op {
                    UnaryOp::Pos => Some((src, ty)),
                    UnaryOp::Neg => {
                        if ty == Ty::Int {
                            let dst = self.new_local(MirTy::I64);
                            self.emit(MirInst::Unary {
                                dst,
                                op: MirUnaryOp::INeg,
                                src,
                            });
                            Some((dst, ty))
                        } else if matches!(ty, Ty::Vec(_, _)) {
                            let neg1 = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat {
                                dst: neg1,
                                val: -1.0,
                            });
                            let dst = self.new_local(MirTy::Ptr);
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_vec_scale".into(),
                                args: vec![src, neg1],
                                ret_ty: MirTy::Ptr,
                            });
                            Some((dst, ty))
                        } else if matches!(ty, Ty::Mat(_, _, _)) {
                            let neg1 = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat {
                                dst: neg1,
                                val: -1.0,
                            });
                            let dst = self.new_local(MirTy::Ptr);
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_mat_scale".into(),
                                args: vec![src, neg1],
                                ret_ty: MirTy::Ptr,
                            });
                            Some((dst, ty))
                        } else {
                            let dst = self.new_local(MirTy::F64);
                            self.emit(MirInst::Unary {
                                dst,
                                op: MirUnaryOp::FNeg,
                                src,
                            });
                            Some((dst, ty))
                        }
                    }
                    UnaryOp::Not | UnaryOp::BitNot => {
                        if matches!(ty, Ty::Vec(_, _)) {
                            let zero = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat { dst: zero, val: 0.0 });
                            let op_eq = self.new_local(MirTy::I64);
                            self.emit(MirInst::ConstInt { dst: op_eq, val: 0 });
                            let dst = self.new_local(MirTy::Ptr);
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_vec_cmp_scalar".into(),
                                args: vec![src, zero, op_eq],
                                ret_ty: MirTy::Ptr,
                            });
                            Some((dst, ty))
                        } else if matches!(ty, Ty::Mat(_, _, _)) {
                            let zero = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat { dst: zero, val: 0.0 });
                            let op_eq = self.new_local(MirTy::I64);
                            self.emit(MirInst::ConstInt { dst: op_eq, val: 0 });
                            let dst = self.new_local(MirTy::Ptr);
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_mat_cmp_scalar".into(),
                                args: vec![src, zero, op_eq],
                                ret_ty: MirTy::Ptr,
                            });
                            Some((dst, ty))
                        } else {
                            let dst = self.new_local(MirTy::Bool);
                            self.emit(MirInst::Unary {
                                dst,
                                op: MirUnaryOp::Not,
                                src,
                            });
                            Some((dst, Ty::Bool))
                        }
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => self.lower_binary(*op, lhs, rhs, inferred_ty),
            ExprKind::Assign { op, target, value } => {
                self.lower_assign(*op, target, value);
                None
            }
            ExprKind::Array { rows } => self.lower_array(rows, inferred_ty),
            ExprKind::SetBuilder {
                body,
                generators,
                filter,
            } => self.lower_set_builder(body, generators, filter.as_deref(), inferred_ty),
            ExprKind::Index { target, indices } => self.lower_index(target, indices, inferred_ty),
            ExprKind::Field { target, name, .. } => self.lower_field(target, name, inferred_ty),
            ExprKind::StructInit { path, fields, .. } => {
                // Store struct fields in declaration order inside a typed `SciTuple` container
                // so scalars, vectors, matrices, strings, nested structs, and handles are all
                // reference-counted and support shallow `copy` / recursive `deepcopy`.
                let sname = if let Ty::Struct(ref inst) = inferred_ty {
                    if self.ctx.checked.structs.contains_key(inst) {
                        inst.clone()
                    } else if path.len() == 2 && self.ctx.checked.structs.contains_key(&path[1]) {
                        path[1].clone()
                    } else {
                        path.join(".")
                    }
                } else if path.len() == 2 && self.ctx.checked.structs.contains_key(&path[1]) {
                    path[1].clone()
                } else {
                    path.join(".")
                };
                let ordered_fields: Vec<(String, Ty)> = self
                    .ctx
                    .checked
                    .structs
                    .get(&sname)
                    .map(|info| {
                        info.fields
                            .iter()
                            .map(|(k, t)| (k.clone(), t.clone()))
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        fields
                            .iter()
                            .map(|(k, _)| (k.clone(), Ty::float_dimless()))
                            .collect()
                    });
                let len_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: len_loc,
                    val: ordered_fields.len() as i64,
                });
                let struct_ptr = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(struct_ptr),
                    symbol: "sci_tuple_new".into(),
                    args: vec![len_loc],
                    ret_ty: MirTy::Ptr,
                });
                for (idx, (fname, declared_ty)) in ordered_fields.iter().enumerate() {
                    let lowered = if let Some((_, fexpr)) = fields.iter().find(|(k, _)| k == fname)
                    {
                        self.lower_expr(fexpr)
                    } else if let Some((def_expr, def_pkg)) = self
                        .ctx
                        .struct_defaults
                        .get(&sname)
                        .or_else(|| {
                            self.ctx
                                .checked
                                .structs
                                .get(&sname)
                                .and_then(|i| i.base_name.as_deref())
                                .and_then(|b| self.ctx.struct_defaults.get(b))
                        })
                        .and_then(|m| m.get(fname))
                        .cloned()
                    {
                        let prev_in = self.ctx.in_pkg_expr;
                        let prev_pkg = self.ctx.cur_pkg.clone();
                        if let Some(dp) = def_pkg {
                            self.ctx.in_pkg_expr = true;
                            self.ctx.cur_pkg = Some(dp);
                        } else {
                            self.ctx.in_pkg_expr = false;
                            self.ctx.cur_pkg = None;
                        }
                        let r = self.lower_expr(&def_expr);
                        self.ctx.in_pkg_expr = prev_in;
                        self.ctx.cur_pkg = prev_pkg;
                        r
                    } else {
                        None
                    };
                    if let Some((fval, fty)) = lowered {
                        let target_mty = self.ctx.mir_ty_of(declared_ty);
                        let val_to_store = if target_mty == MirTy::F64 {
                            self.ensure_f64(fval, &fty)
                        } else {
                            fval
                        };
                        self.emit_tuple_set(struct_ptr, idx as u32, val_to_store, target_mty);
                    }
                }
                let out_ty = if self.ctx.checked.structs.contains_key(&sname) {
                    Ty::Struct(sname)
                } else {
                    inferred_ty
                };
                Some((struct_ptr, out_ty))
            }
            ExprKind::Call {
                callee,
                args,
                broadcast,
            } => self.lower_call(callee, args, *broadcast, inferred_ty),
            ExprKind::Tuple(elems) => {
                let len_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: len_loc,
                    val: elems.len() as i64,
                });
                let tup_ptr = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(tup_ptr),
                    symbol: "sci_tuple_new".into(),
                    args: vec![len_loc],
                    ret_ty: MirTy::Ptr,
                });
                let mut elem_tys = Vec::with_capacity(elems.len());
                for (i, e) in elems.iter().enumerate() {
                    if let Some((val, ty)) = self.lower_expr(e) {
                        let exp_i = match &inferred_ty {
                            Ty::Tuple(ts) => ts.get(i),
                            _ => None,
                        };
                        let (val, ty) = if matches!(exp_i, Some(Ty::Float(_) | Ty::DimFloat(_))) {
                            (self.ensure_f64(val, &ty), exp_i.unwrap().clone())
                        } else {
                            (val, ty)
                        };
                        let mty = self.locals[val.0 as usize];
                        self.emit_tuple_set(tup_ptr, i as u32, val, mty);
                        elem_tys.push(ty);
                    }
                }
                Some((tup_ptr, Ty::Tuple(elem_tys)))
            }
            ExprKind::Try(inner) => {
                let (val, vty) = self.lower_expr(inner)?;
                match &vty {
                    Ty::Option(ok_ty) => {
                        let tag = self.emit_tuple_get(val, 0, MirTy::I64);
                        let one = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt { dst: one, val: 1 });
                        let is_some = self.new_local(MirTy::Bool);
                        self.emit(MirInst::Binary {
                            dst: is_some,
                            op: MirBinOp::IEq,
                            lhs: tag,
                            rhs: one,
                        });
                        let ok_bb = self.new_block();
                        let none_bb = self.new_block();
                        self.terminate(MirTerm::Branch {
                            cond: is_some,
                            then_bb: ok_bb,
                            else_bb: none_bb,
                        });
                        self.switch_to(none_bb);
                        let none_ret = self.emit_option_none();
                        self.terminate(MirTerm::Return(Some(none_ret)));
                        self.switch_to(ok_bb);
                        let mty = self.ctx.mir_ty_of(ok_ty);
                        if mty == MirTy::Void {
                            None
                        } else {
                            let out = self.emit_tuple_get(val, 1, mty);
                            Some((out, (**ok_ty).clone()))
                        }
                    }
                    Ty::Result(ok_ty, err_ty) => {
                        let tag = self.emit_tuple_get(val, 0, MirTy::I64);
                        let one = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt { dst: one, val: 1 });
                        let is_ok = self.new_local(MirTy::Bool);
                        self.emit(MirInst::Binary {
                            dst: is_ok,
                            op: MirBinOp::IEq,
                            lhs: tag,
                            rhs: one,
                        });
                        let ok_bb = self.new_block();
                        let err_bb = self.new_block();
                        self.terminate(MirTerm::Branch {
                            cond: is_ok,
                            then_bb: ok_bb,
                            else_bb: err_bb,
                        });
                        self.switch_to(err_bb);
                        let err_mty = self.ctx.mir_ty_of(err_ty);
                        let err_ret = if err_mty == MirTy::Void {
                            self.emit_option_none()
                        } else {
                            let ev = self.emit_tuple_get(val, 1, err_mty);
                            self.emit_tagged_pair(0, ev, err_ty)
                        };
                        self.terminate(MirTerm::Return(Some(err_ret)));
                        self.switch_to(ok_bb);
                        let mty = self.ctx.mir_ty_of(ok_ty);
                        if mty == MirTy::Void {
                            None
                        } else {
                            let out = self.emit_tuple_get(val, 1, mty);
                            Some((out, (**ok_ty).clone()))
                        }
                    }
                    _ => Some((val, vty)),
                }
            }
            ExprKind::Block(blk) => self.lower_block(blk),
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let (c, _) = self.lower_expr(cond)?;
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let merge_bb = self.new_block();
                let mty = self.ctx.mir_ty_of(&inferred_ty);
                let result_slot = if mty != MirTy::Void {
                    Some(self.new_local(mty))
                } else {
                    None
                };
                self.terminate(MirTerm::Branch {
                    cond: c,
                    then_bb,
                    else_bb,
                });

                self.switch_to(then_bb);
                if let Some((tv, tt)) = self.lower_block(then_branch) {
                    if let Some(slot) = result_slot {
                        let tv = if mty == MirTy::F64 {
                            self.ensure_f64(tv, &tt)
                        } else {
                            tv
                        };
                        self.emit(MirInst::Copy { dst: slot, src: tv });
                    }
                }
                self.terminate(MirTerm::Jump(merge_bb));

                self.switch_to(else_bb);
                if let Some(eb) = else_branch {
                    if let Some((ev, et)) = self.lower_expr(eb) {
                        if let Some(slot) = result_slot {
                            let ev = if mty == MirTy::F64 {
                                self.ensure_f64(ev, &et)
                            } else {
                                ev
                            };
                            self.emit(MirInst::Copy { dst: slot, src: ev });
                        }
                    }
                }
                self.terminate(MirTerm::Jump(merge_bb));

                self.switch_to(merge_bb);
                result_slot.map(|s| (s, inferred_ty))
            }
            ExprKind::Match { scrutinee, arms } => {
                let (scrut_val, scrut_ty) = self.lower_expr(scrutinee)?;
                let mty = self.ctx.mir_ty_of(&inferred_ty);
                let result_slot = if mty != MirTy::Void {
                    Some(self.new_local(mty))
                } else {
                    None
                };
                let merge_bb = self.new_block();

                for arm in arms {
                    let match_bb = self.new_block();
                    let body_bb = if arm.guard.is_some() {
                        self.new_block()
                    } else {
                        match_bb
                    };
                    let next_bb = self.new_block();

                    // Allocate shared binding slots for this arm (so `Or` alternatives bind cleanly)
                    let mut binding_tys: IndexMap<String, Ty> = IndexMap::new();
                    self.collect_pattern_bindings(&arm.pat, &scrut_ty, &mut binding_tys);
                    let mut bound_slots: IndexMap<String, (LocalId, Ty)> = IndexMap::new();
                    for (bname, bty) in binding_tys {
                        let bmty = self.ctx.mir_ty_of(&bty);
                        if bmty != MirTy::Void {
                            let slot = self.new_local(bmty);
                            bound_slots.insert(bname, (slot, bty));
                        }
                    }

                    self.lower_pat_match(
                        &arm.pat,
                        scrut_val,
                        &scrut_ty,
                        match_bb,
                        next_bb,
                        &bound_slots,
                    );

                    if let Some(g) = &arm.guard {
                        self.switch_to(match_bb);
                        self.scopes.push(IndexMap::new());
                        for (bname, &(slot, ref bty)) in &bound_slots {
                            self.bind_var(bname.clone(), slot, bty.clone());
                        }
                        let gc = self.lower_expr(g).map(|(l, _)| l).unwrap_or_else(|| {
                            let f = self.new_local(MirTy::Bool);
                            self.emit(MirInst::ConstBool { dst: f, val: false });
                            f
                        });
                        self.scopes.pop();
                        self.terminate(MirTerm::Branch {
                            cond: gc,
                            then_bb: body_bb,
                            else_bb: next_bb,
                        });
                    }

                    self.switch_to(body_bb);
                    self.scopes.push(IndexMap::new());
                    for (bname, &(slot, ref bty)) in &bound_slots {
                        self.bind_var(bname.clone(), slot, bty.clone());
                    }
                    if let Some((av, at)) = self.lower_expr(&arm.body) {
                        if let Some(slot) = result_slot {
                            let av = if mty == MirTy::F64 {
                                self.ensure_f64(av, &at)
                            } else {
                                av
                            };
                            self.emit(MirInst::Copy { dst: slot, src: av });
                        }
                    }
                    self.scopes.pop();
                    self.terminate(MirTerm::Jump(merge_bb));

                    self.switch_to(next_bb);
                }

                // Fallback if no arm matched at runtime
                if let Some(slot) = result_slot {
                    if let Some(def) = self.emit_default_val(mty) {
                        self.emit(MirInst::Copy { dst: slot, src: def });
                    }
                }
                self.terminate(MirTerm::Jump(merge_bb));
                self.switch_to(merge_bb);
                result_slot.map(|s| (s, inferred_ty))
            }
            _ => None,
        }
    }

    fn resolve_unit_scale(&self, span_start: u32, span_end: u32, unit: &UnitExpr) -> UnitScale {
        if self.ctx.in_pkg_expr {
            self.ctx
                .cur_pkg
                .as_ref()
                .and_then(|p| self.ctx.checked.pkg_unit_scales.get(p))
                .and_then(|m| m.get(&(span_start, span_end)))
                .copied()
                .or_else(|| self.ctx.units.resolve(unit).ok().map(|u| u.scale))
                .unwrap_or(UnitScale::IDENTITY)
        } else {
            self.ctx
                .checked
                .unit_scales
                .get(&(span_start, span_end))
                .copied()
                .or_else(|| self.ctx.units.resolve(unit).ok().map(|u| u.scale))
                .unwrap_or(UnitScale::IDENTITY)
        }
    }

    fn apply_unit_scale(
        &mut self,
        val: LocalId,
        ty: &Ty,
        scale: UnitScale,
        inverse: bool,
    ) -> LocalId {
        if scale == UnitScale::IDENTITY {
            if matches!(ty, Ty::Int) {
                return self.ensure_f64(val, ty);
            }
            return val;
        }
        let factor = if inverse {
            1.0 / scale.factor
        } else {
            scale.factor
        };
        match ty {
            Ty::Vec(_, _) => {
                let f = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat {
                    dst: f,
                    val: factor,
                });
                let mut cur = val;
                if inverse && scale.offset != 0.0 {
                    let neg_off = self.new_local(MirTy::F64);
                    self.emit(MirInst::ConstFloat {
                        dst: neg_off,
                        val: -scale.offset,
                    });
                    let shifted = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(shifted),
                        symbol: "sci_vec_add_scalar".into(),
                        args: vec![cur, neg_off],
                        ret_ty: MirTy::Ptr,
                    });
                    cur = shifted;
                }
                let scaled = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(scaled),
                    symbol: "sci_vec_scale".into(),
                    args: vec![cur, f],
                    ret_ty: MirTy::Ptr,
                });
                if !inverse && scale.offset != 0.0 {
                    let off = self.new_local(MirTy::F64);
                    self.emit(MirInst::ConstFloat {
                        dst: off,
                        val: scale.offset,
                    });
                    let out = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(out),
                        symbol: "sci_vec_add_scalar".into(),
                        args: vec![scaled, off],
                        ret_ty: MirTy::Ptr,
                    });
                    out
                } else {
                    scaled
                }
            }
            Ty::Mat(_, _, _) => {
                let f = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat {
                    dst: f,
                    val: factor,
                });
                let out = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(out),
                    symbol: "sci_mat_scale".into(),
                    args: vec![val, f],
                    ret_ty: MirTy::Ptr,
                });
                out
            }
            _ => {
                let mut v = self.ensure_f64(val, ty);
                if inverse && scale.offset != 0.0 {
                    let off = self.new_local(MirTy::F64);
                    self.emit(MirInst::ConstFloat {
                        dst: off,
                        val: scale.offset,
                    });
                    let sub = self.new_local(MirTy::F64);
                    self.emit(MirInst::Binary {
                        dst: sub,
                        op: MirBinOp::FSub,
                        lhs: v,
                        rhs: off,
                    });
                    v = sub;
                }
                if (factor - 1.0).abs() > 1e-15 {
                    let f = self.new_local(MirTy::F64);
                    self.emit(MirInst::ConstFloat {
                        dst: f,
                        val: factor,
                    });
                    let mul = self.new_local(MirTy::F64);
                    self.emit(MirInst::Binary {
                        dst: mul,
                        op: MirBinOp::FMul,
                        lhs: v,
                        rhs: f,
                    });
                    v = mul;
                }
                if !inverse && scale.offset != 0.0 {
                    let off = self.new_local(MirTy::F64);
                    self.emit(MirInst::ConstFloat {
                        dst: off,
                        val: scale.offset,
                    });
                    let add = self.new_local(MirTy::F64);
                    self.emit(MirInst::Binary {
                        dst: add,
                        op: MirBinOp::FAdd,
                        lhs: v,
                        rhs: off,
                    });
                    v = add;
                }
                v
            }
        }
    }

    fn lower_binary(
        &mut self,
        op: BinaryOp,
        lhs: &Expr,
        rhs: &Expr,
        inferred_ty: Ty,
    ) -> Option<(LocalId, Ty)> {
        // Pipe operator `x |> f(a, b)` or `x |> f`: prepend `lhs` as first argument.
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
                    self.lower_call(callee, &new_args, *broadcast, inferred_ty)
                }
                _ => self.lower_call(rhs, &new_args, false, inferred_ty),
            };
        }

        let (lv, lt) = self.lower_expr(lhs)?;
        let (rv, rt) = self.lower_expr(rhs)?;

        // Option, Result & Tuple structural equality
        if matches!(op, BinaryOp::Eq | BinaryOp::Ne)
            && (matches!(&lt, Ty::Option(_) | Ty::Result(_, _) | Ty::Tuple(_))
                || matches!(&rt, Ty::Option(_) | Ty::Result(_, _) | Ty::Tuple(_)))
        {
            let eq = self.emit_value_eq(lv, &lt, rv, &rt);
            if op == BinaryOp::Eq {
                return Some((eq, Ty::Bool));
            }
            let ne = self.new_local(MirTy::Bool);
            self.emit(MirInst::Unary {
                dst: ne,
                op: MirUnaryOp::Not,
                src: eq,
            });
            return Some((ne, Ty::Bool));
        }

        // Elementwise comparisons (`.==`, `.!=`, `.<`, `.<=`, `.>`, `.>=`)
        if let Some(cmp_code) = match op {
            BinaryOp::DotEq => Some(0i64),
            BinaryOp::DotNe => Some(1),
            BinaryOp::DotLt => Some(2),
            BinaryOp::DotLe => Some(3),
            BinaryOp::DotGt => Some(4),
            BinaryOp::DotGe => Some(5),
            _ => None,
        } {
            let code_loc = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt {
                dst: code_loc,
                val: cmp_code,
            });
            match (&lt, &rt) {
                (Ty::Vec(_, _), Ty::Vec(_, _)) => {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_cmp".into(),
                        args: vec![lv, rv, code_loc],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                (Ty::Vec(_, _), s) if s.is_numeric() || *s == Ty::Bool => {
                    let sf = self.ensure_f64(rv, s);
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_cmp_scalar".into(),
                        args: vec![lv, sf, code_loc],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                (s, Ty::Vec(_, _)) if s.is_numeric() || *s == Ty::Bool => {
                    let sf = self.ensure_f64(lv, s);
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_cmp_scalar_lhs".into(),
                        args: vec![sf, rv, code_loc],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                (Ty::Mat(_, _, _), Ty::Mat(_, _, _)) => {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_mat_cmp".into(),
                        args: vec![lv, rv, code_loc],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                (Ty::Mat(_, _, _), s) if s.is_numeric() || *s == Ty::Bool => {
                    let sf = self.ensure_f64(rv, s);
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_mat_cmp_scalar".into(),
                        args: vec![lv, sf, code_loc],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                (s, Ty::Mat(_, _, _)) if s.is_numeric() || *s == Ty::Bool => {
                    let sf = self.ensure_f64(lv, s);
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_mat_cmp_scalar_lhs".into(),
                        args: vec![sf, rv, code_loc],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                _ => {}
            }
        }

        // Matrix & Vector runtime operations
        match (&lt, &rt, op) {
            (Ty::Mat(_, _, _), Ty::Vec(_, _), BinaryOp::Mul) => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_mat_mul_vec".into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Ptr,
                });
                return Some((dst, inferred_ty));
            }
            (Ty::Mat(_, _, _), Ty::Mat(_, _, _), BinaryOp::Mul) => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_mat_mul_mat".into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Ptr,
                });
                return Some((dst, inferred_ty));
            }
            (Ty::Mat(_, _, _), Ty::Vec(_, _), BinaryOp::Solve) => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_mat_solve".into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Ptr,
                });
                return Some((dst, inferred_ty));
            }
            (Ty::Mat(_, _, _), Ty::Mat(_, _, _), BinaryOp::Add | BinaryOp::DotAdd) => {
                return Some((self.rt_vec2("sci_mat_add", lv, rv), inferred_ty));
            }
            (Ty::Mat(_, _, _), Ty::Mat(_, _, _), BinaryOp::Sub | BinaryOp::DotSub) => {
                return Some((self.rt_vec2("sci_mat_sub", lv, rv), inferred_ty));
            }
            (Ty::Mat(_, _, _), Ty::Mat(_, _, _), BinaryOp::DotMul) => {
                return Some((self.rt_vec2("sci_mat_mul_elem", lv, rv), inferred_ty));
            }
            (Ty::Mat(_, _, _), Ty::Mat(_, _, _), BinaryOp::DotDiv) => {
                return Some((self.rt_vec2("sci_mat_div_elem", lv, rv), inferred_ty));
            }
            (Ty::Mat(_, _, _), s, BinaryOp::Mul | BinaryOp::DotMul) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                return Some((self.rt_vec2("sci_mat_scale", lv, sf), inferred_ty));
            }
            (s, Ty::Mat(_, _, _), BinaryOp::Mul | BinaryOp::DotMul) if s.is_numeric() => {
                let sf = self.ensure_f64(lv, s);
                return Some((self.rt_vec2("sci_mat_scale", rv, sf), inferred_ty));
            }
            (Ty::Mat(_, _, _), s, BinaryOp::Div | BinaryOp::DotDiv) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                let one = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat { dst: one, val: 1.0 });
                let inv = self.new_local(MirTy::F64);
                self.emit(MirInst::Binary {
                    dst: inv,
                    op: MirBinOp::FDiv,
                    lhs: one,
                    rhs: sf,
                });
                return Some((self.rt_vec2("sci_mat_scale", lv, inv), inferred_ty));
            }
            (Ty::Mat(_, _, _), s, BinaryOp::DotAdd) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                return Some((self.rt_vec2("sci_mat_add_scalar", lv, sf), inferred_ty));
            }
            (s, Ty::Mat(_, _, _), BinaryOp::DotAdd) if s.is_numeric() => {
                let sf = self.ensure_f64(lv, s);
                return Some((self.rt_vec2("sci_mat_add_scalar", rv, sf), inferred_ty));
            }
            (Ty::Mat(_, _, _), s, BinaryOp::DotSub) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                let neg = self.new_local(MirTy::F64);
                self.emit(MirInst::Unary {
                    dst: neg,
                    op: MirUnaryOp::FNeg,
                    src: sf,
                });
                return Some((self.rt_vec2("sci_mat_add_scalar", lv, neg), inferred_ty));
            }
            (Ty::Mat(_, _, _), s, BinaryOp::DotPow) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                return Some((self.rt_vec2("sci_mat_pow_scalar", lv, sf), inferred_ty));
            }
            (Ty::Mat(_, _, _), Ty::Mat(_, _, _), BinaryOp::Eq) => {
                let dst = self.new_local(MirTy::Bool);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_mat_eq".into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Bool,
                });
                return Some((dst, Ty::Bool));
            }
            (Ty::Mat(_, _, _), Ty::Mat(_, _, _), BinaryOp::Ne) => {
                let eq = self.new_local(MirTy::Bool);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(eq),
                    symbol: "sci_mat_eq".into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Bool,
                });
                let dst = self.new_local(MirTy::Bool);
                self.emit(MirInst::Unary {
                    dst,
                    op: MirUnaryOp::Not,
                    src: eq,
                });
                return Some((dst, Ty::Bool));
            }
            (Ty::Vec(e1, _), Ty::Vec(e2, _), BinaryOp::Eq) => {
                let sym = if **e1 == Ty::Str && **e2 == Ty::Str {
                    "sci_str_vec_eq"
                } else if self.ctx.is_obj_vec(&lt) {
                    "sci_obj_vec_eq"
                } else {
                    "sci_vec_eq"
                };
                let dst = self.new_local(MirTy::Bool);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: sym.into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Bool,
                });
                return Some((dst, Ty::Bool));
            }
            (Ty::Vec(e1, _), Ty::Vec(e2, _), BinaryOp::Ne) => {
                let sym = if **e1 == Ty::Str && **e2 == Ty::Str {
                    "sci_str_vec_eq"
                } else if self.ctx.is_obj_vec(&lt) {
                    "sci_obj_vec_eq"
                } else {
                    "sci_vec_eq"
                };
                let eq = self.new_local(MirTy::Bool);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(eq),
                    symbol: sym.into(),
                    args: vec![lv, rv],
                    ret_ty: MirTy::Bool,
                });
                let dst = self.new_local(MirTy::Bool);
                self.emit(MirInst::Unary {
                    dst,
                    op: MirUnaryOp::Not,
                    src: eq,
                });
                return Some((dst, Ty::Bool));
            }
            (Ty::Vec(e1, _), Ty::Vec(e2, _), BinaryOp::Add | BinaryOp::DotAdd)
                if **e1 == Ty::Str && **e2 == Ty::Str =>
            {
                return Some((self.rt_vec2("sci_str_vec_add", lv, rv), inferred_ty));
            }
            (Ty::Vec(e1, _), Ty::Str, BinaryOp::DotAdd) if **e1 == Ty::Str => {
                return Some((self.rt_vec2("sci_str_vec_add_scalar", lv, rv), inferred_ty));
            }
            (Ty::Str, Ty::Vec(e2, _), BinaryOp::DotAdd) if **e2 == Ty::Str => {
                return Some((
                    self.rt_vec2("sci_str_vec_prepend_scalar", lv, rv),
                    inferred_ty,
                ));
            }
            (Ty::Vec(_, _), Ty::Vec(_, _), BinaryOp::Add | BinaryOp::DotAdd) => {
                return Some((self.rt_vec2("sci_vec_add", lv, rv), inferred_ty));
            }
            (Ty::Vec(_, _), Ty::Vec(_, _), BinaryOp::Sub | BinaryOp::DotSub) => {
                return Some((self.rt_vec2("sci_vec_sub", lv, rv), inferred_ty));
            }
            (Ty::Vec(_, _), Ty::Vec(_, _), BinaryOp::DotMul) => {
                return Some((self.rt_vec2("sci_vec_mul", lv, rv), inferred_ty));
            }
            (Ty::Vec(_, _), Ty::Vec(_, _), BinaryOp::DotDiv) => {
                return Some((self.rt_vec2("sci_vec_div", lv, rv), inferred_ty));
            }
            (Ty::Vec(_, _), s, BinaryOp::Mul | BinaryOp::DotMul) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                return Some((self.rt_vec2("sci_vec_scale", lv, sf), inferred_ty));
            }
            (s, Ty::Vec(_, _), BinaryOp::Mul | BinaryOp::DotMul) if s.is_numeric() => {
                let sf = self.ensure_f64(lv, s);
                return Some((self.rt_vec2("sci_vec_scale", rv, sf), inferred_ty));
            }
            (Ty::Vec(_, _), s, BinaryOp::Div | BinaryOp::DotDiv) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                let one = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat { dst: one, val: 1.0 });
                let inv = self.new_local(MirTy::F64);
                self.emit(MirInst::Binary {
                    dst: inv,
                    op: MirBinOp::FDiv,
                    lhs: one,
                    rhs: sf,
                });
                return Some((self.rt_vec2("sci_vec_scale", lv, inv), inferred_ty));
            }
            (Ty::Vec(_, _), s, BinaryOp::DotAdd) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                return Some((self.rt_vec2("sci_vec_add_scalar", lv, sf), inferred_ty));
            }
            (Ty::Vec(_, _), s, BinaryOp::DotSub) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                let neg = self.new_local(MirTy::F64);
                self.emit(MirInst::Unary {
                    dst: neg,
                    op: MirUnaryOp::FNeg,
                    src: sf,
                });
                return Some((self.rt_vec2("sci_vec_add_scalar", lv, neg), inferred_ty));
            }
            (Ty::Vec(_, _), s, BinaryOp::DotPow) if s.is_numeric() => {
                let sf = self.ensure_f64(rv, s);
                return Some((self.rt_vec2("sci_vec_pow_scalar", lv, sf), inferred_ty));
            }
            _ => {}
        }

        // Scalar integer vs float operations
        let both_int = lt == Ty::Int && rt == Ty::Int;
        if both_int {
            let (mop, res_ty, mty) = match op {
                BinaryOp::Add => (MirBinOp::IAdd, Ty::Int, MirTy::I64),
                BinaryOp::Sub => (MirBinOp::ISub, Ty::Int, MirTy::I64),
                BinaryOp::Mul => (MirBinOp::IMul, Ty::Int, MirTy::I64),
                BinaryOp::Div => {
                    let lf = self.ensure_f64(lv, &lt);
                    let rf = self.ensure_f64(rv, &rt);
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::Binary {
                        dst,
                        op: MirBinOp::FDiv,
                        lhs: lf,
                        rhs: rf,
                    });
                    return Some((dst, Ty::float_dimless()));
                }
                BinaryOp::Rem => (MirBinOp::IRem, Ty::Int, MirTy::I64),
                BinaryOp::Eq => (MirBinOp::IEq, Ty::Bool, MirTy::Bool),
                BinaryOp::Ne => (MirBinOp::INe, Ty::Bool, MirTy::Bool),
                BinaryOp::Lt => (MirBinOp::ILt, Ty::Bool, MirTy::Bool),
                BinaryOp::Le => (MirBinOp::ILe, Ty::Bool, MirTy::Bool),
                BinaryOp::Gt => (MirBinOp::IGt, Ty::Bool, MirTy::Bool),
                BinaryOp::Ge => (MirBinOp::IGe, Ty::Bool, MirTy::Bool),
                BinaryOp::Pow => {
                    let lf = self.ensure_f64(lv, &lt);
                    let pf = if let Some(exp) = const_f64_expr(rhs).and_then(|c| self.emit_const_fpow(lf, c)) {
                        exp
                    } else {
                        let rf = self.ensure_f64(rv, &rt);
                        let p = self.new_local(MirTy::F64);
                        self.emit(MirInst::Binary {
                            dst: p,
                            op: MirBinOp::FPow,
                            lhs: lf,
                            rhs: rf,
                        });
                        p
                    };
                    if inferred_ty == Ty::Int {
                        let pi = self.new_local(MirTy::I64);
                        self.emit(MirInst::Unary {
                            dst: pi,
                            op: MirUnaryOp::F2I,
                            src: pf,
                        });
                        return Some((pi, Ty::Int));
                    }
                    return Some((pf, inferred_ty));
                }
                _ => return None,
            };
            let dst = self.new_local(mty);
            self.emit(MirInst::Binary {
                dst,
                op: mop,
                lhs: lv,
                rhs: rv,
            });
            return Some((dst, res_ty));
        }

        if lt == Ty::Str && rt == Ty::Str {
            match op {
                BinaryOp::Eq => {
                    let dst = self.new_local(MirTy::Bool);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_eq".into(),
                        args: vec![lv, rv],
                        ret_ty: MirTy::Bool,
                    });
                    return Some((dst, Ty::Bool));
                }
                BinaryOp::Ne => {
                    let eq = self.new_local(MirTy::Bool);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(eq),
                        symbol: "sci_str_eq".into(),
                        args: vec![lv, rv],
                        ret_ty: MirTy::Bool,
                    });
                    let dst = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Unary {
                        dst,
                        op: MirUnaryOp::Not,
                        src: eq,
                    });
                    return Some((dst, Ty::Bool));
                }
                BinaryOp::Add => {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_concat".into(),
                        args: vec![lv, rv],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, Ty::Str));
                }
                _ => return None,
            }
        }

        if lt == Ty::Bool && rt == Ty::Bool {
            let mop = match op {
                BinaryOp::And => MirBinOp::And,
                BinaryOp::Or => MirBinOp::Or,
                BinaryOp::Eq => MirBinOp::IEq,
                BinaryOp::Ne => MirBinOp::INe,
                _ => return None,
            };
            let dst = self.new_local(MirTy::Bool);
            self.emit(MirInst::Binary {
                dst,
                op: mop,
                lhs: lv,
                rhs: rv,
            });
            return Some((dst, Ty::Bool));
        }

        // Float scalar operations
        let lf = self.ensure_f64(lv, &lt);
        if matches!(op, BinaryOp::Pow | BinaryOp::DotPow) {
            if let Some(pf) = const_f64_expr(rhs).and_then(|c| self.emit_const_fpow(lf, c)) {
                return Some((pf, inferred_ty));
            }
        }
        let rf = self.ensure_f64(rv, &rt);
        let (mop, res_ty, mty) = match op {
            BinaryOp::Add | BinaryOp::DotAdd => (MirBinOp::FAdd, inferred_ty, MirTy::F64),
            BinaryOp::Sub | BinaryOp::DotSub => (MirBinOp::FSub, inferred_ty, MirTy::F64),
            BinaryOp::Mul | BinaryOp::DotMul => (MirBinOp::FMul, inferred_ty, MirTy::F64),
            BinaryOp::Div | BinaryOp::DotDiv => (MirBinOp::FDiv, inferred_ty, MirTy::F64),
            BinaryOp::Pow | BinaryOp::DotPow => (MirBinOp::FPow, inferred_ty, MirTy::F64),
            BinaryOp::Eq => (MirBinOp::FEq, Ty::Bool, MirTy::Bool),
            BinaryOp::Ne => (MirBinOp::FNe, Ty::Bool, MirTy::Bool),
            BinaryOp::Lt => (MirBinOp::FLt, Ty::Bool, MirTy::Bool),
            BinaryOp::Le => (MirBinOp::FLe, Ty::Bool, MirTy::Bool),
            BinaryOp::Gt => (MirBinOp::FGt, Ty::Bool, MirTy::Bool),
            BinaryOp::Ge => (MirBinOp::FGe, Ty::Bool, MirTy::Bool),
            _ => return None,
        };
        let dst = self.new_local(mty);
        self.emit(MirInst::Binary {
            dst,
            op: mop,
            lhs: lf,
            rhs: rf,
        });
        Some((dst, res_ty))
    }

    fn emit_const_fpow(&mut self, base: LocalId, exp: f64) -> Option<LocalId> {
        if exp == 0.0 {
            let one = self.new_local(MirTy::F64);
            self.emit(MirInst::ConstFloat { dst: one, val: 1.0 });
            return Some(one);
        }
        if exp == 1.0 {
            return Some(base);
        }
        if exp == 2.0 {
            let b2 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b2, op: MirBinOp::FMul, lhs: base, rhs: base });
            return Some(b2);
        }
        if exp == 3.0 {
            let b2 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b2, op: MirBinOp::FMul, lhs: base, rhs: base });
            let b3 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b3, op: MirBinOp::FMul, lhs: b2, rhs: base });
            return Some(b3);
        }
        if exp == 4.0 {
            let b2 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b2, op: MirBinOp::FMul, lhs: base, rhs: base });
            let b4 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b4, op: MirBinOp::FMul, lhs: b2, rhs: b2 });
            return Some(b4);
        }
        if exp == 5.0 {
            let b2 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b2, op: MirBinOp::FMul, lhs: base, rhs: base });
            let b4 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b4, op: MirBinOp::FMul, lhs: b2, rhs: b2 });
            let b5 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b5, op: MirBinOp::FMul, lhs: b4, rhs: base });
            return Some(b5);
        }
        if exp == -1.0 {
            let one = self.new_local(MirTy::F64);
            self.emit(MirInst::ConstFloat { dst: one, val: 1.0 });
            let inv = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: inv, op: MirBinOp::FDiv, lhs: one, rhs: base });
            return Some(inv);
        }
        if exp == -2.0 {
            let b2 = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: b2, op: MirBinOp::FMul, lhs: base, rhs: base });
            let one = self.new_local(MirTy::F64);
            self.emit(MirInst::ConstFloat { dst: one, val: 1.0 });
            let inv = self.new_local(MirTy::F64);
            self.emit(MirInst::Binary { dst: inv, op: MirBinOp::FDiv, lhs: one, rhs: b2 });
            return Some(inv);
        }
        if exp == 0.5 {
            let s = self.new_local(MirTy::F64);
            self.emit(MirInst::Unary { dst: s, op: MirUnaryOp::Sqrt, src: base });
            return Some(s);
        }
        None
    }

    fn emit_sign(&mut self, x: LocalId) -> LocalId {
        let zero = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat { dst: zero, val: 0.0 });
        let one = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat { dst: one, val: 1.0 });
        let neg_one = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat { dst: neg_one, val: -1.0 });
        let nan = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat { dst: nan, val: f64::NAN });

        let is_eq = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: is_eq, op: MirBinOp::FEq, lhs: x, rhs: zero });
        let s0 = self.new_local(MirTy::F64);
        self.emit(MirInst::Select { dst: s0, cond: is_eq, then_val: zero, else_val: nan });

        let is_lt = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: is_lt, op: MirBinOp::FLt, lhs: x, rhs: zero });
        let s1 = self.new_local(MirTy::F64);
        self.emit(MirInst::Select { dst: s1, cond: is_lt, then_val: neg_one, else_val: s0 });

        let is_gt = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: is_gt, op: MirBinOp::FGt, lhs: x, rhs: zero });
        let dst = self.new_local(MirTy::F64);
        self.emit(MirInst::Select { dst, cond: is_gt, then_val: one, else_val: s1 });
        dst
    }

    fn emit_clamp_i64(&mut self, x: LocalId, lo: LocalId, hi: LocalId) -> LocalId {
        let bad = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: bad, op: MirBinOp::IGt, lhs: lo, rhs: hi });
        let err_bb = self.new_block();
        let ok_bb = self.new_block();
        let done_bb = self.new_block();
        let dst = self.new_local(MirTy::I64);
        self.terminate(MirTerm::Branch { cond: bad, then_bb: err_bb, else_bb: ok_bb });

        self.switch_to(err_bb);
        let str_id = self.ctx.intern_str("clamp bounds invalid: lo > hi".into());
        self.emit(MirInst::RuntimeCallWithStr {
            dst: None,
            symbol: "sci_panic_static".into(),
            prefix_args: Vec::new(),
            str_id,
            ret_ty: MirTy::Void,
        });
        self.emit(MirInst::Copy { dst, src: x });
        self.terminate(MirTerm::Jump(done_bb));

        self.switch_to(ok_bb);
        let lt_lo = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: lt_lo, op: MirBinOp::ILt, lhs: x, rhs: lo });
        let c1 = self.new_local(MirTy::I64);
        self.emit(MirInst::Select { dst: c1, cond: lt_lo, then_val: lo, else_val: x });
        let gt_hi = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: gt_hi, op: MirBinOp::IGt, lhs: c1, rhs: hi });
        let c2 = self.new_local(MirTy::I64);
        self.emit(MirInst::Select { dst: c2, cond: gt_hi, then_val: hi, else_val: c1 });
        self.emit(MirInst::Copy { dst, src: c2 });
        self.terminate(MirTerm::Jump(done_bb));

        self.switch_to(done_bb);
        dst
    }

    fn emit_clamp_f64(&mut self, x: LocalId, lo: LocalId, hi: LocalId) -> LocalId {
        let bad = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: bad, op: MirBinOp::FGt, lhs: lo, rhs: hi });
        let err_bb = self.new_block();
        let ok_bb = self.new_block();
        let done_bb = self.new_block();
        let dst = self.new_local(MirTy::F64);
        self.terminate(MirTerm::Branch { cond: bad, then_bb: err_bb, else_bb: ok_bb });

        self.switch_to(err_bb);
        let str_id = self.ctx.intern_str("clamp bounds invalid: lo > hi".into());
        self.emit(MirInst::RuntimeCallWithStr {
            dst: None,
            symbol: "sci_panic_static".into(),
            prefix_args: Vec::new(),
            str_id,
            ret_ty: MirTy::Void,
        });
        self.emit(MirInst::Copy { dst, src: x });
        self.terminate(MirTerm::Jump(done_bb));

        self.switch_to(ok_bb);
        let lt_lo = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: lt_lo, op: MirBinOp::FLt, lhs: x, rhs: lo });
        let c1 = self.new_local(MirTy::F64);
        self.emit(MirInst::Select { dst: c1, cond: lt_lo, then_val: lo, else_val: x });
        let gt_hi = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: gt_hi, op: MirBinOp::FGt, lhs: c1, rhs: hi });
        let c2 = self.new_local(MirTy::F64);
        self.emit(MirInst::Select { dst: c2, cond: gt_hi, then_val: hi, else_val: c1 });
        self.emit(MirInst::Copy { dst, src: c2 });
        self.terminate(MirTerm::Jump(done_bb));

        self.switch_to(done_bb);
        dst
    }

    fn is_broadcast_root(&self, expr: &Expr, kind: BroadcastKind) -> bool {
        match &expr.kind {
            ExprKind::Binary { op, lhs, rhs } => {
                let (Some(lt), Some(rt)) =
                    (self.lookup_expr_ty(lhs.span), self.lookup_expr_ty(rhs.span))
                else {
                    return false;
                };
                broadcast_bin_op(*op, &lt, &rt, kind).is_some()
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self
                .lookup_expr_ty(inner.span)
                .is_some_and(|t| is_matching_numeric_container(&t, kind)),
            ExprKind::Call {
                callee,
                args,
                broadcast,
            } => broadcast_call_op(callee, args, *broadcast).is_some_and(|(_, arg)| {
                self.lookup_expr_ty(arg.span)
                    .is_some_and(|t| is_matching_numeric_container(&t, kind))
            }),
            ExprKind::UnitAttach { expr: inner, unit }
            | ExprKind::UnitConvert { expr: inner, unit } => {
                if !self
                    .lookup_expr_ty(inner.span)
                    .is_some_and(|t| is_matching_numeric_container(&t, kind))
                {
                    return false;
                }
                let scale = self.resolve_unit_scale(expr.span.start, expr.span.end, unit);
                scale != UnitScale::IDENTITY || self.is_broadcast_root(inner, kind)
            }
            _ => false,
        }
    }

    fn build_broadcast_node(
        &mut self,
        expr: &Expr,
        kind: BroadcastKind,
        leaves: &mut Vec<LocalId>,
    ) -> Option<BroadcastNode> {
        if self.is_broadcast_root(expr, kind) {
            match &expr.kind {
                ExprKind::Binary { op, lhs, rhs } => {
                    let lt = self.lookup_expr_ty(lhs.span)?;
                    let rt = self.lookup_expr_ty(rhs.span)?;
                    let mop = broadcast_bin_op(*op, &lt, &rt, kind)?;
                    let lnode = self.build_broadcast_node(lhs, kind, leaves)?;
                    let rnode = self.build_broadcast_node(rhs, kind, leaves)?;
                    return Some(BroadcastNode::Binary {
                        op: mop,
                        lhs: Box::new(lnode),
                        rhs: Box::new(rnode),
                    });
                }
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr: inner,
                } => {
                    let child = self.build_broadcast_node(inner, kind, leaves)?;
                    return Some(BroadcastNode::Unary {
                        op: BroadcastUnaryOp::Neg,
                        child: Box::new(child),
                    });
                }
                ExprKind::Call {
                    callee,
                    args,
                    broadcast,
                } => {
                    let (uop, arg) = broadcast_call_op(callee, args, *broadcast)?;
                    let child = self.build_broadcast_node(arg, kind, leaves)?;
                    return Some(BroadcastNode::Unary {
                        op: uop,
                        child: Box::new(child),
                    });
                }
                ExprKind::UnitAttach { expr: inner, unit }
                | ExprKind::UnitConvert { expr: inner, unit } => {
                    let inverse = matches!(expr.kind, ExprKind::UnitConvert { .. });
                    let scale = self.resolve_unit_scale(expr.span.start, expr.span.end, unit);
                    let mut node = self.build_broadcast_node(inner, kind, leaves)?;
                    if scale != UnitScale::IDENTITY {
                        if inverse && scale.offset != 0.0 {
                            let off = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat {
                                dst: off,
                                val: -scale.offset,
                            });
                            node = BroadcastNode::Binary {
                                op: MirBinOp::FAdd,
                                lhs: Box::new(node),
                                rhs: Box::new(BroadcastNode::Scalar(off, Some(-scale.offset))),
                            };
                        }
                        let factor = if inverse {
                            1.0 / scale.factor
                        } else {
                            scale.factor
                        };
                        if factor != 1.0 {
                            let fac = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat {
                                dst: fac,
                                val: factor,
                            });
                            node = BroadcastNode::Binary {
                                op: MirBinOp::FMul,
                                lhs: Box::new(node),
                                rhs: Box::new(BroadcastNode::Scalar(fac, Some(factor))),
                            };
                        }
                        if !inverse && scale.offset != 0.0 {
                            let off = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat {
                                dst: off,
                                val: scale.offset,
                            });
                            node = BroadcastNode::Binary {
                                op: MirBinOp::FAdd,
                                lhs: Box::new(node),
                                rhs: Box::new(BroadcastNode::Scalar(off, Some(scale.offset))),
                            };
                        }
                    }
                    return Some(node);
                }
                _ => {}
            }
        }

        let cval = const_f64_expr(expr);
        let (val, actual_ty) = self.lower_expr(expr)?;
        if actual_ty.is_numeric() || actual_ty == Ty::Bool {
            let f = self.ensure_f64(val, &actual_ty);
            Some(BroadcastNode::Scalar(f, cval))
        } else if is_matching_broadcast_container(&actual_ty, kind) {
            if !leaves.contains(&val) {
                leaves.push(val);
            }
            Some(BroadcastNode::Leaf(val))
        } else {
            None
        }
    }

    fn try_lower_fused_broadcast(
        &mut self,
        expr: &Expr,
        inferred_ty: &Ty,
    ) -> Option<(LocalId, Ty)> {
        let kind = if is_matching_broadcast_container(inferred_ty, BroadcastKind::Vec) {
            BroadcastKind::Vec
        } else if is_matching_broadcast_container(inferred_ty, BroadcastKind::Mat) {
            BroadcastKind::Mat
        } else {
            return None;
        };

        if !self.is_broadcast_root(expr, kind) {
            return None;
        }

        let mut leaves = Vec::new();
        let node = self.build_broadcast_node(expr, kind, &mut leaves)?;
        if leaves.is_empty() {
            return None;
        }

        let out = match kind {
            BroadcastKind::Vec => self.emit_fused_vec_loop(&node, &leaves),
            BroadcastKind::Mat => self.emit_fused_mat_loop(&node, &leaves),
        };
        Some((out, inferred_ty.clone()))
    }

    fn emit_broadcast_binary(&mut self, op: MirBinOp, l: LocalId, r_node: &BroadcastNode, r: LocalId) -> LocalId {
        if op == MirBinOp::FPow {
            if let BroadcastNode::Scalar(_, Some(c)) = r_node {
                if let Some(pf) = self.emit_const_fpow(l, *c) {
                    return pf;
                }
            }
        }
        if is_float_cmp_op(op) {
            let b = self.new_local(MirTy::Bool);
            self.emit(MirInst::Binary { dst: b, op, lhs: l, rhs: r });
            let f = self.new_local(MirTy::F64);
            self.emit(MirInst::Unary { dst: f, op: MirUnaryOp::B2F, src: b });
            return f;
        }
        let dst = self.new_local(MirTy::F64);
        self.emit(MirInst::Binary { dst, op, lhs: l, rhs: r });
        dst
    }

    fn emit_broadcast_node_vec(
        &mut self,
        node: &BroadcastNode,
        idx: LocalId,
        loaded: &mut IndexMap<LocalId, LocalId>,
    ) -> LocalId {
        match node {
            BroadcastNode::Scalar(s, _) => *s,
            BroadcastNode::Leaf(vec) => {
                if let Some(&cached) = loaded.get(vec) {
                    return cached;
                }
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::VecGet {
                    dst,
                    vec: *vec,
                    idx,
                });
                loaded.insert(*vec, dst);
                dst
            }
            BroadcastNode::Unary { op, child } => {
                let x = self.emit_broadcast_node_vec(child, idx, loaded);
                self.emit_broadcast_unary(*op, x)
            }
            BroadcastNode::Binary { op, lhs, rhs } => {
                let l = self.emit_broadcast_node_vec(lhs, idx, loaded);
                if *op == MirBinOp::FPow {
                    if let BroadcastNode::Scalar(_, Some(c)) = rhs.as_ref() {
                        if let Some(pf) = self.emit_const_fpow(l, *c) {
                            return pf;
                        }
                    }
                }
                let r = self.emit_broadcast_node_vec(rhs, idx, loaded);
                self.emit_broadcast_binary(*op, l, rhs, r)
            }
        }
    }

    fn emit_broadcast_node_mat(
        &mut self,
        node: &BroadcastNode,
        row: LocalId,
        col: LocalId,
        loaded: &mut IndexMap<LocalId, LocalId>,
    ) -> LocalId {
        match node {
            BroadcastNode::Scalar(s, _) => *s,
            BroadcastNode::Leaf(mat) => {
                if let Some(&cached) = loaded.get(mat) {
                    return cached;
                }
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::MatGet {
                    dst,
                    mat: *mat,
                    row,
                    col,
                });
                loaded.insert(*mat, dst);
                dst
            }
            BroadcastNode::Unary { op, child } => {
                let x = self.emit_broadcast_node_mat(child, row, col, loaded);
                self.emit_broadcast_unary(*op, x)
            }
            BroadcastNode::Binary { op, lhs, rhs } => {
                let l = self.emit_broadcast_node_mat(lhs, row, col, loaded);
                if *op == MirBinOp::FPow {
                    if let BroadcastNode::Scalar(_, Some(c)) = rhs.as_ref() {
                        if let Some(pf) = self.emit_const_fpow(l, *c) {
                            return pf;
                        }
                    }
                }
                let r = self.emit_broadcast_node_mat(rhs, row, col, loaded);
                self.emit_broadcast_binary(*op, l, rhs, r)
            }
        }
    }

    fn emit_broadcast_unary(&mut self, op: BroadcastUnaryOp, x: LocalId) -> LocalId {
        let dst = self.new_local(MirTy::F64);
        match op {
            BroadcastUnaryOp::Log10 => {
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_log10".into(),
                    args: vec![x],
                    ret_ty: MirTy::F64,
                });
            }
            _ => {
                let mop = match op {
                    BroadcastUnaryOp::Neg => MirUnaryOp::FNeg,
                    BroadcastUnaryOp::Sin => MirUnaryOp::Sin,
                    BroadcastUnaryOp::Cos => MirUnaryOp::Cos,
                    BroadcastUnaryOp::Tan => MirUnaryOp::Tan,
                    BroadcastUnaryOp::Exp => MirUnaryOp::Exp,
                    BroadcastUnaryOp::Ln => MirUnaryOp::Ln,
                    BroadcastUnaryOp::Sqrt => MirUnaryOp::Sqrt,
                    BroadcastUnaryOp::Abs => MirUnaryOp::Abs,
                    BroadcastUnaryOp::Floor => MirUnaryOp::Floor,
                    BroadcastUnaryOp::Ceil => MirUnaryOp::Ceil,
                    BroadcastUnaryOp::Log10 => unreachable!(),
                };
                self.emit(MirInst::Unary {
                    dst,
                    op: mop,
                    src: x,
                });
            }
        }
        dst
    }

    fn emit_fused_vec_loop(&mut self, node: &BroadcastNode, leaves: &[LocalId]) -> LocalId {
        let out_len = self.new_local(MirTy::I64);
        self.emit(MirInst::VecLen {
            dst: out_len,
            vec: leaves[0],
        });
        for &other in &leaves[1..] {
            let olen = self.new_local(MirTy::I64);
            self.emit(MirInst::VecLen {
                dst: olen,
                vec: other,
            });
            self.emit(MirInst::CheckEq {
                lhs: out_len,
                rhs: olen,
                kind: 0,
            });
        }

        let out_vec = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(out_vec),
            symbol: "sci_vec_new".into(),
            args: vec![out_len],
            ret_ty: MirTy::Ptr,
        });

        let idx = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: idx, val: 0 });
        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let exit_bb = self.new_block();
        self.terminate(MirTerm::Jump(head_bb));

        self.switch_to(head_bb);
        let cmp = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: cmp,
            op: MirBinOp::ILt,
            lhs: idx,
            rhs: out_len,
        });
        self.terminate(MirTerm::Branch {
            cond: cmp,
            then_bb: body_bb,
            else_bb: exit_bb,
        });

        self.switch_to(body_bb);
        let mut loaded = IndexMap::new();
        let val = self.emit_broadcast_node_vec(node, idx, &mut loaded);
        self.emit(MirInst::VecSet {
            vec: out_vec,
            idx,
            val,
        });
        let one = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: one, val: 1 });
        let next = self.new_local(MirTy::I64);
        self.emit(MirInst::Binary {
            dst: next,
            op: MirBinOp::IAdd,
            lhs: idx,
            rhs: one,
        });
        self.emit(MirInst::Copy {
            dst: idx,
            src: next,
        });
        self.terminate(MirTerm::Jump(head_bb));

        self.switch_to(exit_bb);
        out_vec
    }

    fn emit_fused_mat_loop(&mut self, node: &BroadcastNode, leaves: &[LocalId]) -> LocalId {
        let rows = self.new_local(MirTy::I64);
        let cols = self.new_local(MirTy::I64);
        self.emit(MirInst::MatRows {
            dst: rows,
            mat: leaves[0],
        });
        self.emit(MirInst::MatCols {
            dst: cols,
            mat: leaves[0],
        });
        for &other in &leaves[1..] {
            let orows = self.new_local(MirTy::I64);
            let ocols = self.new_local(MirTy::I64);
            self.emit(MirInst::MatRows {
                dst: orows,
                mat: other,
            });
            self.emit(MirInst::MatCols {
                dst: ocols,
                mat: other,
            });
            self.emit(MirInst::CheckEq {
                lhs: rows,
                rhs: orows,
                kind: 1,
            });
            self.emit(MirInst::CheckEq {
                lhs: cols,
                rhs: ocols,
                kind: 2,
            });
        }

        let out_mat = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(out_mat),
            symbol: "sci_mat_new".into(),
            args: vec![rows, cols],
            ret_ty: MirTy::Ptr,
        });

        // Column-major outer `c`, inner `r` for sequential memory writes.
        let c = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: c, val: 0 });
        let col_head = self.new_block();
        let col_body = self.new_block();
        let row_head = self.new_block();
        let row_body = self.new_block();
        let col_step = self.new_block();
        let exit_bb = self.new_block();
        self.terminate(MirTerm::Jump(col_head));

        self.switch_to(col_head);
        let c_cmp = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: c_cmp,
            op: MirBinOp::ILt,
            lhs: c,
            rhs: cols,
        });
        self.terminate(MirTerm::Branch {
            cond: c_cmp,
            then_bb: col_body,
            else_bb: exit_bb,
        });

        self.switch_to(col_body);
        let r = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: r, val: 0 });
        self.terminate(MirTerm::Jump(row_head));

        self.switch_to(row_head);
        let r_cmp = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: r_cmp,
            op: MirBinOp::ILt,
            lhs: r,
            rhs: rows,
        });
        self.terminate(MirTerm::Branch {
            cond: r_cmp,
            then_bb: row_body,
            else_bb: col_step,
        });

        self.switch_to(row_body);
        let mut loaded = IndexMap::new();
        let val = self.emit_broadcast_node_mat(node, r, c, &mut loaded);
        self.emit(MirInst::MatSet {
            mat: out_mat,
            row: r,
            col: c,
            val,
        });
        let one_r = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: one_r, val: 1 });
        let next_r = self.new_local(MirTy::I64);
        self.emit(MirInst::Binary {
            dst: next_r,
            op: MirBinOp::IAdd,
            lhs: r,
            rhs: one_r,
        });
        self.emit(MirInst::Copy {
            dst: r,
            src: next_r,
        });
        self.terminate(MirTerm::Jump(row_head));

        self.switch_to(col_step);
        let one_c = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: one_c, val: 1 });
        let next_c = self.new_local(MirTy::I64);
        self.emit(MirInst::Binary {
            dst: next_c,
            op: MirBinOp::IAdd,
            lhs: c,
            rhs: one_c,
        });
        self.emit(MirInst::Copy {
            dst: c,
            src: next_c,
        });
        self.terminate(MirTerm::Jump(col_head));

        self.switch_to(exit_bb);
        out_mat
    }

    fn emit_fused_vec_reduction(
        &mut self,
        op: ReduceOp,
        node: &BroadcastNode,
        leaves: &[LocalId],
    ) -> LocalId {
        let out_len = self.new_local(MirTy::I64);
        self.emit(MirInst::VecLen {
            dst: out_len,
            vec: leaves[0],
        });
        for &other in &leaves[1..] {
            let olen = self.new_local(MirTy::I64);
            self.emit(MirInst::VecLen {
                dst: olen,
                vec: other,
            });
            self.emit(MirInst::CheckEq {
                lhs: out_len,
                rhs: olen,
                kind: 0,
            });
        }

        let (init_val, step_op) = match op {
            ReduceOp::Sum => (0.0, MirBinOp::FAdd),
            ReduceOp::Min => (f64::INFINITY, MirBinOp::FMin),
            ReduceOp::Max => (f64::NEG_INFINITY, MirBinOp::FMax),
        };
        let acc = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat { dst: acc, val: init_val });

        let idx = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: idx, val: 0 });
        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let exit_bb = self.new_block();
        self.terminate(MirTerm::Jump(head_bb));

        self.switch_to(head_bb);
        let cmp = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: cmp,
            op: MirBinOp::ILt,
            lhs: idx,
            rhs: out_len,
        });
        self.terminate(MirTerm::Branch {
            cond: cmp,
            then_bb: body_bb,
            else_bb: exit_bb,
        });

        self.switch_to(body_bb);
        let mut loaded = IndexMap::new();
        let val = self.emit_broadcast_node_vec(node, idx, &mut loaded);
        let next_acc = self.new_local(MirTy::F64);
        self.emit(MirInst::Binary {
            dst: next_acc,
            op: step_op,
            lhs: acc,
            rhs: val,
        });
        self.emit(MirInst::Copy { dst: acc, src: next_acc });
        let one = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: one, val: 1 });
        let next = self.new_local(MirTy::I64);
        self.emit(MirInst::Binary {
            dst: next,
            op: MirBinOp::IAdd,
            lhs: idx,
            rhs: one,
        });
        self.emit(MirInst::Copy { dst: idx, src: next });
        self.terminate(MirTerm::Jump(head_bb));

        self.switch_to(exit_bb);
        acc
    }

    fn emit_fused_mat_reduction(
        &mut self,
        op: ReduceOp,
        node: &BroadcastNode,
        leaves: &[LocalId],
    ) -> LocalId {
        let rows = self.new_local(MirTy::I64);
        let cols = self.new_local(MirTy::I64);
        self.emit(MirInst::MatRows {
            dst: rows,
            mat: leaves[0],
        });
        self.emit(MirInst::MatCols {
            dst: cols,
            mat: leaves[0],
        });
        for &other in &leaves[1..] {
            let orows = self.new_local(MirTy::I64);
            let ocols = self.new_local(MirTy::I64);
            self.emit(MirInst::MatRows {
                dst: orows,
                mat: other,
            });
            self.emit(MirInst::MatCols {
                dst: ocols,
                mat: other,
            });
            self.emit(MirInst::CheckEq {
                lhs: rows,
                rhs: orows,
                kind: 1,
            });
            self.emit(MirInst::CheckEq {
                lhs: cols,
                rhs: ocols,
                kind: 2,
            });
        }

        let (init_val, step_op) = match op {
            ReduceOp::Sum => (0.0, MirBinOp::FAdd),
            ReduceOp::Min => (f64::INFINITY, MirBinOp::FMin),
            ReduceOp::Max => (f64::NEG_INFINITY, MirBinOp::FMax),
        };
        let acc = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat { dst: acc, val: init_val });

        let c = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: c, val: 0 });
        let col_head = self.new_block();
        let col_body = self.new_block();
        let row_head = self.new_block();
        let row_body = self.new_block();
        let col_step = self.new_block();
        let exit_bb = self.new_block();
        self.terminate(MirTerm::Jump(col_head));

        self.switch_to(col_head);
        let c_cmp = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: c_cmp,
            op: MirBinOp::ILt,
            lhs: c,
            rhs: cols,
        });
        self.terminate(MirTerm::Branch {
            cond: c_cmp,
            then_bb: col_body,
            else_bb: exit_bb,
        });

        self.switch_to(col_body);
        let r = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: r, val: 0 });
        self.terminate(MirTerm::Jump(row_head));

        self.switch_to(row_head);
        let r_cmp = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: r_cmp,
            op: MirBinOp::ILt,
            lhs: r,
            rhs: rows,
        });
        self.terminate(MirTerm::Branch {
            cond: r_cmp,
            then_bb: row_body,
            else_bb: col_step,
        });

        self.switch_to(row_body);
        let mut loaded = IndexMap::new();
        let val = self.emit_broadcast_node_mat(node, r, c, &mut loaded);
        let next_acc = self.new_local(MirTy::F64);
        self.emit(MirInst::Binary {
            dst: next_acc,
            op: step_op,
            lhs: acc,
            rhs: val,
        });
        self.emit(MirInst::Copy { dst: acc, src: next_acc });
        let one_r = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: one_r, val: 1 });
        let next_r = self.new_local(MirTy::I64);
        self.emit(MirInst::Binary {
            dst: next_r,
            op: MirBinOp::IAdd,
            lhs: r,
            rhs: one_r,
        });
        self.emit(MirInst::Copy { dst: r, src: next_r });
        self.terminate(MirTerm::Jump(row_head));

        self.switch_to(col_step);
        let one_c = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: one_c, val: 1 });
        let next_c = self.new_local(MirTy::I64);
        self.emit(MirInst::Binary {
            dst: next_c,
            op: MirBinOp::IAdd,
            lhs: c,
            rhs: one_c,
        });
        self.emit(MirInst::Copy { dst: c, src: next_c });
        self.terminate(MirTerm::Jump(col_head));

        self.switch_to(exit_bb);
        acc
    }

    fn emit_cross(&mut self, a: LocalId, b: LocalId) -> LocalId {
        let len_a = self.new_local(MirTy::I64);
        self.emit(MirInst::VecLen { dst: len_a, vec: a });
        let len_b = self.new_local(MirTy::I64);
        self.emit(MirInst::VecLen { dst: len_b, vec: b });
        let three = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: three, val: 3 });
        let ok_a = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: ok_a, op: MirBinOp::IEq, lhs: len_a, rhs: three });
        let ok_b = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: ok_b, op: MirBinOp::IEq, lhs: len_b, rhs: three });
        let ok = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary { dst: ok, op: MirBinOp::And, lhs: ok_a, rhs: ok_b });

        let fast_bb = self.new_block();
        let slow_bb = self.new_block();
        let done_bb = self.new_block();
        let res = self.new_local(MirTy::Ptr);
        self.terminate(MirTerm::Branch { cond: ok, then_bb: fast_bb, else_bb: slow_bb });

        self.switch_to(fast_bb);
        let i0 = self.new_local(MirTy::I64);
        let i1 = self.new_local(MirTy::I64);
        let i2 = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: i0, val: 0 });
        self.emit(MirInst::ConstInt { dst: i1, val: 1 });
        self.emit(MirInst::ConstInt { dst: i2, val: 2 });
        let a0 = self.new_local(MirTy::F64);
        let a1 = self.new_local(MirTy::F64);
        let a2 = self.new_local(MirTy::F64);
        let b0 = self.new_local(MirTy::F64);
        let b1 = self.new_local(MirTy::F64);
        let b2 = self.new_local(MirTy::F64);
        self.emit(MirInst::VecGet { dst: a0, vec: a, idx: i0 });
        self.emit(MirInst::VecGet { dst: a1, vec: a, idx: i1 });
        self.emit(MirInst::VecGet { dst: a2, vec: a, idx: i2 });
        self.emit(MirInst::VecGet { dst: b0, vec: b, idx: i0 });
        self.emit(MirInst::VecGet { dst: b1, vec: b, idx: i1 });
        self.emit(MirInst::VecGet { dst: b2, vec: b, idx: i2 });

        let p0a = self.new_local(MirTy::F64);
        let p0b = self.new_local(MirTy::F64);
        let c0 = self.new_local(MirTy::F64);
        self.emit(MirInst::Binary { dst: p0a, op: MirBinOp::FMul, lhs: a1, rhs: b2 });
        self.emit(MirInst::Binary { dst: p0b, op: MirBinOp::FMul, lhs: a2, rhs: b1 });
        self.emit(MirInst::Binary { dst: c0, op: MirBinOp::FSub, lhs: p0a, rhs: p0b });

        let p1a = self.new_local(MirTy::F64);
        let p1b = self.new_local(MirTy::F64);
        let c1 = self.new_local(MirTy::F64);
        self.emit(MirInst::Binary { dst: p1a, op: MirBinOp::FMul, lhs: a2, rhs: b0 });
        self.emit(MirInst::Binary { dst: p1b, op: MirBinOp::FMul, lhs: a0, rhs: b2 });
        self.emit(MirInst::Binary { dst: c1, op: MirBinOp::FSub, lhs: p1a, rhs: p1b });

        let p2a = self.new_local(MirTy::F64);
        let p2b = self.new_local(MirTy::F64);
        let c2 = self.new_local(MirTy::F64);
        self.emit(MirInst::Binary { dst: p2a, op: MirBinOp::FMul, lhs: a0, rhs: b1 });
        self.emit(MirInst::Binary { dst: p2b, op: MirBinOp::FMul, lhs: a1, rhs: b0 });
        self.emit(MirInst::Binary { dst: c2, op: MirBinOp::FSub, lhs: p2a, rhs: p2b });

        let out = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(out),
            symbol: "sci_vec_new".into(),
            args: vec![three],
            ret_ty: MirTy::Ptr,
        });
        self.emit(MirInst::VecSet { vec: out, idx: i0, val: c0 });
        self.emit(MirInst::VecSet { vec: out, idx: i1, val: c1 });
        self.emit(MirInst::VecSet { vec: out, idx: i2, val: c2 });
        self.emit(MirInst::Copy { dst: res, src: out });
        self.terminate(MirTerm::Jump(done_bb));

        self.switch_to(slow_bb);
        let err_out = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(err_out),
            symbol: "sci_vec_cross".into(),
            args: vec![a, b],
            ret_ty: MirTy::Ptr,
        });
        self.emit(MirInst::Copy { dst: res, src: err_out });
        self.terminate(MirTerm::Jump(done_bb));

        self.switch_to(done_bb);
        res
    }

    fn emit_compound_vec_op(
        &mut self,
        op: AssignOp,
        lhs_vec: LocalId,
        rhs_val: LocalId,
        rhs_ty: &Ty,
    ) -> Option<LocalId> {
        let is_vec_rhs = matches!(rhs_ty, Ty::Vec(_, _));
        let mop = match (op, is_vec_rhs) {
            (AssignOp::AddAssign | AssignOp::DotAddAssign, true) => MirBinOp::FAdd,
            (AssignOp::SubAssign | AssignOp::DotSubAssign, true) => MirBinOp::FSub,
            (AssignOp::DotMulAssign, true) => MirBinOp::FMul,
            (AssignOp::DotDivAssign, true) => MirBinOp::FDiv,
            (AssignOp::DotAddAssign, false) => MirBinOp::FAdd,
            (AssignOp::DotSubAssign, false) => MirBinOp::FSub,
            (AssignOp::MulAssign | AssignOp::DotMulAssign, false) => MirBinOp::FMul,
            (AssignOp::DivAssign | AssignOp::DotDivAssign, false) => MirBinOp::FDiv,
            _ => return None,
        };
        let (rnode, leaves) = if is_vec_rhs {
            let mut ls = vec![lhs_vec];
            if rhs_val != lhs_vec {
                ls.push(rhs_val);
            }
            (BroadcastNode::Leaf(rhs_val), ls)
        } else {
            let sf = self.ensure_f64(rhs_val, rhs_ty);
            (BroadcastNode::Scalar(sf, None), vec![lhs_vec])
        };
        let node = BroadcastNode::Binary {
            op: mop,
            lhs: Box::new(BroadcastNode::Leaf(lhs_vec)),
            rhs: Box::new(rnode),
        };
        Some(self.emit_fused_vec_loop(&node, &leaves))
    }

    fn emit_compound_mat_op(
        &mut self,
        op: AssignOp,
        lhs_mat: LocalId,
        rhs_val: LocalId,
        rhs_ty: &Ty,
    ) -> Option<LocalId> {
        let is_mat_rhs = matches!(rhs_ty, Ty::Mat(_, _, _));
        let mop = match (op, is_mat_rhs) {
            (AssignOp::AddAssign | AssignOp::DotAddAssign, true) => MirBinOp::FAdd,
            (AssignOp::SubAssign | AssignOp::DotSubAssign, true) => MirBinOp::FSub,
            (AssignOp::DotMulAssign, true) => MirBinOp::FMul,
            (AssignOp::DotDivAssign, true) => MirBinOp::FDiv,
            (AssignOp::DotAddAssign, false) => MirBinOp::FAdd,
            (AssignOp::DotSubAssign, false) => MirBinOp::FSub,
            (AssignOp::MulAssign | AssignOp::DotMulAssign, false) => MirBinOp::FMul,
            (AssignOp::DivAssign | AssignOp::DotDivAssign, false) => MirBinOp::FDiv,
            _ => return None,
        };
        let (rnode, leaves) = if is_mat_rhs {
            let mut ls = vec![lhs_mat];
            if rhs_val != lhs_mat {
                ls.push(rhs_val);
            }
            (BroadcastNode::Leaf(rhs_val), ls)
        } else {
            let sf = self.ensure_f64(rhs_val, rhs_ty);
            (BroadcastNode::Scalar(sf, None), vec![lhs_mat])
        };
        let node = BroadcastNode::Binary {
            op: mop,
            lhs: Box::new(BroadcastNode::Leaf(lhs_mat)),
            rhs: Box::new(rnode),
        };
        Some(self.emit_fused_mat_loop(&node, &leaves))
    }

    fn rt_vec2(&mut self, symbol: &str, a: LocalId, b: LocalId) -> LocalId {
        let dst = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(dst),
            symbol: symbol.into(),
            args: vec![a, b],
            ret_ty: MirTy::Ptr,
        });
        dst
    }

    fn lower_assign(&mut self, op: AssignOp, target: &Expr, value: &Expr) {
        let Some((rhs_val, rhs_ty)) = self.lower_expr(value) else {
            return;
        };
        match &target.kind {
            ExprKind::Ident(name) => {
                if let Some((slot, slot_ty)) = self.lookup_var(name) {
                    if op == AssignOp::Assign {
                        let v = if matches!(slot_ty, Ty::Float(_)) {
                            self.ensure_f64(rhs_val, &rhs_ty)
                        } else {
                            rhs_val
                        };
                        self.emit(MirInst::Copy { dst: slot, src: v });
                    } else if let Ty::Vec(elem_ty, _) = &slot_ty {
                        let new_vec = if **elem_ty == Ty::Str {
                            match (op, &rhs_ty) {
                                (AssignOp::AddAssign | AssignOp::DotAddAssign, Ty::Vec(_, _)) => {
                                    Some(self.rt_vec2("sci_str_vec_add", slot, rhs_val))
                                }
                                (AssignOp::DotAddAssign, Ty::Str) => {
                                    Some(self.rt_vec2("sci_str_vec_add_scalar", slot, rhs_val))
                                }
                                _ => None,
                            }
                        } else {
                            self.emit_compound_vec_op(op, slot, rhs_val, &rhs_ty)
                        };
                        if let Some(nv) = new_vec {
                            self.emit(MirInst::Copy { dst: slot, src: nv });
                        }
                    } else if matches!(slot_ty, Ty::Mat(_, _, _)) {
                        if let Some(nm) = self.emit_compound_mat_op(op, slot, rhs_val, &rhs_ty) {
                            self.emit(MirInst::Copy { dst: slot, src: nm });
                        }
                    } else {
                        let mop = match (slot_ty == Ty::Int, op) {
                            (true, AssignOp::AddAssign) => MirBinOp::IAdd,
                            (true, AssignOp::SubAssign) => MirBinOp::ISub,
                            (true, AssignOp::MulAssign) => MirBinOp::IMul,
                            (true, AssignOp::DivAssign) => MirBinOp::IDiv,
                            (false, AssignOp::AddAssign) => MirBinOp::FAdd,
                            (false, AssignOp::SubAssign) => MirBinOp::FSub,
                            (false, AssignOp::MulAssign) => MirBinOp::FMul,
                            (false, AssignOp::DivAssign) => MirBinOp::FDiv,
                            _ => return,
                        };
                        let rv = if slot_ty == Ty::Int {
                            rhs_val
                        } else {
                            self.ensure_f64(rhs_val, &rhs_ty)
                        };
                        let tmp = self.new_local(self.locals[slot.0 as usize]);
                        self.emit(MirInst::Binary {
                            dst: tmp,
                            op: mop,
                            lhs: slot,
                            rhs: rv,
                        });
                        self.emit(MirInst::Copy { dst: slot, src: tmp });
                    }
                }
            }
            ExprKind::Field {
                target: obj,
                name,
                ..
            } => {
                if let Some((ptr, Ty::Struct(sname))) = self.lower_expr(obj) {
                    let (idx, field_ty) = self
                        .ctx
                        .checked
                        .structs
                        .get(&sname)
                        .and_then(|info| {
                            info.fields
                                .get_full(name)
                                .map(|(i, _, t)| (i, t.clone()))
                        })
                        .unwrap_or((0, rhs_ty.clone()));
                    let field_mty = self.ctx.mir_ty_of(&field_ty);
                    let iloc = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt {
                        dst: iloc,
                        val: idx as i64,
                    });
                    if op == AssignOp::Assign {
                        let val_to_store = if field_mty == MirTy::F64 {
                            self.ensure_f64(rhs_val, &rhs_ty)
                        } else {
                            rhs_val
                        };
                        self.emit_tuple_set(ptr, idx as u32, val_to_store, field_mty);
                    } else if field_mty == MirTy::I64 {
                        let cur = self.emit_tuple_get(ptr, idx as u32, MirTy::I64);
                        let mop = match op {
                            AssignOp::AddAssign => MirBinOp::IAdd,
                            AssignOp::SubAssign => MirBinOp::ISub,
                            AssignOp::MulAssign => MirBinOp::IMul,
                            AssignOp::DivAssign => MirBinOp::IDiv,
                            _ => return,
                        };
                        let tmp = self.new_local(MirTy::I64);
                        self.emit(MirInst::Binary {
                            dst: tmp,
                            op: mop,
                            lhs: cur,
                            rhs: rhs_val,
                        });
                        self.emit_tuple_set(ptr, idx as u32, tmp, MirTy::I64);
                    } else if matches!(field_ty, Ty::Vec(_, _)) {
                        let cur = self.emit_tuple_get(ptr, idx as u32, MirTy::Ptr);
                        if let Some(nv) = self.emit_compound_vec_op(op, cur, rhs_val, &rhs_ty) {
                            self.emit_tuple_set(ptr, idx as u32, nv, MirTy::Ptr);
                        }
                    } else {
                        let rv = self.ensure_f64(rhs_val, &rhs_ty);
                        let cur = self.emit_tuple_get(ptr, idx as u32, MirTy::F64);
                        let mop = match op {
                            AssignOp::AddAssign => MirBinOp::FAdd,
                            AssignOp::SubAssign => MirBinOp::FSub,
                            AssignOp::MulAssign => MirBinOp::FMul,
                            AssignOp::DivAssign => MirBinOp::FDiv,
                            _ => return,
                        };
                        let tmp = self.new_local(MirTy::F64);
                        self.emit(MirInst::Binary {
                            dst: tmp,
                            op: mop,
                            lhs: cur,
                            rhs: rv,
                        });
                        self.emit_tuple_set(ptr, idx as u32, tmp, MirTy::F64);
                    }
                }
            }
            ExprKind::Index {
                target: arr,
                indices,
            } => {
                if let Some((arr_ptr, arr_ty)) = self.lower_expr(arr) {
                    let compound_op = match op {
                        AssignOp::Assign => None,
                        AssignOp::AddAssign | AssignOp::DotAddAssign => Some(MirBinOp::FAdd),
                        AssignOp::SubAssign | AssignOp::DotSubAssign => Some(MirBinOp::FSub),
                        AssignOp::MulAssign | AssignOp::DotMulAssign => Some(MirBinOp::FMul),
                        AssignOp::DivAssign | AssignOp::DotDivAssign => Some(MirBinOp::FDiv),
                    };
                    let op_code_val: i64 = match op {
                        AssignOp::Assign => 0,
                        AssignOp::AddAssign | AssignOp::DotAddAssign => 1,
                        AssignOp::SubAssign | AssignOp::DotSubAssign => 2,
                        AssignOp::MulAssign | AssignOp::DotMulAssign => 3,
                        AssignOp::DivAssign | AssignOp::DotDivAssign => 4,
                    };
                    if matches!(arr_ty, Ty::Vec(_, _)) && indices.len() == 1 {
                        let is_obj = self.ctx.is_obj_vec(&arr_ty);
                        match &indices[0] {
                            IndexArg::Expr(ie) => {
                                if let Some((idx, idx_ty)) = self.lower_expr(ie) {
                                    if matches!(&idx_ty, Ty::Vec(inner, _) if **inner == Ty::Int) {
                                        if is_obj {
                                            self.emit(MirInst::RuntimeCall {
                                                dst: None,
                                                symbol: "sci_obj_vec_scatter".into(),
                                                args: vec![arr_ptr, idx, rhs_val],
                                                ret_ty: MirTy::Void,
                                            });
                                        } else {
                                            let op_loc = self.new_local(MirTy::I64);
                                            self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                                            if matches!(rhs_ty, Ty::Vec(_, _)) {
                                                self.emit(MirInst::RuntimeCall {
                                                    dst: None,
                                                    symbol: "sci_vec_scatter".into(),
                                                    args: vec![arr_ptr, idx, rhs_val, op_loc],
                                                    ret_ty: MirTy::Void,
                                                });
                                            } else {
                                                let fv = self.ensure_f64(rhs_val, &rhs_ty);
                                                self.emit(MirInst::RuntimeCall {
                                                    dst: None,
                                                    symbol: "sci_vec_scatter_scalar".into(),
                                                    args: vec![arr_ptr, idx, fv, op_loc],
                                                    ret_ty: MirTy::Void,
                                                });
                                            }
                                        }
                                    } else if matches!(&idx_ty, Ty::Vec(inner, _) if **inner == Ty::Bool) {
                                        if is_obj {
                                            self.emit(MirInst::RuntimeCall {
                                                dst: None,
                                                symbol: "sci_obj_vec_mask_set".into(),
                                                args: vec![arr_ptr, idx, rhs_val],
                                                ret_ty: MirTy::Void,
                                            });
                                        } else {
                                            let op_loc = self.new_local(MirTy::I64);
                                            self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                                            if matches!(rhs_ty, Ty::Vec(_, _)) {
                                                self.emit(MirInst::RuntimeCall {
                                                    dst: None,
                                                    symbol: "sci_vec_mask_set".into(),
                                                    args: vec![arr_ptr, idx, rhs_val, op_loc],
                                                    ret_ty: MirTy::Void,
                                                });
                                            } else {
                                                let fv = self.ensure_f64(rhs_val, &rhs_ty);
                                                self.emit(MirInst::RuntimeCall {
                                                    dst: None,
                                                    symbol: "sci_vec_mask_set_scalar".into(),
                                                    args: vec![arr_ptr, idx, fv, op_loc],
                                                    ret_ty: MirTy::Void,
                                                });
                                            }
                                        }
                                    } else if is_obj {
                                        let val_to_store = if op == AssignOp::AddAssign
                                            && matches!(&arr_ty, Ty::Vec(e, _) if **e == Ty::Str)
                                        {
                                            let cur = self.new_local(MirTy::Ptr);
                                            self.emit(MirInst::ObjVecGet {
                                                dst: cur,
                                                vec: arr_ptr,
                                                idx,
                                                is_rc: true,
                                            });
                                            let next = self.new_local(MirTy::Ptr);
                                            self.emit(MirInst::RuntimeCall {
                                                dst: Some(next),
                                                symbol: "sci_str_concat".into(),
                                                args: vec![cur, rhs_val],
                                                ret_ty: MirTy::Ptr,
                                            });
                                            next
                                        } else {
                                            rhs_val
                                        };
                                        self.emit(MirInst::RuntimeCall {
                                            dst: None,
                                            symbol: "sci_obj_vec_set".into(),
                                            args: vec![arr_ptr, idx, val_to_store],
                                            ret_ty: MirTy::Void,
                                        });
                                    } else {
                                        let fv = self.ensure_f64(rhs_val, &rhs_ty);
                                        let val_to_store = if let Some(mop) = compound_op {
                                            let cur = self.new_local(MirTy::F64);
                                            self.emit(MirInst::VecGet {
                                                dst: cur,
                                                vec: arr_ptr,
                                                idx,
                                            });
                                            let next = self.new_local(MirTy::F64);
                                            self.emit(MirInst::Binary {
                                                dst: next,
                                                op: mop,
                                                lhs: cur,
                                                rhs: fv,
                                            });
                                            next
                                        } else {
                                            fv
                                        };
                                        self.emit(MirInst::VecSet {
                                            vec: arr_ptr,
                                            idx,
                                            val: val_to_store,
                                        });
                                    }
                                }
                            }
                            IndexArg::FullRange | IndexArg::Range { .. } => {
                                if let Some((s, hs, e, he, inc)) = self.lower_range_spec(&indices[0]) {
                                    if is_obj {
                                        self.emit(MirInst::RuntimeCall {
                                            dst: None,
                                            symbol: "sci_obj_vec_slice_set".into(),
                                            args: vec![arr_ptr, s, hs, e, he, inc, rhs_val],
                                            ret_ty: MirTy::Void,
                                        });
                                    } else {
                                        let op_loc = self.new_local(MirTy::I64);
                                        self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                                        if matches!(rhs_ty, Ty::Vec(_, _)) {
                                            self.emit(MirInst::RuntimeCall {
                                                dst: None,
                                                symbol: "sci_vec_slice_set".into(),
                                                args: vec![arr_ptr, s, hs, e, he, inc, rhs_val, op_loc],
                                                ret_ty: MirTy::Void,
                                            });
                                        } else {
                                            let fv = self.ensure_f64(rhs_val, &rhs_ty);
                                            self.emit(MirInst::RuntimeCall {
                                                dst: None,
                                                symbol: "sci_vec_slice_set_scalar".into(),
                                                args: vec![arr_ptr, s, hs, e, he, inc, fv, op_loc],
                                                ret_ty: MirTy::Void,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    } else if matches!(arr_ty, Ty::Mat(_, _, _)) && indices.len() == 2 {
                        self.lower_mat_index_assign(
                            arr_ptr,
                            &indices[0],
                            &indices[1],
                            rhs_val,
                            &rhs_ty,
                            compound_op,
                            op_code_val,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    fn lower_array(&mut self, rows: &[Vec<Expr>], inferred_ty: Ty) -> Option<(LocalId, Ty)> {
        if rows.len() <= 1 {
            let elems = rows.first().map(|r| r.as_slice()).unwrap_or(&[]);
            let len = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt {
                dst: len,
                val: elems.len() as i64,
            });
            if self.ctx.is_obj_vec(&inferred_ty) {
                let is_rc_loc = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool {
                    dst: is_rc_loc,
                    val: self.ctx.obj_vec_elem_is_rc(&inferred_ty),
                });
                let ptr = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(ptr),
                    symbol: "sci_obj_vec_new".into(),
                    args: vec![len, is_rc_loc],
                    ret_ty: MirTy::Ptr,
                });
                for (i, e) in elems.iter().enumerate() {
                    if let Some((v, _)) = self.lower_expr(e) {
                        let idx = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: idx,
                            val: i as i64,
                        });
                        self.emit(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_obj_vec_set".into(),
                            args: vec![ptr, idx, v],
                            ret_ty: MirTy::Void,
                        });
                    }
                }
                return Some((ptr, inferred_ty));
            }
            let ptr = self.new_local(MirTy::Ptr);
            self.emit(MirInst::RuntimeCall {
                dst: Some(ptr),
                symbol: "sci_vec_new".into(),
                args: vec![len],
                ret_ty: MirTy::Ptr,
            });
            for (i, e) in elems.iter().enumerate() {
                if let Some((v, t)) = self.lower_expr(e) {
                    let fv = self.ensure_f64(v, &t);
                    let idx = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt {
                        dst: idx,
                        val: i as i64,
                    });
                    self.emit(MirInst::VecSet {
                        vec: ptr,
                        idx,
                        val: fv,
                    });
                }
            }
            Some((ptr, inferred_ty))
        } else {
            let nrows = rows.len() as i64;
            let ncols = rows[0].len() as i64;
            let rloc = self.new_local(MirTy::I64);
            let cloc = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt {
                dst: rloc,
                val: nrows,
            });
            self.emit(MirInst::ConstInt {
                dst: cloc,
                val: ncols,
            });
            let ptr = self.new_local(MirTy::Ptr);
            self.emit(MirInst::RuntimeCall {
                dst: Some(ptr),
                symbol: "sci_mat_new".into(),
                args: vec![rloc, cloc],
                ret_ty: MirTy::Ptr,
            });
            for (r, row) in rows.iter().enumerate() {
                for (c, e) in row.iter().enumerate() {
                    if let Some((v, t)) = self.lower_expr(e) {
                        let fv = self.ensure_f64(v, &t);
                        let rl = self.new_local(MirTy::I64);
                        let cl = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: rl,
                            val: r as i64,
                        });
                        self.emit(MirInst::ConstInt {
                            dst: cl,
                            val: c as i64,
                        });
                        self.emit(MirInst::MatSet {
                            mat: ptr,
                            row: rl,
                            col: cl,
                            val: fv,
                        });
                    }
                }
            }
            Some((ptr, inferred_ty))
        }
    }

    fn lower_set_builder(
        &mut self,
        body: &Expr,
        generators: &[(Pattern, Expr)],
        filter: Option<&Expr>,
        inferred_ty: Ty,
    ) -> Option<(LocalId, Ty)> {
        if generators.len() != 1 {
            return None;
        }
        let (pat, iter) = &generators[0];
        let is_obj = self.ctx.is_obj_vec(&inferred_ty);

        if let ExprKind::Range {
            start,
            end,
            inclusive,
        } = &iter.kind
        {
            let (s_val, _) = self.lower_expr(start)?;
            let (e_val, _) = self.lower_expr(end)?;
            let len = self.new_local(MirTy::I64);
            self.emit(MirInst::Binary {
                dst: len,
                op: MirBinOp::ISub,
                lhs: e_val,
                rhs: s_val,
            });
            let raw_len = if *inclusive {
                let one = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: one, val: 1 });
                let l = self.new_local(MirTy::I64);
                self.emit(MirInst::Binary {
                    dst: l,
                    op: MirBinOp::IAdd,
                    lhs: len,
                    rhs: one,
                });
                l
            } else {
                len
            };

            let init_len = if filter.is_some() {
                let z = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: z, val: 0 });
                z
            } else {
                // Clamp negative length (e.g. `5..2`) to 0 so we produce an empty vector cleanly.
                let zero = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: zero, val: 0 });
                let is_neg = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: is_neg,
                    op: MirBinOp::ILt,
                    lhs: raw_len,
                    rhs: zero,
                });
                let clamped = self.new_local(MirTy::I64);
                let neg_bb = self.new_block();
                let pos_bb = self.new_block();
                let done_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: is_neg,
                    then_bb: neg_bb,
                    else_bb: pos_bb,
                });
                self.switch_to(neg_bb);
                self.emit(MirInst::Copy {
                    dst: clamped,
                    src: zero,
                });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(pos_bb);
                self.emit(MirInst::Copy {
                    dst: clamped,
                    src: raw_len,
                });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(done_bb);
                clamped
            };

            let vec_ptr = self.new_local(MirTy::Ptr);
            if is_obj {
                let is_rc_loc = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool {
                    dst: is_rc_loc,
                    val: self.ctx.obj_vec_elem_is_rc(&inferred_ty),
                });
                self.emit(MirInst::RuntimeCall {
                    dst: Some(vec_ptr),
                    symbol: "sci_obj_vec_new".into(),
                    args: vec![init_len, is_rc_loc],
                    ret_ty: MirTy::Ptr,
                });
            } else {
                self.emit(MirInst::RuntimeCall {
                    dst: Some(vec_ptr),
                    symbol: "sci_vec_new".into(),
                    args: vec![init_len],
                    ret_ty: MirTy::Ptr,
                });
            }

            let i_var = self.new_local(MirTy::I64);
            self.emit(MirInst::Copy {
                dst: i_var,
                src: s_val,
            });
            let pos = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt { dst: pos, val: 0 });

            let head_bb = self.new_block();
            let body_bb = self.new_block();
            let step_bb = self.new_block();
            let exit_bb = self.new_block();
            self.terminate(MirTerm::Jump(head_bb));

            self.switch_to(head_bb);
            let cmp = self.new_local(MirTy::Bool);
            self.emit(MirInst::Binary {
                dst: cmp,
                op: if *inclusive {
                    MirBinOp::ILe
                } else {
                    MirBinOp::ILt
                },
                lhs: i_var,
                rhs: e_val,
            });
            self.terminate(MirTerm::Branch {
                cond: cmp,
                then_bb: body_bb,
                else_bb: exit_bb,
            });

            self.switch_to(body_bb);
            self.scopes.push(IndexMap::new());
            self.bind_pattern(pat, i_var, Ty::Int);
            self.lower_comprehension_emit(body, filter, is_obj, vec_ptr, pos, step_bb);
            self.scopes.pop();

            self.switch_to(step_bb);
            let one = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt { dst: one, val: 1 });
            let ni = self.new_local(MirTy::I64);
            self.emit(MirInst::Binary {
                dst: ni,
                op: MirBinOp::IAdd,
                lhs: i_var,
                rhs: one,
            });
            self.emit(MirInst::Copy { dst: i_var, src: ni });
            self.terminate(MirTerm::Jump(head_bb));

            self.switch_to(exit_bb);
            return Some((vec_ptr, inferred_ty));
        }

        // Iterating over a `Vec<T, ...>`
        let (in_vec, in_ty) = self.lower_expr(iter)?;
        let inner_ty = match &in_ty {
            Ty::Vec(inner, _) => (**inner).clone(),
            _ => return None,
        };
        let in_is_obj = self.ctx.is_obj_vec(&in_ty);
        let in_len = self.new_local(MirTy::I64);
        if in_is_obj {
            self.emit(MirInst::ObjVecLen {
                dst: in_len,
                vec: in_vec,
            });
        } else {
            self.emit(MirInst::VecLen {
                dst: in_len,
                vec: in_vec,
            });
        }

        let init_len = if filter.is_some() {
            let z = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt { dst: z, val: 0 });
            z
        } else {
            in_len
        };

        let vec_ptr = self.new_local(MirTy::Ptr);
        if is_obj {
            let is_rc_loc = self.new_local(MirTy::Bool);
            self.emit(MirInst::ConstBool {
                dst: is_rc_loc,
                val: self.ctx.obj_vec_elem_is_rc(&inferred_ty),
            });
            self.emit(MirInst::RuntimeCall {
                dst: Some(vec_ptr),
                symbol: "sci_obj_vec_new".into(),
                args: vec![init_len, is_rc_loc],
                ret_ty: MirTy::Ptr,
            });
        } else {
            self.emit(MirInst::RuntimeCall {
                dst: Some(vec_ptr),
                symbol: "sci_vec_new".into(),
                args: vec![init_len],
                ret_ty: MirTy::Ptr,
            });
        }

        let idx = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: idx, val: 0 });
        let pos = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: pos, val: 0 });

        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let exit_bb = self.new_block();
        self.terminate(MirTerm::Jump(head_bb));

        self.switch_to(head_bb);
        let cmp = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: cmp,
            op: MirBinOp::ILt,
            lhs: idx,
            rhs: in_len,
        });
        self.terminate(MirTerm::Branch {
            cond: cmp,
            then_bb: body_bb,
            else_bb: exit_bb,
        });

        self.switch_to(body_bb);
        let elem_local = if in_is_obj {
            let elem_mty = self.ctx.mir_ty_of(&inner_ty);
            let dst = self.new_local(elem_mty);
            self.emit(MirInst::ObjVecGet {
                dst,
                vec: in_vec,
                idx,
                is_rc: elem_mty.is_rc(),
            });
            dst
        } else {
            let raw_f = self.new_local(MirTy::F64);
            self.emit(MirInst::VecGet {
                dst: raw_f,
                vec: in_vec,
                idx,
            });
            if inner_ty == Ty::Int {
                let idst = self.new_local(MirTy::I64);
                self.emit(MirInst::Unary {
                    dst: idst,
                    op: MirUnaryOp::F2I,
                    src: raw_f,
                });
                idst
            } else if inner_ty == Ty::Bool {
                let zero = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat { dst: zero, val: 0.0 });
                let bdst = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: bdst,
                    op: MirBinOp::FNe,
                    lhs: raw_f,
                    rhs: zero,
                });
                bdst
            } else {
                raw_f
            }
        };

        self.scopes.push(IndexMap::new());
        self.bind_pattern(pat, elem_local, inner_ty);
        self.lower_comprehension_emit(body, filter, is_obj, vec_ptr, pos, step_bb);
        self.scopes.pop();

        self.switch_to(step_bb);
        let one = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: one, val: 1 });
        let ni = self.new_local(MirTy::I64);
        self.emit(MirInst::Binary {
            dst: ni,
            op: MirBinOp::IAdd,
            lhs: idx,
            rhs: one,
        });
        self.emit(MirInst::Copy { dst: idx, src: ni });
        self.terminate(MirTerm::Jump(head_bb));

        self.switch_to(exit_bb);
        Some((vec_ptr, inferred_ty))
    }

    fn lower_comprehension_emit(
        &mut self,
        body: &Expr,
        filter: Option<&Expr>,
        is_obj: bool,
        vec_ptr: LocalId,
        pos: LocalId,
        step_bb: BlockId,
    ) {
        if let Some(filt) = filter {
            let emit_bb = self.new_block();
            let cond = self.lower_expr(filt).map(|(l, _)| l).unwrap_or_else(|| {
                let f = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: f, val: false });
                f
            });
            self.terminate(MirTerm::Branch {
                cond,
                then_bb: emit_bb,
                else_bb: step_bb,
            });
            self.switch_to(emit_bb);
            if let Some((ev, et)) = self.lower_expr(body) {
                if is_obj {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_obj_vec_push".into(),
                        args: vec![vec_ptr, ev],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let fv = self.ensure_f64(ev, &et);
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_vec_push".into(),
                        args: vec![vec_ptr, fv],
                        ret_ty: MirTy::Void,
                    });
                }
            }
            self.terminate(MirTerm::Jump(step_bb));
        } else {
            if let Some((ev, et)) = self.lower_expr(body) {
                if is_obj {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_obj_vec_set".into(),
                        args: vec![vec_ptr, pos, ev],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let fv = self.ensure_f64(ev, &et);
                    self.emit(MirInst::VecSet {
                        vec: vec_ptr,
                        idx: pos,
                        val: fv,
                    });
                }
            }
            let one = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt { dst: one, val: 1 });
            let np = self.new_local(MirTy::I64);
            self.emit(MirInst::Binary {
                dst: np,
                op: MirBinOp::IAdd,
                lhs: pos,
                rhs: one,
            });
            self.emit(MirInst::Copy { dst: pos, src: np });
            self.terminate(MirTerm::Jump(step_bb));
        }
    }

    fn lower_range_spec(
        &mut self,
        arg: &IndexArg,
    ) -> Option<(LocalId, LocalId, LocalId, LocalId, LocalId)> {
        match arg {
            IndexArg::FullRange => {
                let z0 = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: z0, val: 0 });
                let f0 = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: f0, val: false });
                let z1 = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: z1, val: 0 });
                let f1 = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: f1, val: false });
                let inc = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool {
                    dst: inc,
                    val: false,
                });
                Some((z0, f0, z1, f1, inc))
            }
            IndexArg::Range {
                start,
                end,
                inclusive,
            } => {
                let (s_loc, has_s) = if let Some(se) = start {
                    let (l, _) = self.lower_expr(se)?;
                    (l, true)
                } else {
                    let z = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: z, val: 0 });
                    (z, false)
                };
                let (e_loc, has_e) = if let Some(ee) = end {
                    let (l, _) = self.lower_expr(ee)?;
                    (l, true)
                } else {
                    let z = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: z, val: 0 });
                    (z, false)
                };
                let hs = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: hs, val: has_s });
                let he = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: he, val: has_e });
                let inc = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool {
                    dst: inc,
                    val: *inclusive,
                });
                Some((s_loc, hs, e_loc, he, inc))
            }
            IndexArg::Expr(_) => None,
        }
    }

    fn lower_mat_axis(
        &mut self,
        arg: &IndexArg,
        axis_len: LocalId,
    ) -> Option<MatAxisLowered> {
        match arg {
            IndexArg::FullRange => Some(MatAxisLowered::Range(self.lower_range_spec(arg)?)),
            IndexArg::Range { .. } => Some(MatAxisLowered::Range(self.lower_range_spec(arg)?)),
            IndexArg::Expr(e) => {
                let (val, ty) = self.lower_expr(e)?;
                if matches!(&ty, Ty::Vec(inner, _) if **inner == Ty::Int) {
                    Some(MatAxisLowered::Indices(val))
                } else if matches!(&ty, Ty::Vec(inner, _) if **inner == Ty::Bool) {
                    let idxs = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(idxs),
                        symbol: "sci_mask_to_indices".into(),
                        args: vec![val, axis_len],
                        ret_ty: MirTy::Ptr,
                    });
                    Some(MatAxisLowered::Indices(idxs))
                } else {
                    Some(MatAxisLowered::Scalar(val))
                }
            }
        }
    }

    fn materialize_axis_indices(&mut self, axis: MatAxisLowered, axis_len: LocalId) -> LocalId {
        match axis {
            MatAxisLowered::Indices(v) => v,
            MatAxisLowered::Range((s, hs, e, he, inc)) => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_range_indices".into(),
                    args: vec![axis_len, s, hs, e, he, inc],
                    ret_ty: MirTy::Ptr,
                });
                dst
            }
            MatAxisLowered::Scalar(_) => unreachable!(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_mat_index_assign(
        &mut self,
        mat_ptr: LocalId,
        row_arg: &IndexArg,
        col_arg: &IndexArg,
        rhs_val: LocalId,
        rhs_ty: &Ty,
        compound_op: Option<MirBinOp>,
        op_code_val: i64,
    ) {
        let mrows = self.new_local(MirTy::I64);
        self.emit(MirInst::MatRows { dst: mrows, mat: mat_ptr });
        let mcols = self.new_local(MirTy::I64);
        self.emit(MirInst::MatCols { dst: mcols, mat: mat_ptr });

        let Some(r_axis) = self.lower_mat_axis(row_arg, mrows) else {
            return;
        };
        let Some(c_axis) = self.lower_mat_axis(col_arg, mcols) else {
            return;
        };

        match (r_axis, c_axis) {
            (MatAxisLowered::Scalar(r), MatAxisLowered::Scalar(c)) => {
                let fv = self.ensure_f64(rhs_val, rhs_ty);
                let val_to_store = if let Some(mop) = compound_op {
                    let cur = self.new_local(MirTy::F64);
                    self.emit(MirInst::MatGet {
                        dst: cur,
                        mat: mat_ptr,
                        row: r,
                        col: c,
                    });
                    let next = self.new_local(MirTy::F64);
                    self.emit(MirInst::Binary {
                        dst: next,
                        op: mop,
                        lhs: cur,
                        rhs: fv,
                    });
                    next
                } else {
                    fv
                };
                self.emit(MirInst::MatSet {
                    mat: mat_ptr,
                    row: r,
                    col: c,
                    val: val_to_store,
                });
            }
            (MatAxisLowered::Scalar(r), MatAxisLowered::Range((c0, hc0, c1, hc1, cinc))) => {
                let op_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                if matches!(rhs_ty, Ty::Vec(_, _)) {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_row_range_set".into(),
                        args: vec![mat_ptr, r, c0, hc0, c1, hc1, cinc, rhs_val, op_loc],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let fv = self.ensure_f64(rhs_val, rhs_ty);
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_row_range_set_scalar".into(),
                        args: vec![mat_ptr, r, c0, hc0, c1, hc1, cinc, fv, op_loc],
                        ret_ty: MirTy::Void,
                    });
                }
            }
            (MatAxisLowered::Range((r0, hr0, r1, hr1, rinc)), MatAxisLowered::Scalar(c)) => {
                let op_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                if matches!(rhs_ty, Ty::Vec(_, _)) {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_col_range_set".into(),
                        args: vec![mat_ptr, r0, hr0, r1, hr1, rinc, c, rhs_val, op_loc],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let fv = self.ensure_f64(rhs_val, rhs_ty);
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_col_range_set_scalar".into(),
                        args: vec![mat_ptr, r0, hr0, r1, hr1, rinc, c, fv, op_loc],
                        ret_ty: MirTy::Void,
                    });
                }
            }
            (
                MatAxisLowered::Range((r0, hr0, r1, hr1, rinc)),
                MatAxisLowered::Range((c0, hc0, c1, hc1, cinc)),
            ) => {
                let op_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                if matches!(rhs_ty, Ty::Mat(_, _, _)) {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_submat_range_set".into(),
                        args: vec![
                            mat_ptr, r0, hr0, r1, hr1, rinc, c0, hc0, c1, hc1, cinc, rhs_val,
                            op_loc,
                        ],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let fv = self.ensure_f64(rhs_val, rhs_ty);
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_submat_range_set_scalar".into(),
                        args: vec![
                            mat_ptr, r0, hr0, r1, hr1, rinc, c0, hc0, c1, hc1, cinc, fv, op_loc,
                        ],
                        ret_ty: MirTy::Void,
                    });
                }
            }
            (MatAxisLowered::Scalar(r), c_other) => {
                let cidxs = self.materialize_axis_indices(c_other, mcols);
                let op_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                if matches!(rhs_ty, Ty::Vec(_, _)) {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_scatter_row".into(),
                        args: vec![mat_ptr, r, cidxs, rhs_val, op_loc],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let fv = self.ensure_f64(rhs_val, rhs_ty);
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_scatter_row_scalar".into(),
                        args: vec![mat_ptr, r, cidxs, fv, op_loc],
                        ret_ty: MirTy::Void,
                    });
                }
            }
            (r_other, MatAxisLowered::Scalar(c)) => {
                let ridxs = self.materialize_axis_indices(r_other, mrows);
                let op_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                if matches!(rhs_ty, Ty::Vec(_, _)) {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_scatter_col".into(),
                        args: vec![mat_ptr, ridxs, c, rhs_val, op_loc],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let fv = self.ensure_f64(rhs_val, rhs_ty);
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_scatter_col_scalar".into(),
                        args: vec![mat_ptr, ridxs, c, fv, op_loc],
                        ret_ty: MirTy::Void,
                    });
                }
            }
            (r_other, c_other) => {
                let ridxs = self.materialize_axis_indices(r_other, mrows);
                let cidxs = self.materialize_axis_indices(c_other, mcols);
                let op_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: op_loc, val: op_code_val });
                if matches!(rhs_ty, Ty::Mat(_, _, _)) {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_scatter".into(),
                        args: vec![mat_ptr, ridxs, cidxs, rhs_val, op_loc],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let fv = self.ensure_f64(rhs_val, rhs_ty);
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_mat_scatter_scalar".into(),
                        args: vec![mat_ptr, ridxs, cidxs, fv, op_loc],
                        ret_ty: MirTy::Void,
                    });
                }
            }
        }
    }

    fn lower_index(
        &mut self,
        target: &Expr,
        indices: &[IndexArg],
        inferred_ty: Ty,
    ) -> Option<(LocalId, Ty)> {
        // Generic `@index_get("sym")` on any `extern type` field (e.g. `sol.y[col]`)
        if indices.len() == 1 {
            if let (
                ExprKind::Field {
                    target: obj_expr,
                    name,
                    ..
                },
                IndexArg::Expr(ie),
            ) = (&target.kind, &indices[0])
            {
                if let Some((obj_ptr, Ty::Handle(h))) = self.lower_expr(obj_expr) {
                    if let Some(sym) = self
                        .ctx
                        .checked
                        .lookup_extern_field(&h, name)
                        .and_then(|f| f.index_getter_sym.clone())
                    {
                        let (idx_val, _) = self.lower_expr(ie)?;
                        let raw_obj = if self.ctx.extern_drop_sym(&Ty::Handle(h.clone())).is_some() {
                            self.emit_extern_unwrap(obj_ptr, false)
                        } else {
                            obj_ptr
                        };
                        if let Some(ret_drop) = self.ctx.extern_drop_sym(&inferred_ty) {
                            let raw_dst = self.new_local(MirTy::RawPtr);
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(raw_dst),
                                symbol: sym,
                                args: vec![raw_obj, idx_val],
                                ret_ty: MirTy::RawPtr,
                            });
                            let wrapped = self.emit_extern_wrap(raw_dst, &ret_drop);
                            return Some((wrapped, inferred_ty));
                        }
                        let ret_mty = self.ctx.mir_ty_of(&inferred_ty);
                        let dst = self.new_local(ret_mty);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: sym,
                            args: vec![raw_obj, idx_val],
                            ret_ty: ret_mty,
                        });
                        return Some((dst, inferred_ty));
                    }
                }
            }
        }

        let (ptr, ty) = self.lower_expr(target)?;
        match (&ty, indices.len()) {
            (Ty::Vec(elem_ty, _), 1) if self.ctx.is_obj_vec(&ty) => {
                let elem_mty = self.ctx.mir_ty_of(elem_ty);
                match &indices[0] {
                    IndexArg::Expr(ie) => {
                        let (idx, idx_ty) = self.lower_expr(ie)?;
                        if matches!(&idx_ty, Ty::Vec(inner, _) if **inner == Ty::Int) {
                            let dst = self.new_local(MirTy::Ptr);
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_obj_vec_gather".into(),
                                args: vec![ptr, idx],
                                ret_ty: MirTy::Ptr,
                            });
                            return Some((dst, inferred_ty));
                        }
                        if matches!(&idx_ty, Ty::Vec(inner, _) if **inner == Ty::Bool) {
                            let dst = self.new_local(MirTy::Ptr);
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_obj_vec_mask_get".into(),
                                args: vec![ptr, idx],
                                ret_ty: MirTy::Ptr,
                            });
                            return Some((dst, inferred_ty));
                        }
                        let dst = self.new_local(elem_mty);
                        self.emit(MirInst::ObjVecGet {
                            dst,
                            vec: ptr,
                            idx,
                            is_rc: elem_mty.is_rc(),
                        });
                        return Some((dst, (**elem_ty).clone()));
                    }
                    IndexArg::FullRange => {
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_copy".into(),
                            args: vec![ptr],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                    IndexArg::Range { .. } => {
                        let (s, hs, e, he, inc) = self.lower_range_spec(&indices[0])?;
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_obj_vec_slice".into(),
                            args: vec![ptr, s, hs, e, he, inc],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                }
            }
            (Ty::Vec(_, _), 1) => match &indices[0] {
                IndexArg::Expr(ie) => {
                    let (idx, idx_ty) = self.lower_expr(ie)?;
                    if matches!(&idx_ty, Ty::Vec(inner, _) if **inner == Ty::Int) {
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_vec_gather".into(),
                            args: vec![ptr, idx],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                    if matches!(&idx_ty, Ty::Vec(inner, _) if **inner == Ty::Bool) {
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_vec_mask_get".into(),
                            args: vec![ptr, idx],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::VecGet {
                        dst,
                        vec: ptr,
                        idx,
                    });
                    if inferred_ty == Ty::Int {
                        let idst = self.new_local(MirTy::I64);
                        self.emit(MirInst::Unary {
                            dst: idst,
                            op: MirUnaryOp::F2I,
                            src: dst,
                        });
                        return Some((idst, Ty::Int));
                    }
                    if inferred_ty == Ty::Bool {
                        let zero = self.new_local(MirTy::F64);
                        self.emit(MirInst::ConstFloat { dst: zero, val: 0.0 });
                        let bdst = self.new_local(MirTy::Bool);
                        self.emit(MirInst::Binary {
                            dst: bdst,
                            op: MirBinOp::FNe,
                            lhs: dst,
                            rhs: zero,
                        });
                        return Some((bdst, Ty::Bool));
                    }
                    return Some((dst, inferred_ty));
                }
                IndexArg::FullRange => {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_copy".into(),
                        args: vec![ptr],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                IndexArg::Range { .. } => {
                    let (s, hs, e, he, inc) = self.lower_range_spec(&indices[0])?;
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_slice".into(),
                        args: vec![ptr, s, hs, e, he, inc],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
            },
            (Ty::Mat(_, _, _), 2) => {
                // Fast paths for common scalar/full-row/full-col/full-copy cases
                match (&indices[0], &indices[1]) {
                    (IndexArg::FullRange, IndexArg::FullRange) => {
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_mat_copy".into(),
                            args: vec![ptr],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                    _ => {}
                }
                let mrows = self.new_local(MirTy::I64);
                self.emit(MirInst::MatRows { dst: mrows, mat: ptr });
                let mcols = self.new_local(MirTy::I64);
                self.emit(MirInst::MatCols { dst: mcols, mat: ptr });
                let r_axis = self.lower_mat_axis(&indices[0], mrows)?;
                let c_axis = self.lower_mat_axis(&indices[1], mcols)?;
                match (r_axis, c_axis) {
                    (MatAxisLowered::Scalar(r), MatAxisLowered::Scalar(c)) => {
                        let dst = self.new_local(MirTy::F64);
                        self.emit(MirInst::MatGet {
                            dst,
                            mat: ptr,
                            row: r,
                            col: c,
                        });
                        if inferred_ty == Ty::Int {
                            let idst = self.new_local(MirTy::I64);
                            self.emit(MirInst::Unary {
                                dst: idst,
                                op: MirUnaryOp::F2I,
                                src: dst,
                            });
                            return Some((idst, Ty::Int));
                        }
                        if inferred_ty == Ty::Bool {
                            let zero = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat { dst: zero, val: 0.0 });
                            let bdst = self.new_local(MirTy::Bool);
                            self.emit(MirInst::Binary {
                                dst: bdst,
                                op: MirBinOp::FNe,
                                lhs: dst,
                                rhs: zero,
                            });
                            return Some((bdst, Ty::Bool));
                        }
                        return Some((dst, inferred_ty));
                    }
                    (MatAxisLowered::Scalar(r), MatAxisLowered::Range((c0, hc0, c1, hc1, cinc))) => {
                        let dst = self.new_local(MirTy::Ptr);
                        if matches!(indices[1], IndexArg::FullRange) {
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_mat_row".into(),
                                args: vec![ptr, r],
                                ret_ty: MirTy::Ptr,
                            });
                        } else {
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_mat_row_range".into(),
                                args: vec![ptr, r, c0, hc0, c1, hc1, cinc],
                                ret_ty: MirTy::Ptr,
                            });
                        }
                        return Some((dst, inferred_ty));
                    }
                    (MatAxisLowered::Range((r0, hr0, r1, hr1, rinc)), MatAxisLowered::Scalar(c)) => {
                        let dst = self.new_local(MirTy::Ptr);
                        if matches!(indices[0], IndexArg::FullRange) {
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_mat_col".into(),
                                args: vec![ptr, c],
                                ret_ty: MirTy::Ptr,
                            });
                        } else {
                            self.emit(MirInst::RuntimeCall {
                                dst: Some(dst),
                                symbol: "sci_mat_col_range".into(),
                                args: vec![ptr, r0, hr0, r1, hr1, rinc, c],
                                ret_ty: MirTy::Ptr,
                            });
                        }
                        return Some((dst, inferred_ty));
                    }
                    (
                        MatAxisLowered::Range((r0, hr0, r1, hr1, rinc)),
                        MatAxisLowered::Range((c0, hc0, c1, hc1, cinc)),
                    ) => {
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_mat_submat_range".into(),
                            args: vec![ptr, r0, hr0, r1, hr1, rinc, c0, hc0, c1, hc1, cinc],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                    (MatAxisLowered::Scalar(r), c_other) => {
                        let cidxs = self.materialize_axis_indices(c_other, mcols);
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_mat_gather_row".into(),
                            args: vec![ptr, r, cidxs],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                    (r_other, MatAxisLowered::Scalar(c)) => {
                        let ridxs = self.materialize_axis_indices(r_other, mrows);
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_mat_gather_col".into(),
                            args: vec![ptr, ridxs, c],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                    (r_other, c_other) => {
                        let ridxs = self.materialize_axis_indices(r_other, mrows);
                        let cidxs = self.materialize_axis_indices(c_other, mcols);
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_mat_gather".into(),
                            args: vec![ptr, ridxs, cidxs],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                }
            }
            _ => {}
        }
        None
    }

    fn lower_field(
        &mut self,
        target: &Expr,
        name: &str,
        inferred_ty: Ty,
    ) -> Option<(LocalId, Ty)> {
        if let ExprKind::Ident(tname) = &target.kind {
            if tname == "Option" && name == "None" && self.lookup_var("Option").is_none() {
                let ptr = self.emit_option_none();
                return Some((ptr, inferred_ty));
            }
        }
        // Package-defined module constants (`consts.G`, `c.G_0`, `mypkg.PI_2`, ...)
        if let ExprKind::Ident(m) = &target.kind {
            if let Some(canonical) = self.resolve_mod_canonical(m) {
                if let Some((expr, cty)) = self
                    .ctx
                    .module_consts
                    .get(&(canonical.clone(), name.to_string()))
                    .cloned()
                {
                    let prev_in = self.ctx.in_pkg_expr;
                    let prev_pkg = self.ctx.cur_pkg.replace(canonical);
                    self.ctx.in_pkg_expr = true;
                    let res = self.lower_expr(&expr);
                    self.ctx.cur_pkg = prev_pkg;
                    self.ctx.in_pkg_expr = prev_in;
                    let (val, vty) = res?;
                    let val = if matches!(cty, Ty::Float(_) | Ty::DimFloat(_)) {
                        self.ensure_f64(val, &vty)
                    } else {
                        val
                    };
                    return Some((val, cty));
                }
            }
        }

        // Unit enum variant (`ElementBehavior.RigidBeam` or `elements.ElementBehavior.RigidBeam`)
        if let Some(raw_ename) = self.extract_enum_type_target(target) {
            let ename = match &inferred_ty {
                Ty::Enum(inst) if self.ctx.checked.enums.contains_key(inst) => inst.clone(),
                _ => raw_ename,
            };
            if let Some(vinfo) = self
                .ctx
                .checked
                .enums
                .get(&ename)
                .and_then(|e| e.variants.get(name))
                .cloned()
            {
                if vinfo.fields.is_empty() {
                    let len_loc = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: len_loc, val: 1 });
                    let ptr = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(ptr),
                        symbol: "sci_tuple_new".into(),
                        args: vec![len_loc],
                        ret_ty: MirTy::Ptr,
                    });
                    let tag = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt {
                        dst: tag,
                        val: vinfo.index as i64,
                    });
                    self.emit_tuple_set(ptr, 0, tag, MirTy::I64);
                    return Some((ptr, Ty::Enum(ename)));
                }
            }
        }

        let (ptr, ty) = self.lower_expr(target)?;
        match &ty {
            Ty::Struct(sname) => {
                let (idx, field_ty) = self
                    .ctx
                    .checked
                    .structs
                    .get(sname)
                    .and_then(|info| {
                        info.fields
                            .get_full(name)
                            .map(|(i, _, t)| (i, t.clone()))
                    })
                    .unwrap_or((0, inferred_ty.clone()));
                let mty = self.ctx.mir_ty_of(&field_ty);
                let dst = self.emit_tuple_get(ptr, idx as u32, mty);
                Some((dst, field_ty))
            }
            Ty::Mat(_, _, _) if name == "T" || name == "H" => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_mat_transpose".into(),
                    args: vec![ptr],
                    ret_ty: MirTy::Ptr,
                });
                Some((dst, inferred_ty))
            }
            Ty::Handle(h) => {
                // Generic `@get("sym")` on any `extern type` field (e.g. `sol.t`)
                if let Some((sym, fty)) = self
                    .ctx
                    .checked
                    .lookup_extern_field(h, name)
                    .and_then(|f| f.getter_sym.clone().map(|s| (s, f.ty.clone())))
                {
                    let raw_obj = if self.ctx.extern_drop_sym(&ty).is_some() {
                        self.emit_extern_unwrap(ptr, false)
                    } else {
                        ptr
                    };
                    if let Some(ret_drop) = self.ctx.extern_drop_sym(&fty) {
                        let raw_dst = self.new_local(MirTy::RawPtr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(raw_dst),
                            symbol: sym,
                            args: vec![raw_obj],
                            ret_ty: MirTy::RawPtr,
                        });
                        let wrapped = self.emit_extern_wrap(raw_dst, &ret_drop);
                        return Some((wrapped, fty));
                    }
                    let ret_mty = self.ctx.mir_ty_of(&fty);
                    let dst = self.new_local(ret_mty);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: sym,
                        args: vec![raw_obj],
                        ret_ty: ret_mty,
                    });
                    return Some((dst, fty));
                }
                Some((ptr, inferred_ty))
            }
            _ => Some((ptr, inferred_ty)),
        }
    }

    fn lower_call(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        broadcast: bool,
        inferred_ty: Ty,
    ) -> Option<(LocalId, Ty)> {
        // Handle `print(...)` with string interpolation & format specs!
        if let ExprKind::Ident(name) = &callee.kind {
            if name == "print" || name == "println" {
                for a in args {
                    self.lower_print_arg(&a.value);
                }
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_newline".into(),
                    args: Vec::new(),
                    ret_ty: MirTy::Void,
                });
                return None;
            }

            // Broadcasted scalar math functions: `sin.(v)`, `cos.(v)`, `exp.(v)`, `abs.(v)`, `sqrt.(v)`, `cbrt.(v)`, `sign.(v)`
            if broadcast {
                let op_code = match name.as_str() {
                    "sin" => Some(0),
                    "cos" => Some(1),
                    "tan" => Some(2),
                    "exp" => Some(3),
                    "ln" => Some(4),
                    "sqrt" => Some(5),
                    "abs" => Some(6),
                    "log10" => Some(7),
                    "cbrt" => Some(8),
                    "sign" => Some(9),
                    _ => None,
                };
                if let (Some(code), Some(arg0)) = (op_code, args.first()) {
                    let (v, vt) = self.lower_expr(&arg0.value)?;
                    let c = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: c, val: code });
                    let sym = if matches!(vt, Ty::Mat(_, _, _)) {
                        "sci_mat_map_unary"
                    } else {
                        "sci_vec_map_unary"
                    };
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: sym.into(),
                        args: vec![v, c],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
            }

            // Scalar math intrinsics (emitted as MIR Unary so Forward-Mode AD differentiates them!)
            let unary_math = match name.as_str() {
                "sin" => Some(MirUnaryOp::Sin),
                "cos" => Some(MirUnaryOp::Cos),
                "tan" => Some(MirUnaryOp::Tan),
                "exp" => Some(MirUnaryOp::Exp),
                "ln" => Some(MirUnaryOp::Ln),
                "sqrt" => Some(MirUnaryOp::Sqrt),
                "abs" => Some(MirUnaryOp::Abs),
                "floor" => Some(MirUnaryOp::Floor),
                "ceil" => Some(MirUnaryOp::Ceil),
                _ => None,
            };
            if let (Some(uop), Some(arg0)) = (unary_math, args.first()) {
                let (v, vt) = self.lower_expr(&arg0.value)?;
                let vf = self.ensure_f64(v, &vt);
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::Unary {
                    dst,
                    op: uop,
                    src: vf,
                });
                if inferred_ty == Ty::Int && matches!(uop, MirUnaryOp::Abs) {
                    let idst = self.new_local(MirTy::I64);
                    self.emit(MirInst::Unary {
                        dst: idst,
                        op: MirUnaryOp::F2I,
                        src: dst,
                    });
                    return Some((idst, Ty::Int));
                }
                return Some((dst, inferred_ty));
            }

            if name == "sign" && args.len() == 1 {
                let (v, vt) = self.lower_expr(&args[0].value)?;
                let vf = self.ensure_f64(v, &vt);
                let dst = self.emit_sign(vf);
                return Some((dst, inferred_ty));
            }

            // Additional scalar math intrinsics backed by `sciscript-rt`
            let rt_math = match name.as_str() {
                "asin" => Some("sci_asin"),
                "acos" => Some("sci_acos"),
                "atan" => Some("sci_atan"),
                "sinh" => Some("sci_sinh"),
                "cosh" => Some("sci_cosh"),
                "tanh" => Some("sci_tanh"),
                "log10" => Some("sci_log10"),
                "log2" => Some("sci_log2"),
                "round" => Some("sci_round"),
                "cbrt" => Some("sci_cbrt"),
                _ => None,
            };
            if let (Some(sym), Some(arg0)) = (rt_math, args.first()) {
                let (v, vt) = self.lower_expr(&arg0.value)?;
                let vf = self.ensure_f64(v, &vt);
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: sym.into(),
                    args: vec![vf],
                    ret_ty: MirTy::F64,
                });
                return Some((dst, inferred_ty));
            }

            // Vector, matrix, math & Option/Result builtins
            match name.as_str() {
                "Some" if args.len() == 1 => {
                    let (v, vt) = self.lower_expr(&args[0].value)?;
                    let inner_ty = match &inferred_ty {
                        Ty::Option(e) if **e != Ty::Never => e.as_ref(),
                        _ => &vt,
                    };
                    let ptr = self.emit_tagged_pair(1, v, inner_ty);
                    return Some((ptr, inferred_ty));
                }
                "Ok" if args.len() == 1 => {
                    let (v, vt) = self.lower_expr(&args[0].value)?;
                    let ok_ty = match &inferred_ty {
                        Ty::Result(ok, _) if **ok != Ty::Never => ok.as_ref(),
                        _ => &vt,
                    };
                    let ptr = self.emit_tagged_pair(1, v, ok_ty);
                    return Some((ptr, inferred_ty));
                }
                "Err" if args.len() == 1 => {
                    let (v, vt) = self.lower_expr(&args[0].value)?;
                    let err_ty = match &inferred_ty {
                        Ty::Result(_, err) if **err != Ty::Never => err.as_ref(),
                        _ => &vt,
                    };
                    let ptr = self.emit_tagged_pair(0, v, err_ty);
                    return Some((ptr, inferred_ty));
                }
                "panic" => {
                    if let Some(a0) = args.first() {
                        if let Some((msg, _)) = self.lower_expr(&a0.value) {
                            self.emit(MirInst::RuntimeCall {
                                dst: None,
                                symbol: "sci_panic".into(),
                                args: vec![msg],
                                ret_ty: MirTy::Void,
                            });
                        }
                    } else {
                        let str_id = self.ctx.intern_str("explicit panic".into());
                        self.emit(MirInst::RuntimeCallWithStr {
                            dst: None,
                            symbol: "sci_panic_static".into(),
                            prefix_args: Vec::new(),
                            str_id,
                            ret_ty: MirTy::Void,
                        });
                    }
                    self.emit_panic_return();
                    return None;
                }
                "hypot" | "atan2" if args.len() == 2 => {
                    let (a, at) = self.lower_expr(&args[0].value)?;
                    let (b, bt) = self.lower_expr(&args[1].value)?;
                    let af = self.ensure_f64(a, &at);
                    let bf = self.ensure_f64(b, &bt);
                    let dst = self.new_local(MirTy::F64);
                    let sym = if name == "hypot" { "sci_hypot" } else { "sci_atan2" };
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: sym.into(),
                        args: vec![af, bf],
                        ret_ty: MirTy::F64,
                    });
                    return Some((dst, inferred_ty));
                }
                "clamp" if args.len() == 3 => {
                    let (x, xt) = self.lower_expr(&args[0].value)?;
                    let (lo, lot) = self.lower_expr(&args[1].value)?;
                    let (hi, hit) = self.lower_expr(&args[2].value)?;
                    if inferred_ty == Ty::Int {
                        let dst = self.emit_clamp_i64(x, lo, hi);
                        return Some((dst, Ty::Int));
                    }
                    let xf = self.ensure_f64(x, &xt);
                    let lof = self.ensure_f64(lo, &lot);
                    let hif = self.ensure_f64(hi, &hit);
                    let dst = self.emit_clamp_f64(xf, lof, hif);
                    return Some((dst, inferred_ty));
                }
                "min" | "max" if args.len() == 2 => {
                    let (a, at) = self.lower_expr(&args[0].value)?;
                    let (b, bt) = self.lower_expr(&args[1].value)?;
                    if inferred_ty == Ty::Int {
                        let op = if name == "min" { MirBinOp::IMin } else { MirBinOp::IMax };
                        let dst = self.new_local(MirTy::I64);
                        self.emit(MirInst::Binary { dst, op, lhs: a, rhs: b });
                        return Some((dst, Ty::Int));
                    }
                    let af = self.ensure_f64(a, &at);
                    let bf = self.ensure_f64(b, &bt);
                    let op = if name == "min" { MirBinOp::FMin } else { MirBinOp::FMax };
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::Binary { dst, op, lhs: af, rhs: bf });
                    return Some((dst, inferred_ty));
                }
                "eye" if args.len() == 1 => {
                    let (n, _) = self.lower_expr(&args[0].value)?;
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_mat_eye".into(),
                        args: vec![n],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "outer" if args.len() == 2 => {
                    let (a, _) = self.lower_expr(&args[0].value)?;
                    let (b, _) = self.lower_expr(&args[1].value)?;
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_outer".into(),
                        args: vec![a, b],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "diag" if args.len() == 1 => {
                    let (x, xt) = self.lower_expr(&args[0].value)?;
                    let sym = if matches!(xt, Ty::Mat(_, _, _)) {
                        "sci_mat_diag_to_vec"
                    } else {
                        "sci_mat_diag_from_vec"
                    };
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: sym.into(),
                        args: vec![x],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "concat" if args.len() == 1 => {
                    let (vecs, _) = self.lower_expr(&args[0].value)?;
                    let dst = self.new_local(MirTy::Ptr);
                    if self.ctx.is_obj_vec(&inferred_ty) {
                        let is_rc = self.new_local(MirTy::Bool);
                        self.emit(MirInst::ConstBool {
                            dst: is_rc,
                            val: self.ctx.obj_vec_elem_is_rc(&inferred_ty),
                        });
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_obj_vec_concat".into(),
                            args: vec![vecs, is_rc],
                            ret_ty: MirTy::Ptr,
                        });
                    } else {
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_vec_concat".into(),
                            args: vec![vecs],
                            ret_ty: MirTy::Ptr,
                        });
                    }
                    return Some((dst, inferred_ty));
                }
                "vstack" | "hstack" | "block_diag" if args.len() == 1 => {
                    let (mats, _) = self.lower_expr(&args[0].value)?;
                    let sym = match name.as_str() {
                        "vstack" => "sci_mat_vstack",
                        "hstack" => "sci_mat_hstack",
                        _ => "sci_mat_block_diag",
                    };
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: sym.into(),
                        args: vec![mats],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "enumerate" if args.len() == 1 => {
                    let (vec_ptr, vec_ty) = self.lower_expr(&args[0].value)?;
                    let elem_ty = match &vec_ty {
                        Ty::Vec(e, _) => (**e).clone(),
                        _ => Ty::float_dimless(),
                    };
                    let is_obj = self.ctx.is_obj_vec(&vec_ty);
                    let len_loc = self.new_local(MirTy::I64);
                    if is_obj {
                        self.emit(MirInst::ObjVecLen {
                            dst: len_loc,
                            vec: vec_ptr,
                        });
                    } else {
                        self.emit(MirInst::VecLen { dst: len_loc, vec: vec_ptr });
                    }
                    let rc_true = self.new_local(MirTy::Bool);
                    self.emit(MirInst::ConstBool { dst: rc_true, val: true });
                    let out = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(out),
                        symbol: "sci_obj_vec_new".into(),
                        args: vec![len_loc, rc_true],
                        ret_ty: MirTy::Ptr,
                    });
                    let idx = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: idx, val: 0 });
                    let head_bb = self.new_block();
                    let body_bb = self.new_block();
                    let exit_bb = self.new_block();
                    self.terminate(MirTerm::Jump(head_bb));
                    self.switch_to(head_bb);
                    let cond = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst: cond,
                        op: MirBinOp::ILt,
                        lhs: idx,
                        rhs: len_loc,
                    });
                    self.terminate(MirTerm::Branch {
                        cond,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    });
                    self.switch_to(body_bb);
                    let ev = self.emit_vec_elem_get(vec_ptr, &vec_ty, idx);
                    let two = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: two, val: 2 });
                    let pair = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(pair),
                        symbol: "sci_tuple_new".into(),
                        args: vec![two],
                        ret_ty: MirTy::Ptr,
                    });
                    self.emit_tuple_set(pair, 0, idx, MirTy::I64);
                    let emty = self.ctx.mir_ty_of(&elem_ty);
                    if emty != MirTy::Void {
                        self.emit_tuple_set(pair, 1, ev, emty);
                    }
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_obj_vec_set".into(),
                        args: vec![out, idx, pair],
                        ret_ty: MirTy::Void,
                    });
                    let one = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: one, val: 1 });
                    let next = self.new_local(MirTy::I64);
                    self.emit(MirInst::Binary {
                        dst: next,
                        op: MirBinOp::IAdd,
                        lhs: idx,
                        rhs: one,
                    });
                    self.emit(MirInst::Copy { dst: idx, src: next });
                    self.terminate(MirTerm::Jump(head_bb));
                    self.switch_to(exit_bb);
                    return Some((out, inferred_ty));
                }
                "zip" if args.len() == 2 => {
                    let (va, ta) = self.lower_expr(&args[0].value)?;
                    let (vb, tb) = self.lower_expr(&args[1].value)?;
                    let ea = match &ta {
                        Ty::Vec(e, _) => (**e).clone(),
                        _ => Ty::float_dimless(),
                    };
                    let eb = match &tb {
                        Ty::Vec(e, _) => (**e).clone(),
                        _ => Ty::float_dimless(),
                    };
                    let len_a = self.emit_vec_len(va, &ta);
                    let len_b = self.emit_vec_len(vb, &tb);
                    let len_loc = self.new_local(MirTy::I64);
                    self.emit(MirInst::Binary {
                        dst: len_loc,
                        op: MirBinOp::IMin,
                        lhs: len_a,
                        rhs: len_b,
                    });
                    let rc_true = self.new_local(MirTy::Bool);
                    self.emit(MirInst::ConstBool { dst: rc_true, val: true });
                    let out = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(out),
                        symbol: "sci_obj_vec_new".into(),
                        args: vec![len_loc, rc_true],
                        ret_ty: MirTy::Ptr,
                    });
                    let idx = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: idx, val: 0 });
                    let head_bb = self.new_block();
                    let body_bb = self.new_block();
                    let exit_bb = self.new_block();
                    self.terminate(MirTerm::Jump(head_bb));
                    self.switch_to(head_bb);
                    let cond = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst: cond,
                        op: MirBinOp::ILt,
                        lhs: idx,
                        rhs: len_loc,
                    });
                    self.terminate(MirTerm::Branch {
                        cond,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    });
                    self.switch_to(body_bb);
                    let xa = self.emit_vec_elem_get(va, &ta, idx);
                    let xb = self.emit_vec_elem_get(vb, &tb, idx);
                    let two = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: two, val: 2 });
                    let pair = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(pair),
                        symbol: "sci_tuple_new".into(),
                        args: vec![two],
                        ret_ty: MirTy::Ptr,
                    });
                    let ma = self.ctx.mir_ty_of(&ea);
                    if ma != MirTy::Void {
                        self.emit_tuple_set(pair, 0, xa, ma);
                    }
                    let mb = self.ctx.mir_ty_of(&eb);
                    if mb != MirTy::Void {
                        self.emit_tuple_set(pair, 1, xb, mb);
                    }
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_obj_vec_set".into(),
                        args: vec![out, idx, pair],
                        ret_ty: MirTy::Void,
                    });
                    let one = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: one, val: 1 });
                    let next = self.new_local(MirTy::I64);
                    self.emit(MirInst::Binary {
                        dst: next,
                        op: MirBinOp::IAdd,
                        lhs: idx,
                        rhs: one,
                    });
                    self.emit(MirInst::Copy { dst: idx, src: next });
                    self.terminate(MirTerm::Jump(head_bb));
                    self.switch_to(exit_bb);
                    return Some((out, inferred_ty));
                }
                "dot" if args.len() == 2 => {
                    let (a, _) = self.lower_expr(&args[0].value)?;
                    let (b, _) = self.lower_expr(&args[1].value)?;
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_dot".into(),
                        args: vec![a, b],
                        ret_ty: MirTy::F64,
                    });
                    return Some((dst, inferred_ty));
                }
                "cross" if args.len() == 2 => {
                    let (a, _) = self.lower_expr(&args[0].value)?;
                    let (b, _) = self.lower_expr(&args[1].value)?;
                    let dst = self.emit_cross(a, b);
                    return Some((dst, inferred_ty));
                }
                "norm" if args.len() == 1 => {
                    let (a, at) = self.lower_expr(&args[0].value)?;
                    let sym = if matches!(at, Ty::Mat(_, _, _)) {
                        "sci_mat_norm"
                    } else {
                        "sci_vec_norm"
                    };
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: sym.into(),
                        args: vec![a],
                        ret_ty: MirTy::F64,
                    });
                    return Some((dst, inferred_ty));
                }
                "sum" | "min" | "max" if args.len() == 1 => {
                    let rop = match name.as_str() {
                        "sum" => ReduceOp::Sum,
                        "min" => ReduceOp::Min,
                        _ => ReduceOp::Max,
                    };
                    let arg_expr = &args[0].value;
                    let arg_ty = self.lookup_expr_ty(arg_expr.span);
                    let dst = if let Some(ref at) = arg_ty {
                        let kind = if is_matching_broadcast_container(at, BroadcastKind::Vec) {
                            Some(BroadcastKind::Vec)
                        } else if is_matching_broadcast_container(at, BroadcastKind::Mat) {
                            Some(BroadcastKind::Mat)
                        } else {
                            None
                        };
                        if let Some(k) = kind {
                            if self.is_broadcast_root(arg_expr, k) {
                                let mut leaves = Vec::new();
                                if let Some(node) = self.build_broadcast_node(arg_expr, k, &mut leaves) {
                                    if !leaves.is_empty() {
                                        let acc = match k {
                                            BroadcastKind::Vec => self.emit_fused_vec_reduction(rop, &node, &leaves),
                                            BroadcastKind::Mat => self.emit_fused_mat_reduction(rop, &node, &leaves),
                                        };
                                        if inferred_ty == Ty::Int {
                                            let idst = self.new_local(MirTy::I64);
                                            self.emit(MirInst::Unary {
                                                dst: idst,
                                                op: MirUnaryOp::F2I,
                                                src: acc,
                                            });
                                            return Some((idst, Ty::Int));
                                        }
                                        return Some((acc, inferred_ty));
                                    }
                                }
                            }
                        }
                        let (a, actual_ty) = self.lower_expr(arg_expr)?;
                        let leaf = BroadcastNode::Leaf(a);
                        if matches!(actual_ty, Ty::Mat(_, _, _)) {
                            self.emit_fused_mat_reduction(rop, &leaf, &[a])
                        } else {
                            self.emit_fused_vec_reduction(rop, &leaf, &[a])
                        }
                    } else {
                        let (a, actual_ty) = self.lower_expr(arg_expr)?;
                        let leaf = BroadcastNode::Leaf(a);
                        if matches!(actual_ty, Ty::Mat(_, _, _)) {
                            self.emit_fused_mat_reduction(rop, &leaf, &[a])
                        } else {
                            self.emit_fused_vec_reduction(rop, &leaf, &[a])
                        }
                    };
                    if inferred_ty == Ty::Int {
                        let idst = self.new_local(MirTy::I64);
                        self.emit(MirInst::Unary {
                            dst: idst,
                            op: MirUnaryOp::F2I,
                            src: dst,
                        });
                        return Some((idst, Ty::Int));
                    }
                    return Some((dst, inferred_ty));
                }
                "linspace" if args.len() == 3 => {
                    let (a, at) = self.lower_expr(&args[0].value)?;
                    let (b, bt) = self.lower_expr(&args[1].value)?;
                    let (n, _) = self.lower_expr(&args[2].value)?;
                    let af = self.ensure_f64(a, &at);
                    let bf = self.ensure_f64(b, &bt);
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_linspace".into(),
                        args: vec![af, bf, n],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "zeros" if args.len() == 1 => {
                    let (n, _) = self.lower_expr(&args[0].value)?;
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_new".into(),
                        args: vec![n],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "zeros" if args.len() == 2 => {
                    let (r, _) = self.lower_expr(&args[0].value)?;
                    let (c, _) = self.lower_expr(&args[1].value)?;
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_mat_new".into(),
                        args: vec![r, c],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "ones" if args.len() == 1 => {
                    let (n, _) = self.lower_expr(&args[0].value)?;
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_ones".into(),
                        args: vec![n],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "ones" if args.len() == 2 => {
                    let (r, _) = self.lower_expr(&args[0].value)?;
                    let (c, _) = self.lower_expr(&args[1].value)?;
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_mat_ones".into(),
                        args: vec![r, c],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                "copy" | "deepcopy" if args.len() == 1 => {
                    let (v, vt) = self.lower_expr(&args[0].value)?;
                    let mty = self.locals[v.0 as usize];
                    if mty == MirTy::Ptr {
                        let sym = if name == "copy" {
                            "sci_copy"
                        } else {
                            "sci_deepcopy"
                        };
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: sym.into(),
                            args: vec![v],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, vt));
                    }
                    return Some((v, vt));
                }
                _ => {
                    // Package-private / package-imported / extern / imported / user function call
                    let sig = self
                        .ctx
                        .cur_pkg
                        .as_ref()
                        .and_then(|p| {
                            self.ctx
                                .pkg_private_fns
                                .get(p)
                                .and_then(|m| m.get(name))
                                .or_else(|| {
                                    self.ctx
                                        .pkg_imported_fns
                                        .get(p)
                                        .and_then(|m| m.get(name))
                                })
                        })
                        .or_else(|| {
                            if !self.ctx.in_pkg_expr {
                                self.ctx
                                    .user_fns
                                    .get(name)
                                    .or_else(|| self.ctx.imported_fns.get(name))
                            } else {
                                None
                            }
                        })
                        .cloned();
                    if let Some(s) = sig {
                        return self.emit_sig_call(&s, None, args, Some(inferred_ty));
                    }
                    // Fallback: direct call by name
                    let mut arg_locals = Vec::new();
                    for a in args {
                        if let Some((l, _)) = self.lower_expr(&a.value) {
                            arg_locals.push(l);
                        }
                    }
                    let mty = self.ctx.mir_ty_of(&inferred_ty);
                    let dst = if mty == MirTy::Void {
                        None
                    } else {
                        Some(self.new_local(mty))
                    };
                    self.emit(MirInst::Call {
                        dst,
                        callee: name.clone(),
                        args: arg_locals,
                    });
                    return dst.map(|d| (d, inferred_ty));
                }
            }
        }

        // Module & method calls (`ad.*`, `<pkg>.<fn>`, `<recv>.<method>`)
        if let ExprKind::Field { target, name, .. } = &callee.kind {
            if let ExprKind::Ident(m) = &target.kind {
                // `Problem.new(eval, ctx?: ..., ineq_tol?: ..., eq_tol?: ...)` for `std.optimization.Problem`
                if m == "Problem"
                    && name == "new"
                    && matches!(&inferred_ty, Ty::Handle(h) if h == "Problem")
                {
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
                                _ => {}
                            }
                        } else {
                            match pos_idx {
                                0 => eval_arg = Some(a),
                                1 => ineq_tol_arg = Some(a),
                                2 => eq_tol_arg = Some(a),
                                _ => {}
                            }
                            pos_idx += 1;
                        }
                    }
                    let (eval_val, _) = self.lower_expr(&eval_arg?.value)?;
                    let ineq_tol_val = if let Some(a) = ineq_tol_arg {
                        let (v, vt) = self.lower_expr(&a.value)?;
                        self.ensure_f64(v, &vt)
                    } else {
                        let c = self.new_local(MirTy::F64);
                        self.emit(MirInst::ConstFloat { dst: c, val: 1e-8 });
                        c
                    };
                    let eq_tol_val = if let Some(a) = eq_tol_arg {
                        let (v, vt) = self.lower_expr(&a.value)?;
                        self.ensure_f64(v, &vt)
                    } else {
                        let c = self.new_local(MirTy::F64);
                        self.emit(MirInst::ConstFloat { dst: c, val: 1e-8 });
                        c
                    };
                    let raw_dst = self.new_local(MirTy::RawPtr);
                    if let Some(ca) = ctx_arg {
                        let (ctx_val, _) = self.lower_expr(&ca.value)?;
                        let ctx_mty = self.locals[ctx_val.0 as usize];
                        let sym = match ctx_mty {
                            MirTy::F64 => "sci_opt_problem_new_f64",
                            MirTy::I64 => "sci_opt_problem_new_i64",
                            MirTy::Bool => "sci_opt_problem_new_bool",
                            MirTy::Ptr | MirTy::RawPtr => "sci_opt_problem_new_ptr",
                            MirTy::Void => {
                                self.ctx.diags.push(
                                    Diagnostic::error("`Problem.new` `ctx:` argument cannot be `void`")
                                        .with_code("E0204")
                                        .with_label(ca.value.span, "unsupported `ctx` type"),
                                );
                                return None;
                            }
                        };
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(raw_dst),
                            symbol: sym.into(),
                            args: vec![eval_val, ctx_val, ineq_tol_val, eq_tol_val],
                            ret_ty: MirTy::RawPtr,
                        });
                    } else {
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(raw_dst),
                            symbol: "sci_opt_problem_new".into(),
                            args: vec![eval_val, ineq_tol_val, eq_tol_val],
                            ret_ty: MirTy::RawPtr,
                        });
                    }
                    let wrapped = self.emit_extern_wrap(raw_dst, "sci_opt_problem_free");
                    return Some((wrapped, inferred_ty));
                }
                let is_ad_mod =
                    m == "ad" || self.resolve_mod_canonical(m).as_deref() == Some("ad");
                if is_ad_mod {
                    match name.as_str() {
                        // `ad.stop_grad(x)`: identity in primal, zeroes tangent in AD
                        "stop_grad" => {
                            if args.len() == 1 {
                                let (val, vt) = self.lower_expr(&args[0].value)?;
                                let mty = self.locals[val.0 as usize];
                                if mty == MirTy::Void {
                                    return None;
                                }
                                let dst = self.new_local(mty);
                                self.emit(MirInst::StopGrad { dst, src: val });
                                return Some((dst, vt));
                            }
                            return None;
                        }
                        // `ad.deriv(f, x)` -> invokes synthesized `f__jvp(x, 1.0)`
                        "deriv" => {
                            if args.len() == 2 {
                                if let ExprKind::Ident(fn_name) = &args[0].value.kind {
                                    let jvp_name = self.ctx.request_ad(
                                        AdRequestKind::Deriv,
                                        fn_name,
                                        callee.span,
                                    );
                                    let (x, xt) = self.lower_expr(&args[1].value)?;
                                    let xf = self.ensure_f64(x, &xt);
                                    let one = self.new_local(MirTy::F64);
                                    self.emit(MirInst::ConstFloat { dst: one, val: 1.0 });
                                    let dst = self.new_local(MirTy::F64);
                                    self.emit(MirInst::Call {
                                        dst: Some(dst),
                                        callee: jvp_name,
                                        args: vec![xf, one],
                                    });
                                    return Some((dst, inferred_ty));
                                }
                            }
                            self.ctx.diags.push(
                                Diagnostic::error(
                                    "cannot lower `ad.deriv`: target must be the name of a top-level SciScript function",
                                )
                                .with_code("E0211")
                                .with_label(callee.span, "unsupported `ad.deriv` target"),
                            );
                            return None;
                        }
                        // `ad.value_and_deriv(f, x)` -> invokes synthesized `f__jvp_pair(x, 1.0)`
                        "value_and_deriv" => {
                            if args.len() == 2 {
                                if let ExprKind::Ident(fn_name) = &args[0].value.kind {
                                    let jvp_name = self.ctx.request_ad(
                                        AdRequestKind::ValueAndDeriv,
                                        fn_name,
                                        callee.span,
                                    );
                                    let (x, xt) = self.lower_expr(&args[1].value)?;
                                    let xf = self.ensure_f64(x, &xt);
                                    let one = self.new_local(MirTy::F64);
                                    self.emit(MirInst::ConstFloat { dst: one, val: 1.0 });
                                    let dst = self.new_local(MirTy::Ptr);
                                    self.emit(MirInst::Call {
                                        dst: Some(dst),
                                        callee: jvp_name,
                                        args: vec![xf, one],
                                    });
                                    return Some((dst, inferred_ty));
                                }
                            }
                            self.ctx.diags.push(
                                Diagnostic::error(
                                    "cannot lower `ad.value_and_deriv`: target must be the name of a top-level SciScript function",
                                )
                                .with_code("E0211")
                                .with_label(callee.span, "unsupported `ad.value_and_deriv` target"),
                            );
                            return None;
                        }
                        // `ad.grad(f, x)` -> invokes synthesized `f__grad(x)`
                        // `ad.grad(f)`    -> returns synthesized function pointer `f__grad`
                        "grad" => {
                            if args.len() == 1 {
                                if let ExprKind::Ident(fn_name) = &args[0].value.kind {
                                    let grad_name = self.ctx.request_ad(
                                        AdRequestKind::Grad,
                                        fn_name,
                                        callee.span,
                                    );
                                    let dst = self.new_local(MirTy::RawPtr);
                                    self.emit(MirInst::FnAddr {
                                        dst,
                                        name: grad_name,
                                    });
                                    return Some((dst, inferred_ty));
                                }
                            }
                            if args.len() >= 2 {
                                if let ExprKind::Ident(fn_name) = &args[0].value.kind {
                                    let grad_name = self.ctx.request_ad(
                                        AdRequestKind::Grad,
                                        fn_name,
                                        callee.span,
                                    );
                                    let mut call_args = Vec::with_capacity(args.len() - 1);
                                    for a in args.iter().skip(1) {
                                        let (v, _) = self.lower_expr(&a.value)?;
                                        call_args.push(v);
                                    }
                                    let dst = self.new_local(MirTy::Ptr);
                                    self.emit(MirInst::Call {
                                        dst: Some(dst),
                                        callee: grad_name,
                                        args: call_args,
                                    });
                                    return Some((dst, inferred_ty));
                                }
                            }
                            self.ctx.diags.push(
                                Diagnostic::error(
                                    "cannot lower `ad.grad`: target must be the name of a top-level SciScript function",
                                )
                                .with_code("E0211")
                                .with_label(callee.span, "unsupported `ad.grad` target"),
                            );
                            return None;
                        }
                        // `ad.value_and_grad(f, x)` -> invokes synthesized `f__value_and_grad(x)`
                        // `ad.value_and_grad(f)`    -> returns synthesized fn ptr (`f__value_and_grad` or `f__problem_vag` for `Eval`)
                        "value_and_grad" => {
                            if args.len() == 1 {
                                if let ExprKind::Ident(fn_name) = &args[0].value.kind {
                                    let is_eval_ret = matches!(
                                        &inferred_ty,
                                        Ty::Fn { ret, .. } if matches!(ret.as_ref(), Ty::Struct(s) if s == "Eval")
                                    );
                                    let kind = if is_eval_ret {
                                        AdRequestKind::ProblemValueAndGrad
                                    } else {
                                        AdRequestKind::ValueAndGrad
                                    };
                                    let vag_name =
                                        self.ctx.request_ad(kind, fn_name, callee.span);
                                    let dst = self.new_local(MirTy::RawPtr);
                                    self.emit(MirInst::FnAddr {
                                        dst,
                                        name: vag_name,
                                    });
                                    return Some((dst, inferred_ty));
                                }
                            }
                            if args.len() >= 2 {
                                if let ExprKind::Ident(fn_name) = &args[0].value.kind {
                                    let vg_name = self.ctx.request_ad(
                                        AdRequestKind::ValueAndGrad,
                                        fn_name,
                                        callee.span,
                                    );
                                    let mut call_args = Vec::with_capacity(args.len() - 1);
                                    for a in args.iter().skip(1) {
                                        let (v, _) = self.lower_expr(&a.value)?;
                                        call_args.push(v);
                                    }
                                    let dst = self.new_local(MirTy::Ptr);
                                    self.emit(MirInst::Call {
                                        dst: Some(dst),
                                        callee: vg_name,
                                        args: call_args,
                                    });
                                    return Some((dst, inferred_ty));
                                }
                            }
                            self.ctx.diags.push(
                                Diagnostic::error(
                                    "cannot lower `ad.value_and_grad`: target must be the name of a top-level SciScript function",
                                )
                                .with_code("E0211")
                                .with_label(callee.span, "unsupported `ad.value_and_grad` target"),
                            );
                            return None;
                        }
                        _ => {}
                    }
                }
                // Generic package module function call (loaded from `.sci` package files)
                if let Some(canonical) = self.resolve_mod_canonical(m) {
                    if let Some(sig) = self
                        .ctx
                        .pkg_fns
                        .get(&(canonical, name.clone()))
                        .cloned()
                    {
                        return self.emit_sig_call(&sig, None, args, Some(inferred_ty));
                    }
                }
                // Static/associated `impl` method call on a bare type (`Counter.new(...)`) or type param (`T.zero()`)
                if self.lookup_var(m).is_none() {
                    let resolved_type_name = self
                        .type_subst
                        .get(m)
                        .and_then(ty_impl_key_for_mir)
                        .unwrap_or_else(|| m.clone());
                    if let Some(sig) = self
                        .ctx
                        .method_fns
                        .get(&(resolved_type_name, name.clone()))
                        .filter(|s| s.is_static)
                        .cloned()
                    {
                        return self.emit_sig_call(&sig, None, args, Some(inferred_ty));
                    }
                }
            }
            // Static/associated `impl` method call on a module-qualified type (`counter.Counter.new(...)`)
            if let ExprKind::Field {
                target: inner_target,
                name: tname,
                ..
            } = &target.kind
            {
                if let ExprKind::Ident(m) = &inner_target.kind {
                    if self.resolve_mod_canonical(m).is_some() {
                        if let Some(sig) = self
                            .ctx
                            .method_fns
                            .get(&(tname.clone(), name.clone()))
                            .filter(|s| s.is_static)
                            .cloned()
                        {
                            return self.emit_sig_call(&sig, None, args, Some(inferred_ty));
                        }
                    }
                }
            }

            // Enum payload variant constructor (`ElementBehavior.RectFlexBeam(...)` or `mod.Enum.Var(...)`)
            if let Some(raw_ename) = self.extract_enum_type_target(target) {
                let ename = match &inferred_ty {
                    Ty::Enum(inst) if self.ctx.checked.enums.contains_key(inst) => inst.clone(),
                    _ => raw_ename,
                };
                if let Some(vinfo) = self
                    .ctx
                    .checked
                    .enums
                    .get(&ename)
                    .and_then(|e| e.variants.get(name))
                    .cloned()
                {
                    let total_len = (1 + vinfo.fields.len()) as i64;
                    let len_loc = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt {
                        dst: len_loc,
                        val: total_len,
                    });
                    let ptr = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(ptr),
                        symbol: "sci_tuple_new".into(),
                        args: vec![len_loc],
                        ret_ty: MirTy::Ptr,
                    });
                    let tag = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt {
                        dst: tag,
                        val: vinfo.index as i64,
                    });
                    self.emit_tuple_set(ptr, 0, tag, MirTy::I64);
                    for (idx, (opt_fname, fty)) in vinfo.fields.iter().enumerate() {
                        let arg_expr = opt_fname
                            .as_deref()
                            .and_then(|fnm| {
                                args.iter()
                                    .find(|a| a.name.as_deref() == Some(fnm))
                                    .map(|a| &a.value)
                            })
                            .or_else(|| args.get(idx).filter(|a| a.name.is_none()).map(|a| &a.value));
                        if let Some(e) = arg_expr {
                            if let Some((fval, fval_ty)) = self.lower_expr(e) {
                                let target_mty = self.ctx.mir_ty_of(fty);
                                let val_to_store = if target_mty == MirTy::F64 {
                                    self.ensure_f64(fval, &fval_ty)
                                } else {
                                    fval
                                };
                                self.emit_tuple_set(ptr, (idx + 1) as u32, val_to_store, target_mty);
                            }
                        }
                    }
                    return Some((ptr, Ty::Enum(ename)));
                }
            }

            // Builtin `Option.Some(v)`, `Result.Ok(v)`, `Result.Err(e)` static constructors
            if let ExprKind::Ident(tname) = &target.kind {
                if self.lookup_var(tname).is_none() {
                    if tname == "Option" && name == "Some" && args.len() == 1 {
                        let (v, vt) = self.lower_expr(&args[0].value)?;
                        let inner_ty = match &inferred_ty {
                            Ty::Option(e) if **e != Ty::Never => e.as_ref(),
                            _ => &vt,
                        };
                        let ptr = self.emit_tagged_pair(1, v, inner_ty);
                        return Some((ptr, inferred_ty));
                    }
                    if tname == "Result" && name == "Ok" && args.len() == 1 {
                        let (v, vt) = self.lower_expr(&args[0].value)?;
                        let ok_ty = match &inferred_ty {
                            Ty::Result(ok, _) if **ok != Ty::Never => ok.as_ref(),
                            _ => &vt,
                        };
                        let ptr = self.emit_tagged_pair(1, v, ok_ty);
                        return Some((ptr, inferred_ty));
                    }
                    if tname == "Result" && name == "Err" && args.len() == 1 {
                        let (v, vt) = self.lower_expr(&args[0].value)?;
                        let err_ty = match &inferred_ty {
                            Ty::Result(_, err) if **err != Ty::Never => err.as_ref(),
                            _ => &vt,
                        };
                        let ptr = self.emit_tagged_pair(0, v, err_ty);
                        return Some((ptr, inferred_ty));
                    }
                }
            }

            // Receiver method calls
            let (recv, recv_ty) = self.lower_expr(target)?;
            // 1. Package-defined or user-defined `impl` method calls
            let recv_type_name: Option<&str> = match &recv_ty {
                Ty::Handle(h) if !h.starts_with("mod:") => Some(h.as_str()),
                Ty::Struct(s) | Ty::Enum(s) => Some(s.as_str()),
                Ty::Float(_) | Ty::DimFloat(_) => Some("float"),
                Ty::Int => Some("int"),
                Ty::Bool => Some("bool"),
                Ty::Str => Some("str"),
                _ => None,
            };
            if let Some(tname) = recv_type_name {
                let origin_base = match &recv_ty {
                    Ty::Struct(s) => self
                        .ctx
                        .checked
                        .structs
                        .get(s)
                        .and_then(|i| i.base_name.clone()),
                    Ty::Enum(e) => self
                        .ctx
                        .checked
                        .enums
                        .get(e)
                        .and_then(|i| i.base_name.clone()),
                    _ => None,
                };
                let lookup_name = if self
                    .ctx
                    .method_fns
                    .contains_key(&(tname.to_string(), name.clone()))
                {
                    tname.to_string()
                } else if let Some(b) = origin_base {
                    b
                } else {
                    tname.to_string()
                };
                if let Some(sig) = self
                    .ctx
                    .method_fns
                    .get(&(lookup_name, name.clone()))
                    .cloned()
                {
                    if let Some(decl) = self.ctx.generic_fn_decls.get(&sig.mir_name).cloned() {
                        let mono_sig = self.monomorphize_generic_method_call(
                            &sig,
                            &decl,
                            &recv_ty,
                            args,
                            Some(&inferred_ty),
                        );
                        return self.emit_sig_call(&mono_sig, Some(recv), args, Some(inferred_ty));
                    }
                    return self.emit_sig_call(&sig, Some(recv), args, Some(inferred_ty));
                }
            }
            // 2. Core primitive methods (`Vec.*`, `Str.*`, `Mat.shape`, `Option.*`, `Result.*`)
            match (&recv_ty, name.as_str()) {
                (Ty::Vec(_, _), "len") => {
                    let dst = self.emit_vec_len(recv, &recv_ty);
                    return Some((dst, Ty::Int));
                }
                (Ty::Vec(_, _), "is_empty") => {
                    let len = self.emit_vec_len(recv, &recv_ty);
                    let zero = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: zero, val: 0 });
                    let dst = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst,
                        op: MirBinOp::IEq,
                        lhs: len,
                        rhs: zero,
                    });
                    return Some((dst, Ty::Bool));
                }
                (Ty::Vec(_, _), "push") if args.len() == 1 => {
                    let (v, vt) = self.lower_expr(&args[0].value)?;
                    if self.ctx.is_obj_vec(&recv_ty) {
                        self.emit(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_obj_vec_push".into(),
                            args: vec![recv, v],
                            ret_ty: MirTy::Void,
                        });
                    } else {
                        let fv = self.ensure_f64(v, &vt);
                        self.emit(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_vec_push".into(),
                            args: vec![recv, fv],
                            ret_ty: MirTy::Void,
                        });
                    }
                    return None;
                }
                (Ty::Vec(elem_ty, _), "pop") => {
                    let dst = self.new_local(MirTy::Ptr);
                    if self.ctx.is_obj_vec(&recv_ty) {
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_obj_vec_pop".into(),
                            args: vec![recv],
                            ret_ty: MirTy::Ptr,
                        });
                    } else {
                        let kind_val: i64 = match elem_ty.as_ref() {
                            Ty::Int => 1,
                            Ty::Bool => 2,
                            _ => 0,
                        };
                        let kind_loc = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: kind_loc,
                            val: kind_val,
                        });
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_vec_pop".into(),
                            args: vec![recv, kind_loc],
                            ret_ty: MirTy::Ptr,
                        });
                    }
                    return Some((dst, inferred_ty));
                }
                (Ty::Vec(_, _), "extend") if args.len() == 1 => {
                    let (other, _) = self.lower_expr(&args[0].value)?;
                    let sym = if self.ctx.is_obj_vec(&recv_ty) {
                        "sci_obj_vec_extend"
                    } else {
                        "sci_vec_extend"
                    };
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: sym.into(),
                        args: vec![recv, other],
                        ret_ty: MirTy::Void,
                    });
                    return None;
                }
                (Ty::Vec(_, _), "clear") => {
                    let sym = if self.ctx.is_obj_vec(&recv_ty) {
                        "sci_obj_vec_clear"
                    } else {
                        "sci_vec_clear"
                    };
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: sym.into(),
                        args: vec![recv],
                        ret_ty: MirTy::Void,
                    });
                    return None;
                }
                (Ty::Vec(_, _), "insert") if args.len() == 2 => {
                    let (idx, _) = self.lower_expr(&args[0].value)?;
                    let (val, vty) = self.lower_expr(&args[1].value)?;
                    if self.ctx.is_obj_vec(&recv_ty) {
                        self.emit(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_obj_vec_insert".into(),
                            args: vec![recv, idx, val],
                            ret_ty: MirTy::Void,
                        });
                    } else {
                        let fv = self.ensure_f64(val, &vty);
                        self.emit(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_vec_insert".into(),
                            args: vec![recv, idx, fv],
                            ret_ty: MirTy::Void,
                        });
                    }
                    return None;
                }
                (Ty::Vec(elem_ty, _), "remove") if args.len() == 1 => {
                    let (idx, _) = self.lower_expr(&args[0].value)?;
                    if self.ctx.is_obj_vec(&recv_ty) {
                        let emty = self.ctx.mir_ty_of(elem_ty);
                        let dst = self.new_local(emty);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_obj_vec_remove".into(),
                            args: vec![recv, idx],
                            ret_ty: emty,
                        });
                        return Some((dst, (**elem_ty).clone()));
                    } else {
                        let raw = self.new_local(MirTy::F64);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(raw),
                            symbol: "sci_vec_remove".into(),
                            args: vec![recv, idx],
                            ret_ty: MirTy::F64,
                        });
                        if **elem_ty == Ty::Int {
                            let idst = self.new_local(MirTy::I64);
                            self.emit(MirInst::Unary {
                                dst: idst,
                                op: MirUnaryOp::F2I,
                                src: raw,
                            });
                            return Some((idst, Ty::Int));
                        }
                        if **elem_ty == Ty::Bool {
                            let zero = self.new_local(MirTy::F64);
                            self.emit(MirInst::ConstFloat { dst: zero, val: 0.0 });
                            let bdst = self.new_local(MirTy::Bool);
                            self.emit(MirInst::Binary {
                                dst: bdst,
                                op: MirBinOp::FNe,
                                lhs: raw,
                                rhs: zero,
                            });
                            return Some((bdst, Ty::Bool));
                        }
                        return Some((raw, (**elem_ty).clone()));
                    }
                }
                (Ty::Vec(_, _), "reverse") => {
                    let sym = if self.ctx.is_obj_vec(&recv_ty) {
                        "sci_obj_vec_reverse"
                    } else {
                        "sci_vec_reverse"
                    };
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: sym.into(),
                        args: vec![recv],
                        ret_ty: MirTy::Void,
                    });
                    return None;
                }
                (Ty::Option(_), "is_some") | (Ty::Result(_, _), "is_ok") => {
                    let tag = self.emit_tuple_get(recv, 0, MirTy::I64);
                    let one = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: one, val: 1 });
                    let dst = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst,
                        op: MirBinOp::IEq,
                        lhs: tag,
                        rhs: one,
                    });
                    return Some((dst, Ty::Bool));
                }
                (Ty::Option(_), "is_none") | (Ty::Result(_, _), "is_err") => {
                    let tag = self.emit_tuple_get(recv, 0, MirTy::I64);
                    let zero = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: zero, val: 0 });
                    let dst = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst,
                        op: MirBinOp::IEq,
                        lhs: tag,
                        rhs: zero,
                    });
                    return Some((dst, Ty::Bool));
                }
                (Ty::Option(inner), "unwrap") | (Ty::Result(inner, _), "unwrap") => {
                    let msg = if matches!(recv_ty, Ty::Option(_)) {
                        "called `Option.unwrap()` on a `None` value"
                    } else {
                        "called `Result.unwrap()` on an `Err` value"
                    };
                    return self.emit_tagged_unwrap(recv, 1, inner, msg, None);
                }
                (Ty::Result(_, err), "unwrap_err") => {
                    return self.emit_tagged_unwrap(
                        recv,
                        0,
                        err,
                        "called `Result.unwrap_err()` on an `Ok` value",
                        None,
                    );
                }
                (Ty::Option(inner), "expect") | (Ty::Result(inner, _), "expect")
                    if args.len() == 1 =>
                {
                    let (msg_loc, _) = self.lower_expr(&args[0].value)?;
                    return self.emit_tagged_unwrap(recv, 1, inner, "", Some(msg_loc));
                }
                (Ty::Option(inner), "unwrap_or") | (Ty::Result(inner, _), "unwrap_or")
                    if args.len() == 1 =>
                {
                    let (def_val, def_ty) = self.lower_expr(&args[0].value)?;
                    let out_ty = if **inner != Ty::Never {
                        (**inner).clone()
                    } else {
                        def_ty.clone()
                    };
                    let mty = self.ctx.mir_ty_of(&out_ty);
                    let tag = self.emit_tuple_get(recv, 0, MirTy::I64);
                    let one = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: one, val: 1 });
                    let is_ok = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst: is_ok,
                        op: MirBinOp::IEq,
                        lhs: tag,
                        rhs: one,
                    });
                    let some_bb = self.new_block();
                    let none_bb = self.new_block();
                    let merge_bb = self.new_block();
                    let res = if mty != MirTy::Void {
                        Some(self.new_local(mty))
                    } else {
                        None
                    };
                    self.terminate(MirTerm::Branch {
                        cond: is_ok,
                        then_bb: some_bb,
                        else_bb: none_bb,
                    });
                    self.switch_to(some_bb);
                    if let Some(slot) = res {
                        let v = self.emit_tuple_get(recv, 1, mty);
                        self.emit(MirInst::Copy { dst: slot, src: v });
                    }
                    self.terminate(MirTerm::Jump(merge_bb));
                    self.switch_to(none_bb);
                    if let Some(slot) = res {
                        let dv = if mty == MirTy::F64 {
                            self.ensure_f64(def_val, &def_ty)
                        } else {
                            def_val
                        };
                        self.emit(MirInst::Copy { dst: slot, src: dv });
                    }
                    self.terminate(MirTerm::Jump(merge_bb));
                    self.switch_to(merge_bb);
                    return res.map(|s| (s, out_ty));
                }
                (Ty::Str, "len") => {
                    let dst = self.new_local(MirTy::I64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_len".into(),
                        args: vec![recv],
                        ret_ty: MirTy::I64,
                    });
                    return Some((dst, Ty::Int));
                }
                (Ty::Str, "is_empty") => {
                    let len = self.new_local(MirTy::I64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(len),
                        symbol: "sci_str_len".into(),
                        args: vec![recv],
                        ret_ty: MirTy::I64,
                    });
                    let zero = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: zero, val: 0 });
                    let dst = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst,
                        op: MirBinOp::IEq,
                        lhs: len,
                        rhs: zero,
                    });
                    return Some((dst, Ty::Bool));
                }
                (Ty::Mat(_, _, _), "shape") => {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_mat_shape".into(),
                        args: vec![recv],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, Ty::Tuple(vec![Ty::Int, Ty::Int])));
                }
                _ => {}
            }
        }
        None
    }

    fn emit_vec_len(&mut self, vec: LocalId, vec_ty: &Ty) -> LocalId {
        let dst = self.new_local(MirTy::I64);
        if self.ctx.is_obj_vec(vec_ty) {
            self.emit(MirInst::ObjVecLen { dst, vec });
        } else {
            self.emit(MirInst::VecLen { dst, vec });
        }
        dst
    }

    fn emit_vec_elem_get(&mut self, vec: LocalId, vec_ty: &Ty, idx: LocalId) -> LocalId {
        let elem_ty = match vec_ty {
            Ty::Vec(e, _) => e.as_ref(),
            _ => &Ty::Int,
        };
        if self.ctx.is_obj_vec(vec_ty) {
            let mty = self.ctx.mir_ty_of(elem_ty);
            let dst = self.new_local(mty);
            self.emit(MirInst::ObjVecGet {
                dst,
                vec,
                idx,
                is_rc: mty.is_rc(),
            });
            dst
        } else {
            let raw = self.new_local(MirTy::F64);
            self.emit(MirInst::VecGet { dst: raw, vec, idx });
            if *elem_ty == Ty::Int {
                let idst = self.new_local(MirTy::I64);
                self.emit(MirInst::Unary {
                    dst: idst,
                    op: MirUnaryOp::F2I,
                    src: raw,
                });
                idst
            } else if *elem_ty == Ty::Bool {
                let zero = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat { dst: zero, val: 0.0 });
                let bdst = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: bdst,
                    op: MirBinOp::FNe,
                    lhs: raw,
                    rhs: zero,
                });
                bdst
            } else {
                raw
            }
        }
    }

    fn emit_tagged_unwrap(
        &mut self,
        recv: LocalId,
        expected_tag: i64,
        inner_ty: &Ty,
        static_msg: &str,
        dyn_msg: Option<LocalId>,
    ) -> Option<(LocalId, Ty)> {
        let tag = self.emit_tuple_get(recv, 0, MirTy::I64);
        let exp = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt {
            dst: exp,
            val: expected_tag,
        });
        let ok = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: ok,
            op: MirBinOp::IEq,
            lhs: tag,
            rhs: exp,
        });
        let ok_bb = self.new_block();
        let fail_bb = self.new_block();
        self.terminate(MirTerm::Branch {
            cond: ok,
            then_bb: ok_bb,
            else_bb: fail_bb,
        });
        self.switch_to(fail_bb);
        if let Some(mloc) = dyn_msg {
            self.emit(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_panic".into(),
                args: vec![mloc],
                ret_ty: MirTy::Void,
            });
        } else {
            let str_id = self.ctx.intern_str(static_msg.to_owned());
            self.emit(MirInst::RuntimeCallWithStr {
                dst: None,
                symbol: "sci_panic_static".into(),
                prefix_args: Vec::new(),
                str_id,
                ret_ty: MirTy::Void,
            });
        }
        self.emit_panic_return();
        self.switch_to(ok_bb);
        let mty = self.ctx.mir_ty_of(inner_ty);
        if mty == MirTy::Void {
            None
        } else {
            let dst = self.emit_tuple_get(recv, 1, mty);
            Some((dst, inner_ty.clone()))
        }
    }

    fn emit_extern_unwrap(&mut self, handle: LocalId, take: bool) -> LocalId {
        let raw = self.new_local(MirTy::RawPtr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(raw),
            symbol: if take {
                "sci_extern_take"
            } else {
                "sci_extern_unwrap"
            }
            .into(),
            args: vec![handle],
            ret_ty: MirTy::RawPtr,
        });
        raw
    }

    fn emit_extern_wrap(&mut self, raw: LocalId, drop_sym: &str) -> LocalId {
        let drop_addr = self.new_local(MirTy::RawPtr);
        self.emit(MirInst::ExternFnAddr {
            dst: drop_addr,
            symbol: drop_sym.to_string(),
        });
        let wrapped = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(wrapped),
            symbol: "sci_extern_wrap".into(),
            args: vec![raw, drop_addr],
            ret_ty: MirTy::Ptr,
        });
        wrapped
    }

    fn extract_enum_type_target(&self, target: &Expr) -> Option<String> {
        match &target.kind {
            ExprKind::Ident(ename)
                if self.lookup_var(ename).is_none()
                    && self.ctx.checked.enums.contains_key(ename) =>
            {
                Some(ename.clone())
            }
            ExprKind::Field {
                target: inner,
                name: ename,
                ..
            } => {
                if let ExprKind::Ident(m) = &inner.kind {
                    if self.resolve_mod_canonical(m).is_some()
                        && self.ctx.checked.enums.contains_key(ename)
                    {
                        return Some(ename.clone());
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Resolves a pattern matching a variant of `Enum`, `Option`, or `Result` into
    /// `(tag_index, vec_of_(slot_idx, field_ty, subpattern))`.
    fn resolve_variant_pat<'p>(
        &self,
        pat: &'p Pattern,
        ty: &Ty,
    ) -> Option<(i64, Vec<(u32, Ty, &'p Pattern)>)> {
        match ty {
            Ty::Option(inner) => match pat {
                Pattern::Ident(name, _) if name == "None" || name == "Option.None" => {
                    Some((0, Vec::new()))
                }
                Pattern::Variant { name, args, .. }
                    if name == "Some" || name == "Option.Some" =>
                {
                    let mut out = Vec::new();
                    if let Some(p0) = args.first() {
                        out.push((1, (**inner).clone(), p0));
                    }
                    Some((1, out))
                }
                _ => None,
            },
            Ty::Result(ok, err) => match pat {
                Pattern::Variant { name, args, .. } if name == "Ok" || name == "Result.Ok" => {
                    let mut out = Vec::new();
                    if let Some(p0) = args.first() {
                        out.push((1, (**ok).clone(), p0));
                    }
                    Some((1, out))
                }
                Pattern::Variant { name, args, .. }
                    if name == "Err" || name == "Result.Err" =>
                {
                    let mut out = Vec::new();
                    if let Some(p0) = args.first() {
                        out.push((1, (**err).clone(), p0));
                    }
                    Some((0, out))
                }
                _ => None,
            },
            Ty::Enum(ename) => {
                let einfo = self.ctx.checked.enums.get(ename)?;
                match pat {
                    Pattern::Variant {
                        name,
                        args,
                        named_args,
                        ..
                    } => {
                        let vname = name.rsplit('.').next().unwrap_or(name.as_str());
                        let vinfo = einfo.variants.get(vname)?;
                        let mut out = Vec::new();
                        if !named_args.is_empty() {
                            for nf in named_args {
                                if let Some((idx, (_, fty))) = vinfo
                                    .fields
                                    .iter()
                                    .enumerate()
                                    .find(|(_, (fnm, _))| fnm.as_deref() == Some(nf.name.as_str()))
                                {
                                    out.push(((idx + 1) as u32, fty.clone(), &nf.pat));
                                }
                            }
                        } else {
                            for (idx, subpat) in args.iter().enumerate() {
                                let fty = vinfo
                                    .fields
                                    .get(idx)
                                    .map(|(_, t)| t.clone())
                                    .unwrap_or_else(Ty::float_dimless);
                                out.push(((idx + 1) as u32, fty, subpat));
                            }
                        }
                        Some((vinfo.index as i64, out))
                    }
                    Pattern::Ident(name, _) => {
                        let vname = name.rsplit('.').next().unwrap_or(name.as_str());
                        if name.contains('.') || einfo.variants.contains_key(vname) {
                            einfo
                                .variants
                                .get(vname)
                                .map(|v| (v.index as i64, Vec::new()))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn collect_pattern_bindings(&self, pat: &Pattern, ty: &Ty, out: &mut IndexMap<String, Ty>) {
        if let Some((_, fields)) = self.resolve_variant_pat(pat, ty) {
            for (_, fty, subpat) in fields {
                self.collect_pattern_bindings(subpat, &fty, out);
            }
            return;
        }
        match pat {
            Pattern::Wildcard(_)
            | Pattern::IntLit(_, _)
            | Pattern::FloatLit(_, _)
            | Pattern::BoolLit(_, _)
            | Pattern::StrLit(_, _)
            | Pattern::Range { .. } => {}
            Pattern::Ident(name, _) => {
                out.entry(name.clone()).or_insert_with(|| ty.clone());
            }
            Pattern::Binding { name, subpat, .. } => {
                self.collect_pattern_bindings(subpat, ty, out);
                out.entry(name.clone()).or_insert_with(|| ty.clone());
            }
            Pattern::Or(alts, _) => {
                if let Some(first) = alts.first() {
                    self.collect_pattern_bindings(first, ty, out);
                }
            }
            Pattern::Tuple {
                elems, rest_pos, ..
            } => {
                if let Ty::Tuple(elem_tys) = ty {
                    let split = rest_pos.unwrap_or(elems.len());
                    let suffix_len = elems.len().saturating_sub(split);
                    for (i, p) in elems.iter().enumerate() {
                        let slot_idx = if i < split {
                            i
                        } else {
                            elem_tys.len().saturating_sub(suffix_len) + (i - split)
                        };
                        let ety = elem_tys
                            .get(slot_idx)
                            .cloned()
                            .unwrap_or_else(Ty::float_dimless);
                        self.collect_pattern_bindings(p, &ety, out);
                    }
                }
            }
            Pattern::Struct { fields, .. } => {
                if let Ty::Struct(sname) = ty {
                    if let Some(info) = self.ctx.checked.structs.get(sname) {
                        for f in fields {
                            if let Some(fty) = info.fields.get(&f.name) {
                                self.collect_pattern_bindings(&f.pat, fty, out);
                            }
                        }
                    }
                }
            }
            Pattern::Slice {
                elems,
                rest_binding,
                ..
            } => {
                if let Ty::Vec(elem_ty, _) = ty {
                    for p in elems {
                        self.collect_pattern_bindings(p, elem_ty, out);
                    }
                    if let Some((rname, _)) = rest_binding {
                        out.entry(rname.clone()).or_insert_with(|| {
                            Ty::Vec(elem_ty.clone(), sciscript_ty::ShapeDim::Dynamic)
                        });
                    }
                }
            }
            Pattern::Variant { .. } => {}
        }
    }

    /// Continuation-passing pattern matcher: tests `val: ty` against `pat`, writing any matched
    /// variable bindings into `bound_slots`, and branching to `on_match_bb` or `on_fail_bb`.
    fn lower_pat_match(
        &mut self,
        pat: &Pattern,
        val: LocalId,
        ty: &Ty,
        on_match_bb: BlockId,
        on_fail_bb: BlockId,
        bound_slots: &IndexMap<String, (LocalId, Ty)>,
    ) {
        if let Some((tag_val, fields)) = self.resolve_variant_pat(pat, ty) {
            let tag = self.emit_tuple_get(val, 0, MirTy::I64);
            let expected = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt {
                dst: expected,
                val: tag_val,
            });
            let eq = self.new_local(MirTy::Bool);
            self.emit(MirInst::Binary {
                dst: eq,
                op: MirBinOp::IEq,
                lhs: tag,
                rhs: expected,
            });
            if fields.is_empty() {
                self.terminate(MirTerm::Branch {
                    cond: eq,
                    then_bb: on_match_bb,
                    else_bb: on_fail_bb,
                });
                return;
            }
            let first_field_bb = self.new_block();
            self.terminate(MirTerm::Branch {
                cond: eq,
                then_bb: first_field_bb,
                else_bb: on_fail_bb,
            });
            self.switch_to(first_field_bb);
            for (idx, (slot_idx, fty, subpat)) in fields.iter().enumerate() {
                let is_last = idx + 1 == fields.len();
                let next_ok_bb = if is_last {
                    on_match_bb
                } else {
                    self.new_block()
                };
                let fmty = self.ctx.mir_ty_of(fty);
                let fval = if fmty == MirTy::Void {
                    let z = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: z, val: 0 });
                    z
                } else {
                    self.emit_tuple_get(val, *slot_idx, fmty)
                };
                self.lower_pat_match(subpat, fval, fty, next_ok_bb, on_fail_bb, bound_slots);
                if !is_last {
                    self.switch_to(next_ok_bb);
                }
            }
            return;
        }

        match pat {
            Pattern::Wildcard(_) => {
                self.terminate(MirTerm::Jump(on_match_bb));
            }
            Pattern::Ident(name, _) => {
                if let Some(&(slot, ref slot_ty)) = bound_slots.get(name) {
                    let slot_mty = self.locals[slot.0 as usize];
                    let src = if slot_mty == MirTy::F64 {
                        self.ensure_f64(val, ty)
                    } else {
                        let _ = slot_ty;
                        val
                    };
                    self.emit(MirInst::Copy { dst: slot, src });
                }
                self.terminate(MirTerm::Jump(on_match_bb));
            }
            Pattern::Binding { name, subpat, .. } => {
                let bind_bb = self.new_block();
                self.lower_pat_match(subpat, val, ty, bind_bb, on_fail_bb, bound_slots);
                self.switch_to(bind_bb);
                if let Some(&(slot, _)) = bound_slots.get(name) {
                    let slot_mty = self.locals[slot.0 as usize];
                    let src = if slot_mty == MirTy::F64 {
                        self.ensure_f64(val, ty)
                    } else {
                        val
                    };
                    self.emit(MirInst::Copy { dst: slot, src });
                }
                self.terminate(MirTerm::Jump(on_match_bb));
            }
            Pattern::Or(alts, _) => {
                if alts.is_empty() {
                    self.terminate(MirTerm::Jump(on_fail_bb));
                    return;
                }
                for (i, alt) in alts.iter().enumerate() {
                    let is_last = i + 1 == alts.len();
                    let next_alt_bb = if is_last {
                        on_fail_bb
                    } else {
                        self.new_block()
                    };
                    self.lower_pat_match(alt, val, ty, on_match_bb, next_alt_bb, bound_slots);
                    if !is_last {
                        self.switch_to(next_alt_bb);
                    }
                }
            }
            Pattern::IntLit(n, _) => {
                let eq = if matches!(ty, Ty::Float(_) | Ty::DimFloat(_)) {
                    let lit = self.new_local(MirTy::F64);
                    self.emit(MirInst::ConstFloat {
                        dst: lit,
                        val: *n as f64,
                    });
                    let vf = self.ensure_f64(val, ty);
                    let d = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst: d,
                        op: MirBinOp::FEq,
                        lhs: vf,
                        rhs: lit,
                    });
                    d
                } else {
                    let lit = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: lit, val: *n });
                    let d = self.new_local(MirTy::Bool);
                    self.emit(MirInst::Binary {
                        dst: d,
                        op: MirBinOp::IEq,
                        lhs: val,
                        rhs: lit,
                    });
                    d
                };
                self.terminate(MirTerm::Branch {
                    cond: eq,
                    then_bb: on_match_bb,
                    else_bb: on_fail_bb,
                });
            }
            Pattern::FloatLit(f, _) => {
                let lit = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat { dst: lit, val: *f });
                let vf = self.ensure_f64(val, ty);
                let eq = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: eq,
                    op: MirBinOp::FEq,
                    lhs: vf,
                    rhs: lit,
                });
                self.terminate(MirTerm::Branch {
                    cond: eq,
                    then_bb: on_match_bb,
                    else_bb: on_fail_bb,
                });
            }
            Pattern::BoolLit(b, _) => {
                let lit = self.new_local(MirTy::Bool);
                self.emit(MirInst::ConstBool { dst: lit, val: *b });
                let eq = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: eq,
                    op: MirBinOp::IEq,
                    lhs: val,
                    rhs: lit,
                });
                self.terminate(MirTerm::Branch {
                    cond: eq,
                    then_bb: on_match_bb,
                    else_bb: on_fail_bb,
                });
            }
            Pattern::StrLit(s, _) => {
                let str_id = self.ctx.intern_str(s.clone());
                let lit = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCallWithStr {
                    dst: Some(lit),
                    symbol: "sci_str_new".into(),
                    prefix_args: Vec::new(),
                    str_id,
                    ret_ty: MirTy::Ptr,
                });
                let eq = self.new_local(MirTy::Bool);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(eq),
                    symbol: "sci_str_eq".into(),
                    args: vec![val, lit],
                    ret_ty: MirTy::Bool,
                });
                self.terminate(MirTerm::Branch {
                    cond: eq,
                    then_bb: on_match_bb,
                    else_bb: on_fail_bb,
                });
            }
            Pattern::Range {
                start,
                end,
                inclusive,
                ..
            } => {
                let is_float = matches!(ty, Ty::Float(_) | Ty::DimFloat(_));
                if let Some(sb) = start {
                    let lo_ok = if is_float {
                        let sv = match sb {
                            PatternBound::Int(n, _) => *n as f64,
                            PatternBound::Float(f, _) => *f,
                        };
                        let lit = self.new_local(MirTy::F64);
                        self.emit(MirInst::ConstFloat { dst: lit, val: sv });
                        let vf = self.ensure_f64(val, ty);
                        let d = self.new_local(MirTy::Bool);
                        self.emit(MirInst::Binary {
                            dst: d,
                            op: MirBinOp::FGe,
                            lhs: vf,
                            rhs: lit,
                        });
                        d
                    } else {
                        let sv = match sb {
                            PatternBound::Int(n, _) => *n,
                            PatternBound::Float(f, _) => *f as i64,
                        };
                        let lit = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt { dst: lit, val: sv });
                        let d = self.new_local(MirTy::Bool);
                        self.emit(MirInst::Binary {
                            dst: d,
                            op: MirBinOp::IGe,
                            lhs: val,
                            rhs: lit,
                        });
                        d
                    };
                    if end.is_none() {
                        self.terminate(MirTerm::Branch {
                            cond: lo_ok,
                            then_bb: on_match_bb,
                            else_bb: on_fail_bb,
                        });
                        return;
                    }
                    let hi_bb = self.new_block();
                    self.terminate(MirTerm::Branch {
                        cond: lo_ok,
                        then_bb: hi_bb,
                        else_bb: on_fail_bb,
                    });
                    self.switch_to(hi_bb);
                }
                if let Some(eb) = end {
                    let hi_ok = if is_float {
                        let ev = match eb {
                            PatternBound::Int(n, _) => *n as f64,
                            PatternBound::Float(f, _) => *f,
                        };
                        let lit = self.new_local(MirTy::F64);
                        self.emit(MirInst::ConstFloat { dst: lit, val: ev });
                        let vf = self.ensure_f64(val, ty);
                        let d = self.new_local(MirTy::Bool);
                        self.emit(MirInst::Binary {
                            dst: d,
                            op: if *inclusive {
                                MirBinOp::FLe
                            } else {
                                MirBinOp::FLt
                            },
                            lhs: vf,
                            rhs: lit,
                        });
                        d
                    } else {
                        let ev = match eb {
                            PatternBound::Int(n, _) => *n,
                            PatternBound::Float(f, _) => *f as i64,
                        };
                        let lit = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt { dst: lit, val: ev });
                        let d = self.new_local(MirTy::Bool);
                        self.emit(MirInst::Binary {
                            dst: d,
                            op: if *inclusive {
                                MirBinOp::ILe
                            } else {
                                MirBinOp::ILt
                            },
                            lhs: val,
                            rhs: lit,
                        });
                        d
                    };
                    self.terminate(MirTerm::Branch {
                        cond: hi_ok,
                        then_bb: on_match_bb,
                        else_bb: on_fail_bb,
                    });
                } else {
                    self.terminate(MirTerm::Jump(on_match_bb));
                }
            }
            Pattern::Tuple {
                elems, rest_pos, ..
            } => {
                if elems.is_empty() {
                    self.terminate(MirTerm::Jump(on_match_bb));
                    return;
                }
                let elem_tys = match ty {
                    Ty::Tuple(ts) => ts.clone(),
                    _ => vec![Ty::float_dimless(); elems.len()],
                };
                let split = rest_pos.unwrap_or(elems.len());
                let suffix_len = elems.len().saturating_sub(split);
                for (i, subpat) in elems.iter().enumerate() {
                    let is_last = i + 1 == elems.len();
                    let next_ok_bb = if is_last {
                        on_match_bb
                    } else {
                        self.new_block()
                    };
                    let slot_idx = if i < split {
                        i
                    } else {
                        elem_tys.len().saturating_sub(suffix_len) + (i - split)
                    };
                    let ety = elem_tys
                        .get(slot_idx)
                        .cloned()
                        .unwrap_or_else(Ty::float_dimless);
                    let mty = self.ctx.mir_ty_of(&ety);
                    let eval = if mty == MirTy::Void {
                        let z = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt { dst: z, val: 0 });
                        z
                    } else {
                        self.emit_tuple_get(val, slot_idx as u32, mty)
                    };
                    self.lower_pat_match(subpat, eval, &ety, next_ok_bb, on_fail_bb, bound_slots);
                    if !is_last {
                        self.switch_to(next_ok_bb);
                    }
                }
            }
            Pattern::Struct { fields, .. } => {
                if fields.is_empty() {
                    self.terminate(MirTerm::Jump(on_match_bb));
                    return;
                }
                let struct_fields: Vec<(String, Ty)> = match ty {
                    Ty::Struct(sname) => self
                        .ctx
                        .checked
                        .structs
                        .get(sname)
                        .map(|info| {
                            info.fields
                                .iter()
                                .map(|(k, t)| (k.clone(), t.clone()))
                                .collect()
                        })
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                for (idx, f) in fields.iter().enumerate() {
                    let is_last = idx + 1 == fields.len();
                    let next_ok_bb = if is_last {
                        on_match_bb
                    } else {
                        self.new_block()
                    };
                    if let Some((slot_idx, (_, fty))) = struct_fields
                        .iter()
                        .enumerate()
                        .find(|(_, (k, _))| k == &f.name)
                    {
                        let mty = self.ctx.mir_ty_of(fty);
                        let fval = if mty == MirTy::Void {
                            let z = self.new_local(MirTy::I64);
                            self.emit(MirInst::ConstInt { dst: z, val: 0 });
                            z
                        } else {
                            self.emit_tuple_get(val, slot_idx as u32, mty)
                        };
                        self.lower_pat_match(&f.pat, fval, fty, next_ok_bb, on_fail_bb, bound_slots);
                    } else {
                        self.terminate(MirTerm::Jump(next_ok_bb));
                    }
                    if !is_last {
                        self.switch_to(next_ok_bb);
                    }
                }
            }
            Pattern::Slice {
                elems,
                rest_pos,
                rest_binding,
                ..
            } => {
                let elem_ty = match ty {
                    Ty::Vec(e, _) => (**e).clone(),
                    _ => Ty::float_dimless(),
                };
                let vlen = self.emit_vec_len(val, ty);
                let min_len = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: min_len,
                    val: elems.len() as i64,
                });
                let len_ok = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: len_ok,
                    op: if rest_pos.is_some() {
                        MirBinOp::IGe
                    } else {
                        MirBinOp::IEq
                    },
                    lhs: vlen,
                    rhs: min_len,
                });
                if elems.is_empty() && rest_binding.is_none() {
                    self.terminate(MirTerm::Branch {
                        cond: len_ok,
                        then_bb: on_match_bb,
                        else_bb: on_fail_bb,
                    });
                    return;
                }
                let elems_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: len_ok,
                    then_bb: elems_bb,
                    else_bb: on_fail_bb,
                });
                self.switch_to(elems_bb);

                let split = rest_pos.unwrap_or(elems.len());
                let suffix_len = elems.len().saturating_sub(split);

                for (i, subpat) in elems.iter().enumerate() {
                    let is_last = i + 1 == elems.len() && rest_binding.is_none();
                    let next_ok_bb = if is_last {
                        on_match_bb
                    } else {
                        self.new_block()
                    };
                    let elem_idx = if i < split {
                        let k = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: k,
                            val: i as i64,
                        });
                        k
                    } else {
                        let from_end = (suffix_len - (i - split)) as i64;
                        let off = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: off,
                            val: from_end,
                        });
                        let k = self.new_local(MirTy::I64);
                        self.emit(MirInst::Binary {
                            dst: k,
                            op: MirBinOp::ISub,
                            lhs: vlen,
                            rhs: off,
                        });
                        k
                    };
                    let eval = self.emit_vec_elem_get(val, ty, elem_idx);
                    self.lower_pat_match(subpat, eval, &elem_ty, next_ok_bb, on_fail_bb, bound_slots);
                    if !is_last {
                        self.switch_to(next_ok_bb);
                    }
                }

                if let Some((rname, _)) = rest_binding {
                    if let Some(&(slot, _)) = bound_slots.get(rname) {
                        let start_loc = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: start_loc,
                            val: split as i64,
                        });
                        let suffix_loc = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: suffix_loc,
                            val: suffix_len as i64,
                        });
                        let end_loc = self.new_local(MirTy::I64);
                        self.emit(MirInst::Binary {
                            dst: end_loc,
                            op: MirBinOp::ISub,
                            lhs: vlen,
                            rhs: suffix_loc,
                        });
                        let t_bool = self.new_local(MirTy::Bool);
                        self.emit(MirInst::ConstBool {
                            dst: t_bool,
                            val: true,
                        });
                        let f_bool = self.new_local(MirTy::Bool);
                        self.emit(MirInst::ConstBool {
                            dst: f_bool,
                            val: false,
                        });
                        let sym = if self.ctx.is_obj_vec(ty) {
                            "sci_obj_vec_slice"
                        } else {
                            "sci_vec_slice"
                        };
                        let sliced = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(sliced),
                            symbol: sym.into(),
                            args: vec![val, start_loc, t_bool, end_loc, t_bool, f_bool],
                            ret_ty: MirTy::Ptr,
                        });
                        self.emit(MirInst::Copy {
                            dst: slot,
                            src: sliced,
                        });
                    }
                    self.terminate(MirTerm::Jump(on_match_bb));
                }
            }
            Pattern::Variant { .. } => {
                self.terminate(MirTerm::Jump(on_fail_bb));
            }
        }
    }

    fn bind_pattern(&mut self, pat: &Pattern, val: LocalId, ty: Ty) {
        if let Some((_, fields)) = self.resolve_variant_pat(pat, &ty) {
            for (slot_idx, ety, subpat) in fields {
                let mty = self.ctx.mir_ty_of(&ety);
                if mty != MirTy::Void {
                    let dst = self.emit_tuple_get(val, slot_idx, mty);
                    self.bind_pattern(subpat, dst, ety);
                }
            }
            return;
        }
        match pat {
            Pattern::Ident(name, _) => {
                let mty = self.locals[val.0 as usize];
                let slot = self.new_local(mty);
                self.emit(MirInst::Copy { dst: slot, src: val });
                self.bind_var(name.clone(), slot, ty);
            }
            Pattern::Binding { name, subpat, .. } => {
                self.bind_pattern(subpat, val, ty.clone());
                let mty = self.locals[val.0 as usize];
                let slot = self.new_local(mty);
                self.emit(MirInst::Copy { dst: slot, src: val });
                self.bind_var(name.clone(), slot, ty);
            }
            Pattern::Tuple {
                elems, rest_pos, ..
            } => {
                let elem_tys = match ty {
                    Ty::Tuple(ts) => ts,
                    _ => vec![Ty::float_dimless(); elems.len()],
                };
                let split = rest_pos.unwrap_or(elems.len());
                let suffix_len = elems.len().saturating_sub(split);
                for (i, p) in elems.iter().enumerate() {
                    let slot_idx = if i < split {
                        i
                    } else {
                        elem_tys.len().saturating_sub(suffix_len) + (i - split)
                    };
                    let ety = elem_tys
                        .get(slot_idx)
                        .cloned()
                        .unwrap_or_else(Ty::float_dimless);
                    let mty = self.ctx.mir_ty_of(&ety);
                    if mty != MirTy::Void {
                        let dst = self.emit_tuple_get(val, slot_idx as u32, mty);
                        self.bind_pattern(p, dst, ety);
                    }
                }
            }
            Pattern::Struct { fields, .. } => {
                if let Ty::Struct(ref sname) = ty {
                    let struct_fields: Vec<(String, Ty)> = self
                        .ctx
                        .checked
                        .structs
                        .get(sname)
                        .map(|info| {
                            info.fields
                                .iter()
                                .map(|(k, t)| (k.clone(), t.clone()))
                                .collect()
                        })
                        .unwrap_or_default();
                    for f in fields {
                        if let Some((slot_idx, (_, fty))) = struct_fields
                            .iter()
                            .enumerate()
                            .find(|(_, (k, _))| k == &f.name)
                        {
                            let mty = self.ctx.mir_ty_of(fty);
                            if mty != MirTy::Void {
                                let dst = self.emit_tuple_get(val, slot_idx as u32, mty);
                                self.bind_pattern(&f.pat, dst, fty.clone());
                            }
                        }
                    }
                }
            }
            Pattern::Slice {
                elems,
                rest_pos,
                rest_binding,
                ..
            } => {
                let elem_ty = match &ty {
                    Ty::Vec(e, _) => (**e).clone(),
                    _ => Ty::float_dimless(),
                };
                let vlen = self.emit_vec_len(val, &ty);
                let split = rest_pos.unwrap_or(elems.len());
                let suffix_len = elems.len().saturating_sub(split);
                for (i, p) in elems.iter().enumerate() {
                    let idx_loc = if i < split {
                        let k = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: k,
                            val: i as i64,
                        });
                        k
                    } else {
                        let off = self.new_local(MirTy::I64);
                        self.emit(MirInst::ConstInt {
                            dst: off,
                            val: (suffix_len - (i - split)) as i64,
                        });
                        let k = self.new_local(MirTy::I64);
                        self.emit(MirInst::Binary {
                            dst: k,
                            op: MirBinOp::ISub,
                            lhs: vlen,
                            rhs: off,
                        });
                        k
                    };
                    let eval = self.emit_vec_elem_get(val, &ty, idx_loc);
                    self.bind_pattern(p, eval, elem_ty.clone());
                }
                if let Some((rname, _)) = rest_binding {
                    let start_loc = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt {
                        dst: start_loc,
                        val: split as i64,
                    });
                    let suffix_loc = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt {
                        dst: suffix_loc,
                        val: suffix_len as i64,
                    });
                    let end_loc = self.new_local(MirTy::I64);
                    self.emit(MirInst::Binary {
                        dst: end_loc,
                        op: MirBinOp::ISub,
                        lhs: vlen,
                        rhs: suffix_loc,
                    });
                    let t_bool = self.new_local(MirTy::Bool);
                    self.emit(MirInst::ConstBool {
                        dst: t_bool,
                        val: true,
                    });
                    let f_bool = self.new_local(MirTy::Bool);
                    self.emit(MirInst::ConstBool {
                        dst: f_bool,
                        val: false,
                    });
                    let sym = if self.ctx.is_obj_vec(&ty) {
                        "sci_obj_vec_slice"
                    } else {
                        "sci_vec_slice"
                    };
                    let sliced = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(sliced),
                        symbol: sym.into(),
                        args: vec![val, start_loc, t_bool, end_loc, t_bool, f_bool],
                        ret_ty: MirTy::Ptr,
                    });
                    self.bind_var(
                        rname.clone(),
                        sliced,
                        Ty::Vec(Box::new(elem_ty), sciscript_ty::ShapeDim::Dynamic),
                    );
                }
            }
            _ => {}
        }
    }

    fn monomorphize_generic_method_call(
        &mut self,
        sig: &LoweredFnSig,
        decl: &FnDecl,
        recv_ty: &Ty,
        args: &[CallArg],
        override_ret: Option<&Ty>,
    ) -> LoweredFnSig {
        let mut subst: IndexMap<String, Ty> = IndexMap::new();
        let origin_args: Option<(String, Vec<Ty>)> = match recv_ty {
            Ty::Struct(s) => self
                .ctx
                .checked
                .structs
                .get(s)
                .and_then(|i| i.base_name.clone().map(|b| (b, i.type_args.clone()))),
            Ty::Enum(e) => self
                .ctx
                .checked
                .enums
                .get(e)
                .and_then(|i| i.base_name.clone().map(|b| (b, i.type_args.clone()))),
            _ => None,
        };
        if let Some((base, targs)) = origin_args {
            let impl_generics: Vec<GenericParam> = self
                .ctx
                .checked
                .structs
                .get(&base)
                .map(|s| s.generics.clone())
                .or_else(|| self.ctx.checked.enums.get(&base).map(|e| e.generics.clone()))
                .unwrap_or_default();
            for (gp, arg) in impl_generics.iter().zip(targs.iter()) {
                subst.insert(gp.name.clone(), arg.clone());
            }
            // Also bind using the `impl`'s own generic param names (e.g. `impl<T> for A<T>` when `enum A<Type>`).
            for (gp, arg) in decl.generics.iter().zip(targs.iter()) {
                subst.entry(gp.name.clone()).or_insert_with(|| arg.clone());
            }
        }
        for (idx, param) in sig.params.iter().enumerate() {
            let explicit = args
                .iter()
                .find(|a| a.name.as_deref() == Some(param.name.as_str()))
                .map(|a| &a.value)
                .or_else(|| args.get(idx).filter(|a| a.name.is_none()).map(|a| &a.value));
            if let (Some(arg_expr), Some(param_ty)) = (explicit, sig.param_tys.get(idx)) {
                if let Some(arg_ty) = self.expr_concrete_ty(arg_expr) {
                    unify_mir_ty(param_ty, &arg_ty, &mut subst);
                }
            }
        }
        if let Some(ret_ty) = override_ret {
            unify_mir_ty(&sig.ret_ty, ret_ty, &mut subst);
        }

        let mut key_parts = Vec::new();
        for gp in &decl.generics {
            if matches!(gp.kind, GenericParamKind::Type) {
                let concrete = subst
                    .get(&gp.name)
                    .cloned()
                    .unwrap_or_else(Ty::float_dimless);
                key_parts.push(mangle_mir_ty(&concrete));
            }
        }
        let mono_name = format!("{}__mono__{}", sig.mir_name, key_parts.join("__"));
        if let Some(existing) = self.ctx.monomorphized_sigs.get(&mono_name).cloned() {
            return existing;
        }

        let concrete_param_tys: Vec<Ty> = sig
            .param_tys
            .iter()
            .map(|t| subst_ty(t, &subst))
            .collect();
        let concrete_ret_ty = subst_ty(&sig.ret_ty, &subst);

        let mono_sig = LoweredFnSig {
            mir_name: mono_name.clone(),
            params: sig.params.clone(),
            param_tys: concrete_param_tys.clone(),
            ret_ty: concrete_ret_ty.clone(),
            extern_symbol: None,
            from_pkg: sig.from_pkg,
            pkg_name: sig.pkg_name.clone(),
            is_static: sig.is_static,
        };
        self.ctx
            .monomorphized_sigs
            .insert(mono_name.clone(), mono_sig.clone());

        let prev_pkg = self.ctx.cur_pkg.clone();
        let prev_in_pkg = self.ctx.in_pkg_expr;
        if sig.from_pkg {
            self.ctx.cur_pkg = sig.pkg_name.clone();
            self.ctx.in_pkg_expr = true;
        } else {
            self.ctx.cur_pkg = None;
            self.ctx.in_pkg_expr = false;
        }
        let self_param = if sig.is_static {
            None
        } else {
            Some(recv_ty.clone())
        };
        let mir_fn = self.ctx.lower_fn_with_sig_and_subst(
            decl,
            &mono_name,
            self_param,
            &concrete_param_tys,
            &concrete_ret_ty,
            false,
            false,
            subst,
        );
        self.ctx.functions.push(mir_fn);

        self.ctx.cur_pkg = prev_pkg;
        self.ctx.in_pkg_expr = prev_in_pkg;
        mono_sig
    }

    fn monomorphize_generic_call(
        &mut self,
        sig: &LoweredFnSig,
        decl: &FnDecl,
        args: &[CallArg],
        override_ret: Option<&Ty>,
    ) -> LoweredFnSig {
        let mut subst: IndexMap<String, Ty> = IndexMap::new();
        for (idx, param) in sig.params.iter().enumerate() {
            let explicit = args
                .iter()
                .find(|a| a.name.as_deref() == Some(param.name.as_str()))
                .map(|a| &a.value)
                .or_else(|| args.get(idx).filter(|a| a.name.is_none()).map(|a| &a.value));
            if let (Some(arg_expr), Some(param_ty)) = (explicit, sig.param_tys.get(idx)) {
                if let Some(arg_ty) = self.expr_concrete_ty(arg_expr) {
                    unify_mir_ty(param_ty, &arg_ty, &mut subst);
                }
            }
        }
        if let Some(ret_ty) = override_ret {
            unify_mir_ty(&sig.ret_ty, ret_ty, &mut subst);
        }

        let mut key_parts = Vec::new();
        for gp in &decl.generics {
            if matches!(gp.kind, GenericParamKind::Type) {
                let concrete = subst
                    .get(&gp.name)
                    .cloned()
                    .unwrap_or_else(Ty::float_dimless);
                key_parts.push(mangle_mir_ty(&concrete));
            }
        }
        let mono_name = format!("{}__mono__{}", sig.mir_name, key_parts.join("__"));

        if let Some(existing) = self.ctx.monomorphized_sigs.get(&mono_name).cloned() {
            return existing;
        }

        let concrete_param_tys: Vec<Ty> = sig
            .param_tys
            .iter()
            .map(|t| subst_ty(t, &subst))
            .collect();
        let concrete_ret_ty = subst_ty(&sig.ret_ty, &subst);

        let mono_sig = LoweredFnSig {
            mir_name: mono_name.clone(),
            params: sig.params.clone(),
            param_tys: concrete_param_tys.clone(),
            ret_ty: concrete_ret_ty.clone(),
            extern_symbol: None,
            from_pkg: sig.from_pkg,
            pkg_name: sig.pkg_name.clone(),
            is_static: sig.is_static,
        };
        // Cache before lowering body to support recursive generic functions.
        self.ctx
            .monomorphized_sigs
            .insert(mono_name.clone(), mono_sig.clone());

        let prev_pkg = self.ctx.cur_pkg.clone();
        let prev_in_pkg = self.ctx.in_pkg_expr;
        if sig.from_pkg {
            self.ctx.cur_pkg = sig.pkg_name.clone();
            self.ctx.in_pkg_expr = true;
        } else {
            self.ctx.cur_pkg = None;
            self.ctx.in_pkg_expr = false;
        }

        let mir_fn = self.ctx.lower_fn_with_sig_and_subst(
            decl,
            &mono_name,
            None,
            &concrete_param_tys,
            &concrete_ret_ty,
            false,
            false,
            subst,
        );
        self.ctx.functions.push(mir_fn);

        self.ctx.cur_pkg = prev_pkg;
        self.ctx.in_pkg_expr = prev_in_pkg;

        mono_sig
    }

    /// Lower a call to any `LoweredFnSig` (package fn, `extern "C" fn`, `impl` method, or user fn),
    /// handling named-argument reordering and evaluating default parameter expressions generically.
    fn emit_sig_call(
        &mut self,
        sig: &LoweredFnSig,
        recv: Option<LocalId>,
        args: &[CallArg],
        override_ret: Option<Ty>,
    ) -> Option<(LocalId, Ty)> {
        if recv.is_none() && sig.pkg_name.as_deref() == Some("time") {
            if let Some(res) = self.try_lower_std_time_call(sig, args, override_ret.as_ref()) {
                return res;
            }
        }

        if let Some(decl) = self.ctx.generic_fn_decls.get(&sig.mir_name).cloned() {
            let mono_sig = self.monomorphize_generic_call(sig, &decl, args, override_ret.as_ref());
            return self.emit_sig_call(&mono_sig, recv, args, override_ret);
        }

        let mut arg_locals = Vec::with_capacity(sig.params.len() + usize::from(recv.is_some()));
        if let Some(r) = recv {
            arg_locals.push(r);
        }

        // Resolve each parameter slot: named arg -> positional arg -> parameter default expression
        for (idx, param) in sig.params.iter().enumerate() {
            let explicit = args
                .iter()
                .find(|a| a.name.as_deref() == Some(param.name.as_str()))
                .map(|a| &a.value)
                .or_else(|| args.get(idx).filter(|a| a.name.is_none()).map(|a| &a.value));
            let (expr_opt, is_pkg_default) = match explicit {
                Some(e) => (Some(e), false),
                None => (param.default.as_ref(), sig.from_pkg),
            };
            if let Some(e) = expr_opt {
                let prev = self.ctx.in_pkg_expr;
                let prev_pkg = self.ctx.cur_pkg.clone();
                if is_pkg_default {
                    self.ctx.in_pkg_expr = true;
                    if let Some(pn) = &sig.pkg_name {
                        self.ctx.cur_pkg = Some(pn.clone());
                    }
                }
                let lowered = self.lower_expr(e);
                self.ctx.in_pkg_expr = prev;
                self.ctx.cur_pkg = prev_pkg;
                if let Some((mut loc, ty)) = lowered {
                    if let Some(expected_ty) = sig.param_tys.get(idx) {
                        if matches!(expected_ty, Ty::Float(_) | Ty::DimFloat(_)) {
                            loc = self.ensure_f64(loc, &ty);
                        }
                        if let Some(ext_sym) = &sig.extern_symbol {
                            if let Some(drop_sym) = self.ctx.extern_drop_sym(expected_ty) {
                                let take = drop_sym == *ext_sym;
                                loc = self.emit_extern_unwrap(loc, take);
                            }
                        }
                    }
                    arg_locals.push(loc);
                }
            }
        }

        let ret_ty = override_ret
            .filter(|t| *t != Ty::Error && !matches!(t, Ty::Float(d) if d.is_dimensionless() && sig.ret_ty != Ty::float_dimless()))
            .unwrap_or_else(|| sig.ret_ty.clone());

        if let Some(sym) = &sig.extern_symbol {
            if let Some(drop_sym) = self.ctx.extern_drop_sym(&sig.ret_ty) {
                let raw_dst = self.new_local(MirTy::RawPtr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(raw_dst),
                    symbol: sym.clone(),
                    args: arg_locals,
                    ret_ty: MirTy::RawPtr,
                });
                let wrapped = self.emit_extern_wrap(raw_dst, &drop_sym);
                return Some((wrapped, ret_ty));
            }
            let ret_mty = self.ctx.mir_ty_of(&sig.ret_ty);
            let dst = if ret_mty == MirTy::Void {
                None
            } else {
                Some(self.new_local(ret_mty))
            };
            self.emit(MirInst::RuntimeCall {
                dst,
                symbol: sym.clone(),
                args: arg_locals,
                ret_ty: ret_mty,
            });
            dst.map(|d| (d, ret_ty))
        } else {
            let ret_mty = self.ctx.mir_ty_of(&sig.ret_ty);
            let dst = if ret_mty == MirTy::Void {
                None
            } else {
                Some(self.new_local(ret_mty))
            };
            self.emit(MirInst::Call {
                dst,
                callee: sig.mir_name.clone(),
                args: arg_locals,
            });
            dst.map(|d| (d, ret_ty))
        }
    }

    fn lower_thunk_arg(
        &mut self,
        expr: &Expr,
        expected_ret: Option<&Ty>,
    ) -> Option<(LocalId, Ty)> {
        if let ExprKind::Closure { params, body, .. } = &expr.kind {
            if params.is_empty() {
                return self.lower_expr(body);
            }
        }
        let ret_ty = expected_ret.cloned().unwrap_or(Ty::Error);
        self.lower_call(expr, &[], false, ret_ty)
    }

    fn emit_time_now_ns(&mut self) -> LocalId {
        let dst = self.new_local(MirTy::I64);
        self.emit(MirInst::RuntimeCall {
            dst: Some(dst),
            symbol: "sci_time_now_ns".into(),
            args: Vec::new(),
            ret_ty: MirTy::I64,
        });
        dst
    }

    fn emit_time_elapsed_secs(&mut self, t0_ns: LocalId) -> LocalId {
        let t1_ns = self.emit_time_now_ns();
        let diff = self.new_local(MirTy::I64);
        self.emit(MirInst::Binary {
            dst: diff,
            op: MirBinOp::ISub,
            lhs: t1_ns,
            rhs: t0_ns,
        });
        let zero_i = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt { dst: zero_i, val: 0 });
        let is_pos = self.new_local(MirTy::Bool);
        self.emit(MirInst::Binary {
            dst: is_pos,
            op: MirBinOp::IGt,
            lhs: diff,
            rhs: zero_i,
        });

        let secs = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat {
            dst: secs,
            val: 0.0,
        });

        let pos_bb = self.new_block();
        let join_bb = self.new_block();
        self.terminate(MirTerm::Branch {
            cond: is_pos,
            then_bb: pos_bb,
            else_bb: join_bb,
        });

        self.switch_to(pos_bb);
        let diff_f = self.new_local(MirTy::F64);
        self.emit(MirInst::Unary {
            dst: diff_f,
            op: MirUnaryOp::I2F,
            src: diff,
        });
        let scale = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat {
            dst: scale,
            val: 1e-9,
        });
        let computed = self.new_local(MirTy::F64);
        self.emit(MirInst::Binary {
            dst: computed,
            op: MirBinOp::FMul,
            lhs: diff_f,
            rhs: scale,
        });
        self.emit(MirInst::Copy {
            dst: secs,
            src: computed,
        });
        self.terminate(MirTerm::Jump(join_bb));

        self.switch_to(join_bb);
        secs
    }

    fn emit_time_duration_struct(&mut self, secs: LocalId) -> LocalId {
        let len_loc = self.new_local(MirTy::I64);
        self.emit(MirInst::ConstInt {
            dst: len_loc,
            val: 1,
        });
        let ptr = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(ptr),
            symbol: "sci_tuple_new".into(),
            args: vec![len_loc],
            ret_ty: MirTy::Ptr,
        });
        self.emit_tuple_set(ptr, 0, secs, MirTy::F64);
        ptr
    }

    fn try_lower_std_time_call(
        &mut self,
        sig: &LoweredFnSig,
        args: &[CallArg],
        override_ret: Option<&Ty>,
    ) -> Option<Option<(LocalId, Ty)>> {
        let find_arg = |name: &str, pos: usize| -> Option<&Expr> {
            args.iter()
                .find(|a| a.name.as_deref() == Some(name))
                .map(|a| &a.value)
                .or_else(|| args.get(pos).filter(|a| a.name.is_none()).map(|a| &a.value))
        };

        match sig.mir_name.as_str() {
            "__pkg_time__measure" => {
                let f_expr = find_arg("f", 0)?;
                let expected_val_ty = match override_ret {
                    Some(Ty::Tuple(ts)) => ts.first(),
                    _ => None,
                };
                let t0 = self.emit_time_now_ns();
                let val_opt = self.lower_thunk_arg(f_expr, expected_val_ty);
                let secs = self.emit_time_elapsed_secs(t0);
                let dur_ptr = self.emit_time_duration_struct(secs);

                let len_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: len_loc,
                    val: 2,
                });
                let tup_ptr = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(tup_ptr),
                    symbol: "sci_tuple_new".into(),
                    args: vec![len_loc],
                    ret_ty: MirTy::Ptr,
                });
                let val_ty = if let Some((val_loc, vty)) = val_opt {
                    let mty = self.locals[val_loc.0 as usize];
                    self.emit_tuple_set(tup_ptr, 0, val_loc, mty);
                    vty
                } else {
                    let z = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: z, val: 0 });
                    self.emit_tuple_set(tup_ptr, 0, z, MirTy::I64);
                    Ty::Unit
                };
                self.emit_tuple_set(tup_ptr, 1, dur_ptr, MirTy::Ptr);

                let ret_ty = override_ret
                    .cloned()
                    .filter(|t| *t != Ty::Error)
                    .unwrap_or_else(|| Ty::Tuple(vec![val_ty, Ty::Struct("Duration".into())]));
                Some(Some((tup_ptr, ret_ty)))
            }
            "__pkg_time__timed" => {
                let label_expr = find_arg("label", 0)?;
                let f_expr = find_arg("f", 1)?;
                let (label_loc, _) = self.lower_expr(label_expr)?;
                let t0 = self.emit_time_now_ns();
                let val_opt = self.lower_thunk_arg(f_expr, override_ret);
                let secs = self.emit_time_elapsed_secs(t0);
                let fmt_ptr = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(fmt_ptr),
                    symbol: "sci_time_format_duration".into(),
                    args: vec![secs],
                    ret_ty: MirTy::Ptr,
                });
                let sep = self.emit_str_lit(": ");
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_sci_str".into(),
                    args: vec![label_loc],
                    ret_ty: MirTy::Void,
                });
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_sci_str".into(),
                    args: vec![sep],
                    ret_ty: MirTy::Void,
                });
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_sci_str".into(),
                    args: vec![fmt_ptr],
                    ret_ty: MirTy::Void,
                });
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_newline".into(),
                    args: Vec::new(),
                    ret_ty: MirTy::Void,
                });
                Some(val_opt)
            }
            "__pkg_time__bench" => {
                let f_expr = find_arg("f", 0)?;
                let runs_loc = if let Some(re) = find_arg("runs", 1) {
                    self.lower_expr(re)?.0
                } else {
                    let c = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: c, val: 10 });
                    c
                };
                let warmup_loc = if let Some(we) = find_arg("warmup", 2) {
                    self.lower_expr(we)?.0
                } else {
                    let c = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: c, val: 1 });
                    c
                };

                // Warmup loop: for w in 0..warmup { f() }
                let zero_i = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: zero_i,
                    val: 0,
                });
                let one_i = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: one_i, val: 1 });
                let w_idx = self.new_local(MirTy::I64);
                self.emit(MirInst::Copy {
                    dst: w_idx,
                    src: zero_i,
                });

                let w_cond_bb = self.new_block();
                let w_body_bb = self.new_block();
                let w_done_bb = self.new_block();
                self.terminate(MirTerm::Jump(w_cond_bb));

                self.switch_to(w_cond_bb);
                let w_lt = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: w_lt,
                    op: MirBinOp::ILt,
                    lhs: w_idx,
                    rhs: warmup_loc,
                });
                self.terminate(MirTerm::Branch {
                    cond: w_lt,
                    then_bb: w_body_bb,
                    else_bb: w_done_bb,
                });

                self.switch_to(w_body_bb);
                let _ = self.lower_thunk_arg(f_expr, None);
                let w_next = self.new_local(MirTy::I64);
                self.emit(MirInst::Binary {
                    dst: w_next,
                    op: MirBinOp::IAdd,
                    lhs: w_idx,
                    rhs: one_i,
                });
                self.emit(MirInst::Copy {
                    dst: w_idx,
                    src: w_next,
                });
                self.terminate(MirTerm::Jump(w_cond_bb));

                // Timed loop: clamp n = max(runs, 0), push each elapsed secs into `samples`
                self.switch_to(w_done_bb);
                let n_runs = self.new_local(MirTy::I64);
                self.emit(MirInst::Copy {
                    dst: n_runs,
                    src: zero_i,
                });
                let runs_pos = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: runs_pos,
                    op: MirBinOp::IGt,
                    lhs: runs_loc,
                    rhs: zero_i,
                });
                let set_n_bb = self.new_block();
                let alloc_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: runs_pos,
                    then_bb: set_n_bb,
                    else_bb: alloc_bb,
                });
                self.switch_to(set_n_bb);
                self.emit(MirInst::Copy {
                    dst: n_runs,
                    src: runs_loc,
                });
                self.terminate(MirTerm::Jump(alloc_bb));

                self.switch_to(alloc_bb);
                let samples = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(samples),
                    symbol: "sci_vec_new".into(),
                    args: vec![zero_i],
                    ret_ty: MirTy::Ptr,
                });
                let r_idx = self.new_local(MirTy::I64);
                self.emit(MirInst::Copy {
                    dst: r_idx,
                    src: zero_i,
                });

                let r_cond_bb = self.new_block();
                let r_body_bb = self.new_block();
                let r_done_bb = self.new_block();
                self.terminate(MirTerm::Jump(r_cond_bb));

                self.switch_to(r_cond_bb);
                let r_lt = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: r_lt,
                    op: MirBinOp::ILt,
                    lhs: r_idx,
                    rhs: n_runs,
                });
                self.terminate(MirTerm::Branch {
                    cond: r_lt,
                    then_bb: r_body_bb,
                    else_bb: r_done_bb,
                });

                self.switch_to(r_body_bb);
                let t0 = self.emit_time_now_ns();
                let _ = self.lower_thunk_arg(f_expr, None);
                let dt_secs = self.emit_time_elapsed_secs(t0);
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_vec_push".into(),
                    args: vec![samples, dt_secs],
                    ret_ty: MirTy::Void,
                });
                let r_next = self.new_local(MirTy::I64);
                self.emit(MirInst::Binary {
                    dst: r_next,
                    op: MirBinOp::IAdd,
                    lhs: r_idx,
                    rhs: one_i,
                });
                self.emit(MirInst::Copy {
                    dst: r_idx,
                    src: r_next,
                });
                self.terminate(MirTerm::Jump(r_cond_bb));

                self.switch_to(r_done_bb);
                let min_loc = self.new_local(MirTy::F64);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(min_loc),
                    symbol: "sci_time_samples_min".into(),
                    args: vec![samples],
                    ret_ty: MirTy::F64,
                });
                let max_loc = self.new_local(MirTy::F64);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(max_loc),
                    symbol: "sci_time_samples_max".into(),
                    args: vec![samples],
                    ret_ty: MirTy::F64,
                });
                let mean_loc = self.new_local(MirTy::F64);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(mean_loc),
                    symbol: "sci_time_samples_mean".into(),
                    args: vec![samples],
                    ret_ty: MirTy::F64,
                });
                let median_loc = self.new_local(MirTy::F64);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(median_loc),
                    symbol: "sci_time_samples_median".into(),
                    args: vec![samples],
                    ret_ty: MirTy::F64,
                });
                let std_loc = self.new_local(MirTy::F64);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(std_loc),
                    symbol: "sci_time_samples_std".into(),
                    args: vec![samples],
                    ret_ty: MirTy::F64,
                });

                let len_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: len_loc,
                    val: 6,
                });
                let bench_ptr = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(bench_ptr),
                    symbol: "sci_tuple_new".into(),
                    args: vec![len_loc],
                    ret_ty: MirTy::Ptr,
                });
                self.emit_tuple_set(bench_ptr, 0, n_runs, MirTy::I64);
                self.emit_tuple_set(bench_ptr, 1, min_loc, MirTy::F64);
                self.emit_tuple_set(bench_ptr, 2, max_loc, MirTy::F64);
                self.emit_tuple_set(bench_ptr, 3, mean_loc, MirTy::F64);
                self.emit_tuple_set(bench_ptr, 4, median_loc, MirTy::F64);
                self.emit_tuple_set(bench_ptr, 5, std_loc, MirTy::F64);
                Some(Some((bench_ptr, Ty::Struct("BenchResult".into()))))
            }
            _ => None,
        }
    }

    fn lower_print_arg(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Str(s) => {
                let id = self.ctx.intern_str(s.clone());
                self.emit(MirInst::PrintStr { str_id: id });
            }
            ExprKind::InterpStr(parts) => {
                for p in parts {
                    match p {
                        InterpPart::Literal(s) => {
                            let id = self.ctx.intern_str(s.clone());
                            self.emit(MirInst::PrintStr { str_id: id });
                        }
                        InterpPart::Expr { expr, format_spec } => {
                            if let Some((val, ty)) = self.lower_expr(expr) {
                                self.emit_print_val(val, &ty, format_spec.as_deref());
                            }
                        }
                    }
                }
            }
            _ => {
                if let Some((val, ty)) = self.lower_expr(expr) {
                    self.emit_print_val(val, &ty, None);
                }
            }
        }
    }

    fn parse_float_fmt_spec(spec: &str) -> (i64, i64) {
        let sci_mode = if spec.ends_with('e') { 1 } else { 0 };
        let prec: i64 = spec
            .trim_start_matches('.')
            .trim_end_matches(&['f', 'e'][..])
            .parse()
            .unwrap_or(4);
        (prec, sci_mode)
    }

    const MAX_PRINT_DEPTH: usize = 16;

    fn emit_print_str(&mut self, s: &str) {
        let id = self.ctx.intern_str(s.to_owned());
        self.emit(MirInst::PrintStr { str_id: id });
    }

    fn emit_str_lit(&mut self, s: &str) -> LocalId {
        let str_id = self.ctx.intern_str(s.to_owned());
        let dst = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCallWithStr {
            dst: Some(dst),
            symbol: "sci_str_new".into(),
            prefix_args: vec![],
            str_id,
            ret_ty: MirTy::Ptr,
        });
        dst
    }

    fn emit_str_concat(&mut self, a: LocalId, b: LocalId) -> LocalId {
        let dst = self.new_local(MirTy::Ptr);
        self.emit(MirInst::RuntimeCall {
            dst: Some(dst),
            symbol: "sci_str_concat".into(),
            args: vec![a, b],
            ret_ty: MirTy::Ptr,
        });
        dst
    }

    fn load_tuple_slot(&mut self, ptr: LocalId, idx: usize, slot_ty: &Ty) -> LocalId {
        let mty = self.ctx.mir_ty_of(slot_ty);
        if mty == MirTy::Void {
            let iloc = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt {
                dst: iloc,
                val: idx as i64,
            });
            return iloc;
        }
        self.emit_tuple_get(ptr, idx as u32, mty)
    }

    fn load_extern_getter(
        &mut self,
        handle_ptr: LocalId,
        handle_ty: &Ty,
        sym: &str,
        field_ty: &Ty,
    ) -> LocalId {
        let raw_obj = if self.ctx.extern_drop_sym(handle_ty).is_some() {
            self.emit_extern_unwrap(handle_ptr, false)
        } else {
            handle_ptr
        };
        if let Some(ret_drop) = self.ctx.extern_drop_sym(field_ty) {
            let raw_dst = self.new_local(MirTy::RawPtr);
            self.emit(MirInst::RuntimeCall {
                dst: Some(raw_dst),
                symbol: sym.to_owned(),
                args: vec![raw_obj],
                ret_ty: MirTy::RawPtr,
            });
            return self.emit_extern_wrap(raw_dst, &ret_drop);
        }
        let ret_mty = self.ctx.mir_ty_of(field_ty);
        let dst = self.new_local(ret_mty);
        self.emit(MirInst::RuntimeCall {
            dst: Some(dst),
            symbol: sym.to_owned(),
            args: vec![raw_obj],
            ret_ty: ret_mty,
        });
        dst
    }

    fn lookup_to_str_method(&self, type_name: &str) -> Option<String> {
        let sig = self
            .ctx
            .method_fns
            .get(&(type_name.to_owned(), "to_str".to_owned()))?;
        if !sig.is_static
            && sig.param_tys.is_empty()
            && sig.ret_ty == Ty::Str
            && sig.mir_name != self.name
        {
            Some(sig.mir_name.clone())
        } else {
            None
        }
    }

    fn lower_val_to_str(&mut self, val: LocalId, ty: &Ty, fmt_spec: Option<&str>) -> LocalId {
        self.lower_val_to_str_inner(val, ty, fmt_spec, false, 0)
    }

    fn lower_val_to_str_inner(
        &mut self,
        val: LocalId,
        ty: &Ty,
        fmt_spec: Option<&str>,
        in_container: bool,
        depth: usize,
    ) -> LocalId {
        let mty = self.locals[val.0 as usize];
        match ty {
            Ty::Str => {
                if in_container {
                    let q1 = self.emit_str_lit("\"");
                    let mid = self.emit_str_concat(q1, val);
                    let q2 = self.emit_str_lit("\"");
                    self.emit_str_concat(mid, q2)
                } else {
                    val
                }
            }
            Ty::Int => {
                if let Some(spec) = fmt_spec {
                    let fval = self.ensure_f64(val, ty);
                    let (prec, sci_mode) = Self::parse_float_fmt_spec(spec);
                    let pl = self.new_local(MirTy::I64);
                    let sl = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: pl, val: prec });
                    self.emit(MirInst::ConstInt {
                        dst: sl,
                        val: sci_mode,
                    });
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_from_f64_fmt".into(),
                        args: vec![fval, pl, sl],
                        ret_ty: MirTy::Ptr,
                    });
                    dst
                } else {
                    let ival = if mty == MirTy::F64 {
                        let d = self.new_local(MirTy::I64);
                        self.emit(MirInst::Unary {
                            dst: d,
                            op: MirUnaryOp::F2I,
                            src: val,
                        });
                        d
                    } else {
                        val
                    };
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_from_i64".into(),
                        args: vec![ival],
                        ret_ty: MirTy::Ptr,
                    });
                    dst
                }
            }
            Ty::Float(_) | Ty::DimFloat(_) => {
                let fval = self.ensure_f64(val, ty);
                if let Some(spec) = fmt_spec {
                    let (prec, sci_mode) = Self::parse_float_fmt_spec(spec);
                    let pl = self.new_local(MirTy::I64);
                    let sl = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: pl, val: prec });
                    self.emit(MirInst::ConstInt {
                        dst: sl,
                        val: sci_mode,
                    });
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_from_f64_fmt".into(),
                        args: vec![fval, pl, sl],
                        ret_ty: MirTy::Ptr,
                    });
                    dst
                } else {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_from_f64".into(),
                        args: vec![fval],
                        ret_ty: MirTy::Ptr,
                    });
                    dst
                }
            }
            Ty::Bool => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_str_from_bool".into(),
                    args: vec![val],
                    ret_ty: MirTy::Ptr,
                });
                dst
            }
            Ty::Vec(elem, _) => {
                let sym = if **elem == Ty::Str {
                    "sci_str_from_str_vec"
                } else if self.ctx.is_obj_vec(ty) {
                    "sci_str_from_obj_vec"
                } else {
                    "sci_str_from_vec"
                };
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: sym.into(),
                    args: vec![val],
                    ret_ty: MirTy::Ptr,
                });
                dst
            }
            Ty::Mat(_, _, _) => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_str_from_mat".into(),
                    args: vec![val],
                    ret_ty: MirTy::Ptr,
                });
                dst
            }
            Ty::Unit => self.emit_str_lit("()"),
            Ty::Option(inner) => {
                let tag = self.emit_tuple_get(val, 0, MirTy::I64);
                let one = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: one, val: 1 });
                let is_some = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: is_some,
                    op: MirBinOp::IEq,
                    lhs: tag,
                    rhs: one,
                });
                let res = self.new_local(MirTy::Ptr);
                let some_bb = self.new_block();
                let none_bb = self.new_block();
                let done_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: is_some,
                    then_bb: some_bb,
                    else_bb: none_bb,
                });
                self.switch_to(none_bb);
                let ns = self.emit_str_lit("None");
                self.emit(MirInst::Copy { dst: res, src: ns });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(some_bb);
                let pre = self.emit_str_lit("Some(");
                let payload = self.load_tuple_slot(val, 1, inner);
                let ps = self.lower_val_to_str_inner(payload, inner, fmt_spec, true, depth + 1);
                let mid = self.emit_str_concat(pre, ps);
                let suf = self.emit_str_lit(")");
                let full = self.emit_str_concat(mid, suf);
                self.emit(MirInst::Copy { dst: res, src: full });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(done_bb);
                res
            }
            Ty::Result(ok, err) => {
                let tag = self.emit_tuple_get(val, 0, MirTy::I64);
                let one = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: one, val: 1 });
                let is_ok = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: is_ok,
                    op: MirBinOp::IEq,
                    lhs: tag,
                    rhs: one,
                });
                let res = self.new_local(MirTy::Ptr);
                let ok_bb = self.new_block();
                let err_bb = self.new_block();
                let done_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: is_ok,
                    then_bb: ok_bb,
                    else_bb: err_bb,
                });
                self.switch_to(ok_bb);
                let pre = self.emit_str_lit("Ok(");
                let payload = self.load_tuple_slot(val, 1, ok);
                let ps = self.lower_val_to_str_inner(payload, ok, fmt_spec, true, depth + 1);
                let mid = self.emit_str_concat(pre, ps);
                let suf = self.emit_str_lit(")");
                let full = self.emit_str_concat(mid, suf);
                self.emit(MirInst::Copy { dst: res, src: full });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(err_bb);
                let pre2 = self.emit_str_lit("Err(");
                let epayload = self.load_tuple_slot(val, 1, err);
                let es = self.lower_val_to_str_inner(epayload, err, fmt_spec, true, depth + 1);
                let mid2 = self.emit_str_concat(pre2, es);
                let suf2 = self.emit_str_lit(")");
                let full2 = self.emit_str_concat(mid2, suf2);
                self.emit(MirInst::Copy { dst: res, src: full2 });
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(done_bb);
                res
            }
            Ty::Struct(sname) => {
                if let Some(callee) = self.lookup_to_str_method(sname) {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::Call {
                        dst: Some(dst),
                        callee,
                        args: vec![val],
                    });
                    return dst;
                }
                if depth >= Self::MAX_PRINT_DEPTH {
                    return self.emit_str_lit(&format!("{sname} {{ ... }}"));
                }
                let fields: Vec<(String, Ty)> = self
                    .ctx
                    .checked
                    .structs
                    .get(sname)
                    .map(|info| {
                        info.fields
                            .iter()
                            .map(|(k, t)| (k.clone(), t.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                if fields.is_empty() {
                    return self.emit_str_lit(&format!("{sname} {{}}"));
                }
                let mut acc = self.emit_str_lit(&format!("{sname} {{ "));
                for (idx, (fname, fty)) in fields.iter().enumerate() {
                    let prefix = if idx == 0 {
                        format!("{fname}: ")
                    } else {
                        format!(", {fname}: ")
                    };
                    let p_loc = self.emit_str_lit(&prefix);
                    acc = self.emit_str_concat(acc, p_loc);
                    let fval = self.load_tuple_slot(val, idx, fty);
                    let fstr = self.lower_val_to_str_inner(fval, fty, None, true, depth + 1);
                    acc = self.emit_str_concat(acc, fstr);
                }
                let close = self.emit_str_lit(" }");
                self.emit_str_concat(acc, close)
            }
            Ty::Tuple(elems) => {
                if elems.is_empty() {
                    return self.emit_str_lit("()");
                }
                if depth >= Self::MAX_PRINT_DEPTH {
                    return self.emit_str_lit("(...)");
                }
                let mut acc = self.emit_str_lit("(");
                for (idx, ety) in elems.iter().enumerate() {
                    if idx > 0 {
                        let sep = self.emit_str_lit(", ");
                        acc = self.emit_str_concat(acc, sep);
                    }
                    let eval = self.load_tuple_slot(val, idx, ety);
                    let estr = self.lower_val_to_str_inner(eval, ety, None, true, depth + 1);
                    acc = self.emit_str_concat(acc, estr);
                }
                let close = self.emit_str_lit(if elems.len() == 1 { ",)" } else { ")" });
                self.emit_str_concat(acc, close)
            }
            Ty::Handle(hname) => {
                if let Some(callee) = self.lookup_to_str_method(hname) {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::Call {
                        dst: Some(dst),
                        callee,
                        args: vec![val],
                    });
                    return dst;
                }
                if depth >= Self::MAX_PRINT_DEPTH {
                    return self.emit_str_lit(&format!("<{hname}>"));
                }
                let getters: Vec<(String, String, Ty)> = self
                    .ctx
                    .checked
                    .extern_types
                    .get(hname)
                    .map(|info| {
                        info.fields
                            .iter()
                            .filter_map(|(k, f)| {
                                f.getter_sym
                                    .as_ref()
                                    .map(|sym| (k.clone(), sym.clone(), f.ty.clone()))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if getters.is_empty() {
                    return self.emit_str_lit(&format!("<{hname}>"));
                }
                let mut acc = self.emit_str_lit(&format!("<{hname} {{ "));
                for (idx, (fname, sym, fty)) in getters.iter().enumerate() {
                    let prefix = if idx == 0 {
                        format!("{fname}: ")
                    } else {
                        format!(", {fname}: ")
                    };
                    let p_loc = self.emit_str_lit(&prefix);
                    acc = self.emit_str_concat(acc, p_loc);
                    let fval = self.load_extern_getter(val, ty, sym, fty);
                    let fstr = self.lower_val_to_str_inner(fval, fty, None, true, depth + 1);
                    acc = self.emit_str_concat(acc, fstr);
                }
                let close = self.emit_str_lit(" }>");
                self.emit_str_concat(acc, close)
            }
            Ty::Fn { .. } => self.emit_str_lit("<fn>"),
            Ty::Enum(ename) => self.emit_str_lit(&format!("<{ename}>")),
            Ty::Complex(_) => self.emit_str_lit("<complex>"),
            Ty::Bytes => self.emit_str_lit("<bytes>"),
            Ty::TypeParam(_) => match mty {
                MirTy::F64 => {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_from_f64".into(),
                        args: vec![val],
                        ret_ty: MirTy::Ptr,
                    });
                    dst
                }
                MirTy::I64 => {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_from_i64".into(),
                        args: vec![val],
                        ret_ty: MirTy::Ptr,
                    });
                    dst
                }
                MirTy::Bool => {
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_str_from_bool".into(),
                        args: vec![val],
                        ret_ty: MirTy::Ptr,
                    });
                    dst
                }
                MirTy::Void => self.emit_str_lit("()"),
                MirTy::Ptr | MirTy::RawPtr => self.emit_str_lit("<value>"),
            },
            Ty::Error | Ty::Never => self.emit_str_lit(""),
        }
    }

    fn emit_print_val(&mut self, val: LocalId, ty: &Ty, fmt_spec: Option<&str>) {
        self.emit_print_val_inner(val, ty, fmt_spec, false, 0);
    }

    fn emit_print_val_inner(
        &mut self,
        val: LocalId,
        ty: &Ty,
        fmt_spec: Option<&str>,
        in_container: bool,
        depth: usize,
    ) {
        let mty = self.locals[val.0 as usize];
        match ty {
            Ty::Str => {
                if in_container {
                    self.emit_print_str("\"");
                }
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_sci_str".into(),
                    args: vec![val],
                    ret_ty: MirTy::Void,
                });
                if in_container {
                    self.emit_print_str("\"");
                }
            }
            Ty::Int => {
                if let Some(spec) = fmt_spec {
                    let fval = self.ensure_f64(val, ty);
                    let (prec, sci_mode) = Self::parse_float_fmt_spec(spec);
                    let pl = self.new_local(MirTy::I64);
                    let sl = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: pl, val: prec });
                    self.emit(MirInst::ConstInt {
                        dst: sl,
                        val: sci_mode,
                    });
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_f64_fmt".into(),
                        args: vec![fval, pl, sl],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    let ival = if mty == MirTy::F64 {
                        let d = self.new_local(MirTy::I64);
                        self.emit(MirInst::Unary {
                            dst: d,
                            op: MirUnaryOp::F2I,
                            src: val,
                        });
                        d
                    } else {
                        val
                    };
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_i64".into(),
                        args: vec![ival],
                        ret_ty: MirTy::Void,
                    });
                }
            }
            Ty::Float(_) | Ty::DimFloat(_) => {
                let fval = self.ensure_f64(val, ty);
                if let Some(spec) = fmt_spec {
                    let (prec, sci_mode) = Self::parse_float_fmt_spec(spec);
                    let pl = self.new_local(MirTy::I64);
                    let sl = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: pl, val: prec });
                    self.emit(MirInst::ConstInt {
                        dst: sl,
                        val: sci_mode,
                    });
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_f64_fmt".into(),
                        args: vec![fval, pl, sl],
                        ret_ty: MirTy::Void,
                    });
                } else {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_f64".into(),
                        args: vec![fval],
                        ret_ty: MirTy::Void,
                    });
                }
            }
            Ty::Bool => {
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_bool".into(),
                    args: vec![val],
                    ret_ty: MirTy::Void,
                });
            }
            Ty::Vec(elem, _) => {
                let sym = if **elem == Ty::Str {
                    "sci_print_str_vec"
                } else if self.ctx.is_obj_vec(ty) {
                    "sci_print_obj_vec"
                } else {
                    "sci_print_vec"
                };
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: sym.into(),
                    args: vec![val],
                    ret_ty: MirTy::Void,
                });
            }
            Ty::Mat(_, _, _) => {
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_mat".into(),
                    args: vec![val],
                    ret_ty: MirTy::Void,
                });
            }
            Ty::Unit => self.emit_print_str("()"),
            Ty::Option(inner) => {
                let tag = self.emit_tuple_get(val, 0, MirTy::I64);
                let one = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: one, val: 1 });
                let is_some = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: is_some,
                    op: MirBinOp::IEq,
                    lhs: tag,
                    rhs: one,
                });
                let some_bb = self.new_block();
                let none_bb = self.new_block();
                let done_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: is_some,
                    then_bb: some_bb,
                    else_bb: none_bb,
                });
                self.switch_to(none_bb);
                self.emit_print_str("None");
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(some_bb);
                self.emit_print_str("Some(");
                let payload = self.load_tuple_slot(val, 1, inner);
                self.emit_print_val_inner(payload, inner, fmt_spec, true, depth + 1);
                self.emit_print_str(")");
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(done_bb);
            }
            Ty::Result(ok, err) => {
                let tag = self.emit_tuple_get(val, 0, MirTy::I64);
                let one = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt { dst: one, val: 1 });
                let is_ok = self.new_local(MirTy::Bool);
                self.emit(MirInst::Binary {
                    dst: is_ok,
                    op: MirBinOp::IEq,
                    lhs: tag,
                    rhs: one,
                });
                let ok_bb = self.new_block();
                let err_bb = self.new_block();
                let done_bb = self.new_block();
                self.terminate(MirTerm::Branch {
                    cond: is_ok,
                    then_bb: ok_bb,
                    else_bb: err_bb,
                });
                self.switch_to(ok_bb);
                self.emit_print_str("Ok(");
                let payload = self.load_tuple_slot(val, 1, ok);
                self.emit_print_val_inner(payload, ok, fmt_spec, true, depth + 1);
                self.emit_print_str(")");
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(err_bb);
                self.emit_print_str("Err(");
                let epayload = self.load_tuple_slot(val, 1, err);
                self.emit_print_val_inner(epayload, err, fmt_spec, true, depth + 1);
                self.emit_print_str(")");
                self.terminate(MirTerm::Jump(done_bb));
                self.switch_to(done_bb);
            }
            Ty::Struct(sname) => {
                if let Some(callee) = self.lookup_to_str_method(sname) {
                    let s_loc = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::Call {
                        dst: Some(s_loc),
                        callee,
                        args: vec![val],
                    });
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_sci_str".into(),
                        args: vec![s_loc],
                        ret_ty: MirTy::Void,
                    });
                    return;
                }
                if depth >= Self::MAX_PRINT_DEPTH {
                    self.emit_print_str(&format!("{sname} {{ ... }}"));
                    return;
                }
                let fields: Vec<(String, Ty)> = self
                    .ctx
                    .checked
                    .structs
                    .get(sname)
                    .map(|info| {
                        info.fields
                            .iter()
                            .map(|(k, t)| (k.clone(), t.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                if fields.is_empty() {
                    self.emit_print_str(&format!("{sname} {{}}"));
                    return;
                }
                self.emit_print_str(&format!("{sname} {{ "));
                for (idx, (fname, fty)) in fields.iter().enumerate() {
                    if idx > 0 {
                        self.emit_print_str(", ");
                    }
                    self.emit_print_str(&format!("{fname}: "));
                    let fval = self.load_tuple_slot(val, idx, fty);
                    self.emit_print_val_inner(fval, fty, None, true, depth + 1);
                }
                self.emit_print_str(" }");
            }
            Ty::Tuple(elems) => {
                if elems.is_empty() {
                    self.emit_print_str("()");
                    return;
                }
                if depth >= Self::MAX_PRINT_DEPTH {
                    self.emit_print_str("(...)");
                    return;
                }
                self.emit_print_str("(");
                for (idx, ety) in elems.iter().enumerate() {
                    if idx > 0 {
                        self.emit_print_str(", ");
                    }
                    let eval = self.load_tuple_slot(val, idx, ety);
                    self.emit_print_val_inner(eval, ety, None, true, depth + 1);
                }
                self.emit_print_str(if elems.len() == 1 { ",)" } else { ")" });
            }
            Ty::Handle(hname) => {
                if let Some(callee) = self.lookup_to_str_method(hname) {
                    let s_loc = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::Call {
                        dst: Some(s_loc),
                        callee,
                        args: vec![val],
                    });
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_sci_str".into(),
                        args: vec![s_loc],
                        ret_ty: MirTy::Void,
                    });
                    return;
                }
                if depth >= Self::MAX_PRINT_DEPTH {
                    self.emit_print_str(&format!("<{hname}>"));
                    return;
                }
                let getters: Vec<(String, String, Ty)> = self
                    .ctx
                    .checked
                    .extern_types
                    .get(hname)
                    .map(|info| {
                        info.fields
                            .iter()
                            .filter_map(|(k, f)| {
                                f.getter_sym
                                    .as_ref()
                                    .map(|sym| (k.clone(), sym.clone(), f.ty.clone()))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if getters.is_empty() {
                    self.emit_print_str(&format!("<{hname}>"));
                    return;
                }
                self.emit_print_str(&format!("<{hname} {{ "));
                for (idx, (fname, sym, fty)) in getters.iter().enumerate() {
                    if idx > 0 {
                        self.emit_print_str(", ");
                    }
                    self.emit_print_str(&format!("{fname}: "));
                    let fval = self.load_extern_getter(val, ty, sym, fty);
                    self.emit_print_val_inner(fval, fty, None, true, depth + 1);
                }
                self.emit_print_str(" }>");
            }
            Ty::Fn { .. } => self.emit_print_str("<fn>"),
            Ty::Enum(ename) => self.emit_print_str(&format!("<{ename}>")),
            Ty::Complex(_) => self.emit_print_str("<complex>"),
            Ty::Bytes => self.emit_print_str("<bytes>"),
            Ty::TypeParam(_) => match mty {
                MirTy::F64 => {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_f64".into(),
                        args: vec![val],
                        ret_ty: MirTy::Void,
                    });
                }
                MirTy::I64 => {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_i64".into(),
                        args: vec![val],
                        ret_ty: MirTy::Void,
                    });
                }
                MirTy::Bool => {
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_print_bool".into(),
                        args: vec![val],
                        ret_ty: MirTy::Void,
                    });
                }
                MirTy::Void => self.emit_print_str("()"),
                MirTy::Ptr | MirTy::RawPtr => self.emit_print_str("<value>"),
            },
            Ty::Error | Ty::Never => {}
        }
    }
}

// ============================================================================
// Compiler-Native Forward-Mode Automatic Differentiation MIR Pass
// ============================================================================

/// Transforms a scalar MIR function `f(x: f64) -> f64` into its exact
/// tangent function `f__jvp(x: f64, dx: f64) -> f64` using dual-number MIR propagation!
///
/// Panics if `orig` cannot be analytically differentiated; prefer
/// [`synthesize_forward_ad_checked`] for fallible compilation.
pub fn synthesize_forward_ad(orig: &MirFunction, jvp_name: &str) -> MirFunction {
    synthesize_forward_ad_checked(orig, jvp_name)
        .unwrap_or_else(|e| panic!("synthesize_forward_ad failed for `{}`: {e}", orig.name))
}

/// Fallible version of [`synthesize_forward_ad`] that returns an error whenever
/// `orig` has an unsupported signature or contains an active operation without
/// an analytical derivative rule.
// ============================================================================
// Deterministic Reference-Counting Insertion MIR Pass
// ============================================================================

fn inst_dst(inst: &MirInst) -> Option<LocalId> {
    match inst {
        MirInst::ConstInt { dst, .. }
        | MirInst::ConstFloat { dst, .. }
        | MirInst::ConstBool { dst, .. }
        | MirInst::ConstNull { dst }
        | MirInst::Copy { dst, .. }
        | MirInst::StopGrad { dst, .. }
        | MirInst::Unary { dst, .. }
        | MirInst::Binary { dst, .. }
        | MirInst::FnAddr { dst, .. }
        | MirInst::ExternFnAddr { dst, .. }
        | MirInst::VecLen { dst, .. }
        | MirInst::VecGet { dst, .. }
        | MirInst::ObjVecLen { dst, .. }
        | MirInst::ObjVecGet { dst, .. }
        | MirInst::MatRows { dst, .. }
        | MirInst::MatCols { dst, .. }
        | MirInst::MatGet { dst, .. }
        | MirInst::TupleGetScalar { dst, .. }
        | MirInst::TupleGetPtr { dst, .. }
        | MirInst::Select { dst, .. } => Some(*dst),
        MirInst::Call { dst, .. }
        | MirInst::RuntimeCall { dst, .. }
        | MirInst::RuntimeCallWithStr { dst, .. } => *dst,
        MirInst::Retain { .. }
        | MirInst::Release { .. }
        | MirInst::PrintStr { .. }
        | MirInst::VecSet { .. }
        | MirInst::MatSet { .. }
        | MirInst::TupleSetScalar { .. }
        | MirInst::CheckEq { .. } => None,
    }
}

fn for_each_use(inst: &MirInst, mut f: impl FnMut(LocalId)) {
    match inst {
        MirInst::Copy { src, .. }
        | MirInst::StopGrad { src, .. }
        | MirInst::Retain { src }
        | MirInst::Release { src }
        | MirInst::Unary { src, .. } => f(*src),
        MirInst::Binary { lhs, rhs, .. } | MirInst::CheckEq { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        MirInst::VecLen { vec, .. } | MirInst::ObjVecLen { vec, .. } => f(*vec),
        MirInst::VecGet { vec, idx, .. } | MirInst::ObjVecGet { vec, idx, .. } => {
            f(*vec);
            f(*idx);
        }
        MirInst::VecSet { vec, idx, val } => {
            f(*vec);
            f(*idx);
            f(*val);
        }
        MirInst::MatRows { mat, .. } | MirInst::MatCols { mat, .. } => f(*mat),
        MirInst::MatGet { mat, row, col, .. } => {
            f(*mat);
            f(*row);
            f(*col);
        }
        MirInst::MatSet { mat, row, col, val } => {
            f(*mat);
            f(*row);
            f(*col);
            f(*val);
        }
        MirInst::TupleGetScalar { tup, .. } | MirInst::TupleGetPtr { tup, .. } => f(*tup),
        MirInst::TupleSetScalar { tup, val, .. } => {
            f(*tup);
            f(*val);
        }
        MirInst::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            f(*cond);
            f(*then_val);
            f(*else_val);
        }
        MirInst::Call { args, .. } | MirInst::RuntimeCall { args, .. } => {
            for &a in args {
                f(a);
            }
        }
        MirInst::RuntimeCallWithStr { prefix_args, .. } => {
            for &a in prefix_args {
                f(a);
            }
        }
        MirInst::ConstInt { .. }
        | MirInst::ConstFloat { .. }
        | MirInst::ConstBool { .. }
        | MirInst::ConstNull { .. }
        | MirInst::PrintStr { .. }
        | MirInst::FnAddr { .. }
        | MirInst::ExternFnAddr { .. } => {}
    }
}

fn compute_loop_blocks(blocks: &[MirBlock]) -> Vec<bool> {
    let n = blocks.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, blk) in blocks.iter().enumerate() {
        match blk.term {
            MirTerm::Jump(t) => succs[i].push(t.0 as usize),
            MirTerm::Branch {
                then_bb, else_bb, ..
            } => {
                succs[i].push(then_bb.0 as usize);
                succs[i].push(else_bb.0 as usize);
            }
            MirTerm::Return(_) => {}
        }
    }
    let mut in_loop = vec![false; n];
    for start in 0..n {
        let mut visited = vec![false; n];
        let mut stack = succs[start].clone();
        while let Some(cur) = stack.pop() {
            if cur == start {
                in_loop[start] = true;
                break;
            }
            if cur < n && !visited[cur] {
                visited[cur] = true;
                stack.extend_from_slice(&succs[cur]);
            }
        }
    }
    in_loop
}

/// Inserts deterministic `MirInst::Retain` and `MirInst::Release` operations across a `MirFunction`.
///
/// Ownership convention ("+0 borrow / +1 owned"):
/// - Non-reassigned `MirTy::Ptr` parameters are borrowed (+0): zero retain on entry, zero release on exit.
/// - Reassigned `MirTy::Ptr` parameters are retained once on entry and then managed like owned locals.
/// - All non-parameter `MirTy::Ptr` locals start null and always hold an owned (+1) reference or null.
/// - All calls returning `MirTy::Ptr` return an owned (+1) reference.
/// - Single-block dead temporaries in `Copy { dst, src }` are moved with zero retain traffic.
pub fn insert_rc_pass(func: &mut MirFunction) {
    if !func.locals.iter().any(|t| t.is_rc()) {
        return;
    }

    let param_set: HashSet<LocalId> = func.params.iter().map(|&(l, _)| l).collect();
    let mut written_locals: HashSet<LocalId> = HashSet::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            if let Some(d) = inst_dst(inst) {
                written_locals.insert(d);
            }
        }
    }

    let mut reassigned_rc_params: Vec<LocalId> = Vec::new();
    let mut owned_locals: Vec<LocalId> = Vec::new();
    let mut owned_set: HashSet<LocalId> = HashSet::new();
    for (idx, &ty) in func.locals.iter().enumerate() {
        if !ty.is_rc() {
            continue;
        }
        let lid = LocalId(idx as u32);
        if param_set.contains(&lid) {
            if written_locals.contains(&lid) {
                reassigned_rc_params.push(lid);
                owned_locals.push(lid);
                owned_set.insert(lid);
            }
        } else {
            owned_locals.push(lid);
            owned_set.insert(lid);
        }
    }

    let in_loop = compute_loop_blocks(&func.blocks);
    let mut def_count: Vec<usize> = vec![0; func.locals.len()];
    let mut def_in_loop: Vec<bool> = vec![false; func.locals.len()];
    let mut use_sites: Vec<Vec<(usize, usize)>> = vec![Vec::new(); func.locals.len()];
    for (b_idx, blk) in func.blocks.iter().enumerate() {
        for (i_idx, inst) in blk.insts.iter().enumerate() {
            if let Some(d) = inst_dst(inst) {
                def_count[d.0 as usize] += 1;
                if in_loop[b_idx] {
                    def_in_loop[d.0 as usize] = true;
                }
            }
            for_each_use(inst, |u| {
                use_sites[u.0 as usize].push((b_idx, i_idx));
            });
        }
        match &blk.term {
            MirTerm::Return(Some(rv)) => use_sites[rv.0 as usize].push((b_idx, usize::MAX)),
            MirTerm::Branch { cond, .. } => use_sites[cond.0 as usize].push((b_idx, usize::MAX)),
            _ => {}
        }
    }

    let mut single_def_site: Vec<Option<(usize, usize)>> = vec![None; func.locals.len()];
    for (b_idx, blk) in func.blocks.iter().enumerate() {
        for (i_idx, inst) in blk.insts.iter().enumerate() {
            if let Some(d) = inst_dst(inst) {
                if def_count[d.0 as usize] == 1 {
                    single_def_site[d.0 as usize] = Some((b_idx, i_idx));
                }
            }
        }
    }

    let guaranteed_null_before_def = |loc: LocalId| -> bool {
        !param_set.contains(&loc)
            && def_count[loc.0 as usize] <= 1
            && !def_in_loop[loc.0 as usize]
    };

    let can_move_at = |src: LocalId, dst: LocalId, b_idx: usize, i_idx: usize| -> bool {
        if src == dst || !owned_set.contains(&src) {
            return false;
        }
        let Some((def_b, def_i)) = single_def_site[src.0 as usize] else {
            return false;
        };
        if def_b != b_idx || def_i >= i_idx {
            return false;
        }
        use_sites[src.0 as usize]
            .iter()
            .all(|&(ub, ui)| ub == b_idx && ui > def_i && ui <= i_idx)
    };

    let mut extra_locals: Vec<MirTy> = Vec::new();
    let base_local_len = func.locals.len();

    for (b_idx, blk) in func.blocks.iter_mut().enumerate() {
        let mut new_insts = Vec::with_capacity(blk.insts.len() + 8);

        if b_idx == 0 {
            for &p in &reassigned_rc_params {
                new_insts.push(MirInst::Retain { src: p });
            }
        }

        for (i_idx, inst) in blk.insts.drain(..).enumerate() {
            match inst {
                MirInst::ConstNull { dst } if owned_set.contains(&dst) => {
                    if !guaranteed_null_before_def(dst) {
                        new_insts.push(MirInst::Release { src: dst });
                    }
                    new_insts.push(MirInst::ConstNull { dst });
                }
                MirInst::Copy { dst, src } | MirInst::StopGrad { dst, src }
                    if owned_set.contains(&dst) =>
                {
                    if can_move_at(src, dst, b_idx, i_idx) {
                        if !guaranteed_null_before_def(dst) {
                            new_insts.push(MirInst::Release { src: dst });
                        }
                        new_insts.push(MirInst::Copy { dst, src });
                        new_insts.push(MirInst::ConstNull { dst: src });
                    } else {
                        // Retain before Release so self-assignment (`v = v`) is always safe.
                        new_insts.push(MirInst::Retain { src });
                        if !guaranteed_null_before_def(dst) {
                            new_insts.push(MirInst::Release { src: dst });
                        }
                        new_insts.push(MirInst::Copy { dst, src });
                    }
                }
                MirInst::Call {
                    dst: Some(dst),
                    callee,
                    args,
                } if owned_set.contains(&dst) => {
                    if guaranteed_null_before_def(dst) {
                        new_insts.push(MirInst::Call {
                            dst: Some(dst),
                            callee,
                            args,
                        });
                    } else {
                        let tmp = LocalId((base_local_len + extra_locals.len()) as u32);
                        extra_locals.push(MirTy::Ptr);
                        new_insts.push(MirInst::Call {
                            dst: Some(tmp),
                            callee,
                            args,
                        });
                        new_insts.push(MirInst::Release { src: dst });
                        new_insts.push(MirInst::Copy { dst, src: tmp });
                    }
                }
                MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol,
                    args,
                    ret_ty,
                } if owned_set.contains(&dst) => {
                    if guaranteed_null_before_def(dst) {
                        new_insts.push(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol,
                            args,
                            ret_ty,
                        });
                    } else {
                        let tmp = LocalId((base_local_len + extra_locals.len()) as u32);
                        extra_locals.push(MirTy::Ptr);
                        new_insts.push(MirInst::RuntimeCall {
                            dst: Some(tmp),
                            symbol,
                            args,
                            ret_ty,
                        });
                        new_insts.push(MirInst::Release { src: dst });
                        new_insts.push(MirInst::Copy { dst, src: tmp });
                    }
                }
                MirInst::RuntimeCallWithStr {
                    dst: Some(dst),
                    symbol,
                    prefix_args,
                    str_id,
                    ret_ty,
                } if owned_set.contains(&dst) => {
                    if guaranteed_null_before_def(dst) {
                        new_insts.push(MirInst::RuntimeCallWithStr {
                            dst: Some(dst),
                            symbol,
                            prefix_args,
                            str_id,
                            ret_ty,
                        });
                    } else {
                        let tmp = LocalId((base_local_len + extra_locals.len()) as u32);
                        extra_locals.push(MirTy::Ptr);
                        new_insts.push(MirInst::RuntimeCallWithStr {
                            dst: Some(tmp),
                            symbol,
                            prefix_args,
                            str_id,
                            ret_ty,
                        });
                        new_insts.push(MirInst::Release { src: dst });
                        new_insts.push(MirInst::Copy { dst, src: tmp });
                    }
                }
                MirInst::TupleGetPtr { dst, tup, idx } if owned_set.contains(&dst) => {
                    if guaranteed_null_before_def(dst) {
                        new_insts.push(MirInst::TupleGetPtr { dst, tup, idx });
                    } else {
                        let tmp = LocalId((base_local_len + extra_locals.len()) as u32);
                        extra_locals.push(MirTy::Ptr);
                        new_insts.push(MirInst::TupleGetPtr { dst: tmp, tup, idx });
                        new_insts.push(MirInst::Release { src: dst });
                        new_insts.push(MirInst::Copy { dst, src: tmp });
                    }
                }
                MirInst::ObjVecGet {
                    dst,
                    vec,
                    idx,
                    is_rc,
                } if owned_set.contains(&dst) => {
                    if guaranteed_null_before_def(dst) {
                        new_insts.push(MirInst::ObjVecGet {
                            dst,
                            vec,
                            idx,
                            is_rc,
                        });
                    } else {
                        let tmp = LocalId((base_local_len + extra_locals.len()) as u32);
                        extra_locals.push(MirTy::Ptr);
                        new_insts.push(MirInst::ObjVecGet {
                            dst: tmp,
                            vec,
                            idx,
                            is_rc,
                        });
                        new_insts.push(MirInst::Release { src: dst });
                        new_insts.push(MirInst::Copy { dst, src: tmp });
                    }
                }
                MirInst::Select {
                    dst,
                    cond,
                    then_val,
                    else_val,
                } if owned_set.contains(&dst) => {
                    let tmp = LocalId((base_local_len + extra_locals.len()) as u32);
                    extra_locals.push(MirTy::Ptr);
                    new_insts.push(MirInst::Select {
                        dst: tmp,
                        cond,
                        then_val,
                        else_val,
                    });
                    new_insts.push(MirInst::Retain { src: tmp });
                    if !guaranteed_null_before_def(dst) {
                        new_insts.push(MirInst::Release { src: dst });
                    }
                    new_insts.push(MirInst::Copy { dst, src: tmp });
                }
                other => new_insts.push(other),
            }
        }

        if let MirTerm::Return(opt_rv) = &blk.term {
            let ret_rc = opt_rv.filter(|rv| func.locals[rv.0 as usize].is_rc());
            if let Some(rv) = ret_rc {
                if !owned_set.contains(&rv) {
                    // Returning a borrowed parameter: retain so the caller receives +1 owned.
                    new_insts.push(MirInst::Retain { src: rv });
                }
            }
            for &loc in &owned_locals {
                if Some(loc) == ret_rc {
                    continue;
                }
                new_insts.push(MirInst::Release { src: loc });
            }
        }

        blk.insts = new_insts;
    }

    func.locals.extend(extra_locals);
}
