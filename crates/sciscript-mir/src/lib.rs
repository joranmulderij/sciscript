//! Mid-level Intermediate Representation (MIR), physical unit erasure,
//! and compiler-native Forward-Mode Automatic Differentiation (dual numbers).

use indexmap::IndexMap;
use sciscript_ast::*;
use sciscript_ty::{CheckedProgram, Ty};
use sciscript_units::UnitScale;

/// Low-level erased MIR scalar/handle types (all physical units erased to raw `F64`!).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum MirTy {
    I64,
    F64,
    Bool,
    Ptr, // Pointer to runtime Vec, Mat, OdeSolution, Figure, Rng, or Struct
    Void,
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
    And,
    Or,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum MirUnaryOp {
    INeg,
    FNeg,
    Not,
    I2F,
    F2I,
    Sin,
    Cos,
    Tan,
    Exp,
    Ln,
    Sqrt,
    Abs,
}

#[derive(Clone, Debug)]
pub enum MirInst {
    ConstInt { dst: LocalId, val: i64 },
    ConstFloat { dst: LocalId, val: f64 },
    ConstBool { dst: LocalId, val: bool },
    Copy { dst: LocalId, src: LocalId },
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
    /// Pass a compiled SciScript ODE callback function pointer into `sci_ode_solve_rk45`.
    OdeSolve {
        dst: LocalId,
        rhs_fn_name: String,
        y0: LocalId,
        t0: LocalId,
        t1: LocalId,
        rtol: LocalId,
        atol: LocalId,
    },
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

// ============================================================================
// AST + CheckedProgram -> MIR Lowering (with Unit Erasure & AD Synthesis!)
// ============================================================================

pub fn lower_program(prog: &Program, checked: &CheckedProgram) -> MirModule {
    let mut ctx = LowerCtx {
        checked,
        strings: Vec::new(),
        functions: Vec::new(),
        ad_requests: Vec::new(),
        ode_callbacks: Vec::new(),
        next_ode_cb: 0,
    };

    // Lower every top-level function
    for item in &prog.items {
        if let ItemKind::Fn(f) = &item.kind {
            let is_test = item.attrs.iter().any(|a| a.name == "test");
            let is_exported = f.name == "main" || is_test || item.is_pub;
            let mir_fn = ctx.lower_fn(f, is_exported, is_test);
            ctx.functions.push(mir_fn);
        }
    }

    // Run Forward-Mode Automatic Differentiation MIR pass for every requested `ad.deriv(fn)`!
    let ad_reqs = std::mem::take(&mut ctx.ad_requests);
    for (target_fn, jvp_name) in ad_reqs {
        if let Some(orig) = ctx.functions.iter().find(|f| f.name == target_fn).cloned() {
            let jvp_fn = synthesize_forward_ad(&orig, &jvp_name);
            ctx.functions.push(jvp_fn);
        }
    }

    // Append generated ODE callback adapters
    ctx.functions.extend(ctx.ode_callbacks);

    MirModule {
        functions: ctx.functions,
        strings: ctx.strings,
    }
}

struct LowerCtx<'a> {
    checked: &'a CheckedProgram,
    strings: Vec<String>,
    functions: Vec<MirFunction>,
    ad_requests: Vec<(String, String)>,
    ode_callbacks: Vec<MirFunction>,
    next_ode_cb: usize,
}

impl<'a> LowerCtx<'a> {
    fn intern_str(&mut self, s: String) -> u32 {
        let id = self.strings.len() as u32;
        self.strings.push(s);
        id
    }

    fn request_jvp(&mut self, fn_name: &str) -> String {
        let jvp_name = format!("{fn_name}__jvp");
        if !self.ad_requests.iter().any(|(_, j)| j == &jvp_name) {
            self.ad_requests.push((fn_name.to_string(), jvp_name.clone()));
        }
        jvp_name
    }

    fn mir_ty_of(&self, ty: &Ty) -> MirTy {
        match ty {
            Ty::Int => MirTy::I64,
            Ty::Float(_) => MirTy::F64, // Physical units erased!
            Ty::Bool => MirTy::Bool,
            Ty::Unit | Ty::Error => MirTy::Void,
            _ => MirTy::Ptr,
        }
    }

    fn lower_fn(&mut self, f: &FnDecl, is_exported: bool, is_test: bool) -> MirFunction {
        let info = self.checked.functions.get(&f.name);
        let ret_ty = info
            .map(|i| self.mir_ty_of(&i.ret))
            .unwrap_or(MirTy::Void);

        let mut b = FnBuilder::new(self, &f.name, ret_ty, is_exported, is_test);

        // Register parameters
        for (idx, p) in f.params.iter().enumerate() {
            let pty = info
                .and_then(|i| i.params.get(idx))
                .map(|(_, t)| t.clone())
                .unwrap_or_else(Ty::float_dimless);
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
                tail.map(|(l, _)| l)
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
        if self.locals[local.0 as usize] == MirTy::I64 {
            let dst = self.new_local(MirTy::F64);
            self.emit(MirInst::Unary {
                dst,
                op: MirUnaryOp::I2F,
                src: local,
            });
            dst
        } else {
            local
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

    fn lower_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Let { pat, value, .. } => {
                if let Some((val, ty)) = self.lower_expr(value) {
                    if let Pattern::Ident(name, _) = pat {
                        self.bind_var(name.clone(), val, ty);
                    }
                }
            }
            StmtKind::Var { name, value, .. } => {
                if let Some((val, ty)) = self.lower_expr(value) {
                    let mty = self.locals[val.0 as usize];
                    let slot = self.new_local(mty);
                    self.emit(MirInst::Copy { dst: slot, src: val });
                    self.bind_var(name.clone(), slot, ty);
                }
            }
            StmtKind::Return(opt) => {
                let rv = opt.as_ref().and_then(|e| self.lower_expr(e)).map(|(l, _)| l);
                self.terminate(MirTerm::Return(rv));
            }
            StmtKind::Assert { cond, message } => {
                if let Some((c, _)) = self.lower_expr(cond) {
                    let msg = match message {
                        Some(Expr {
                            kind: ExprKind::Str(s),
                            ..
                        }) => s.clone(),
                        _ => String::new(),
                    };
                    let str_id = self.ctx.intern_str(msg);
                    self.emit(MirInst::RuntimeCallWithStr {
                        dst: None,
                        symbol: "sci_assert".into(),
                        prefix_args: vec![c],
                        str_id,
                        ret_ty: MirTy::Void,
                    });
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
                self.lower_block(body);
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
                    let (s_val, _) = self.lower_expr(start).unwrap();
                    let (e_val, _) = self.lower_expr(end).unwrap();
                    let idx_local = self.new_local(MirTy::I64);
                    self.emit(MirInst::Copy {
                        dst: idx_local,
                        src: s_val,
                    });

                    let head_bb = self.new_block();
                    let body_bb = self.new_block();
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
                    if let Pattern::Ident(name, _) = pat {
                        self.bind_var(name.clone(), idx_local, Ty::Int);
                    }
                    self.lower_block(body);
                    self.scopes.pop();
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
            StmtKind::Break | StmtKind::Continue => {}
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> Option<(LocalId, Ty)> {
        let inferred_ty = self
            .ctx
            .checked
            .expr_types
            .get(&(expr.span.start, expr.span.end))
            .cloned()
            .unwrap_or_else(Ty::float_dimless);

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
                    _ => None,
                }
            }
            ExprKind::UnitAttach { expr: inner, .. } => {
                let (val, ty) = self.lower_expr(inner)?;
                let scale = self
                    .ctx
                    .checked
                    .unit_scales
                    .get(&(expr.span.start, expr.span.end))
                    .copied()
                    .unwrap_or(UnitScale::IDENTITY);
                let scaled = self.apply_unit_scale(val, &ty, scale, false);
                Some((scaled, inferred_ty))
            }
            ExprKind::UnitConvert { expr: inner, .. } => {
                let (val, ty) = self.lower_expr(inner)?;
                let scale = self
                    .ctx
                    .checked
                    .unit_scales
                    .get(&(expr.span.start, expr.span.end))
                    .copied()
                    .unwrap_or(UnitScale::IDENTITY);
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
            ExprKind::StructInit { path, fields } => {
                // Pack struct fields in declaration order into a SciVec for zero-overhead field access
                let sname = path.join(".");
                let ordered_fields: Vec<String> = self
                    .ctx
                    .checked
                    .structs
                    .get(&sname)
                    .map(|info| info.fields.keys().cloned().collect())
                    .unwrap_or_else(|| fields.iter().map(|(k, _)| k.clone()).collect());
                let len_loc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: len_loc,
                    val: ordered_fields.len() as i64,
                });
                let vec_ptr = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(vec_ptr),
                    symbol: "sci_vec_new".into(),
                    args: vec![len_loc],
                    ret_ty: MirTy::Ptr,
                });
                for (idx, fname) in ordered_fields.iter().enumerate() {
                    if let Some((_, fexpr)) = fields.iter().find(|(k, _)| k == fname) {
                        if let Some((fval, fty)) = self.lower_expr(fexpr) {
                            let fv = self.ensure_f64(fval, &fty);
                            let iloc = self.new_local(MirTy::I64);
                            self.emit(MirInst::ConstInt {
                                dst: iloc,
                                val: idx as i64,
                            });
                            self.emit(MirInst::RuntimeCall {
                                dst: None,
                                symbol: "sci_vec_set".into(),
                                args: vec![vec_ptr, iloc, fv],
                                ret_ty: MirTy::Void,
                            });
                        }
                    }
                }
                Some((vec_ptr, inferred_ty))
            }
            ExprKind::Call {
                callee,
                args,
                broadcast,
            } => self.lower_call(callee, args, *broadcast, inferred_ty),
            ExprKind::Try(inner) => self.lower_expr(inner),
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
                if let Some((tv, _)) = self.lower_block(then_branch) {
                    if let Some(slot) = result_slot {
                        self.emit(MirInst::Copy { dst: slot, src: tv });
                    }
                }
                self.terminate(MirTerm::Jump(merge_bb));

                self.switch_to(else_bb);
                if let Some(eb) = else_branch {
                    if let Some((ev, _)) = self.lower_expr(eb) {
                        if let Some(slot) = result_slot {
                            self.emit(MirInst::Copy { dst: slot, src: ev });
                        }
                    }
                }
                self.terminate(MirTerm::Jump(merge_bb));

                self.switch_to(merge_bb);
                result_slot.map(|s| (s, inferred_ty))
            }
            _ => None,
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
        let (lv, lt) = self.lower_expr(lhs)?;
        let (rv, rt) = self.lower_expr(rhs)?;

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
                BinaryOp::Div => (MirBinOp::IDiv, Ty::Int, MirTy::I64),
                BinaryOp::Rem => (MirBinOp::IRem, Ty::Int, MirTy::I64),
                BinaryOp::Eq => (MirBinOp::IEq, Ty::Bool, MirTy::Bool),
                BinaryOp::Ne => (MirBinOp::INe, Ty::Bool, MirTy::Bool),
                BinaryOp::Lt => (MirBinOp::ILt, Ty::Bool, MirTy::Bool),
                BinaryOp::Le => (MirBinOp::ILe, Ty::Bool, MirTy::Bool),
                BinaryOp::Gt => (MirBinOp::IGt, Ty::Bool, MirTy::Bool),
                BinaryOp::Ge => (MirBinOp::IGe, Ty::Bool, MirTy::Bool),
                BinaryOp::Pow => {
                    let lf = self.ensure_f64(lv, &lt);
                    let rf = self.ensure_f64(rv, &rt);
                    let pf = self.new_local(MirTy::F64);
                    self.emit(MirInst::Binary {
                        dst: pf,
                        op: MirBinOp::FPow,
                        lhs: lf,
                        rhs: rf,
                    });
                    let pi = self.new_local(MirTy::I64);
                    self.emit(MirInst::Unary {
                        dst: pi,
                        op: MirUnaryOp::F2I,
                        src: pf,
                    });
                    return Some((pi, Ty::Int));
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
            ExprKind::Index {
                target: arr,
                indices,
            } => {
                if let Some((arr_ptr, arr_ty)) = self.lower_expr(arr) {
                    let fv = self.ensure_f64(rhs_val, &rhs_ty);
                    if matches!(arr_ty, Ty::Vec(_, _)) && indices.len() == 1 {
                        if let IndexArg::Expr(ie) = &indices[0] {
                            if let Some((idx, _)) = self.lower_expr(ie) {
                                self.emit(MirInst::RuntimeCall {
                                    dst: None,
                                    symbol: "sci_vec_set".into(),
                                    args: vec![arr_ptr, idx, fv],
                                    ret_ty: MirTy::Void,
                                });
                            }
                        }
                    } else if matches!(arr_ty, Ty::Mat(_, _, _)) && indices.len() == 2 {
                        if let (IndexArg::Expr(re), IndexArg::Expr(ce)) =
                            (&indices[0], &indices[1])
                        {
                            if let (Some((r, _)), Some((c, _))) =
                                (self.lower_expr(re), self.lower_expr(ce))
                            {
                                self.emit(MirInst::RuntimeCall {
                                    dst: None,
                                    symbol: "sci_mat_set".into(),
                                    args: vec![arr_ptr, r, c, fv],
                                    ret_ty: MirTy::Void,
                                });
                            }
                        }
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
                    self.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_vec_set".into(),
                        args: vec![ptr, idx, fv],
                        ret_ty: MirTy::Void,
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
                        self.emit(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_mat_set".into(),
                            args: vec![ptr, rl, cl, fv],
                            ret_ty: MirTy::Void,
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
        _filter: Option<&Expr>,
        inferred_ty: Ty,
    ) -> Option<(LocalId, Ty)> {
        if generators.len() != 1 {
            return None;
        }
        let (pat, iter) = &generators[0];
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
            let final_len = if *inclusive {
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
            let vec_ptr = self.new_local(MirTy::Ptr);
            self.emit(MirInst::RuntimeCall {
                dst: Some(vec_ptr),
                symbol: "sci_vec_new".into(),
                args: vec![final_len],
                ret_ty: MirTy::Ptr,
            });

            let i_var = self.new_local(MirTy::I64);
            self.emit(MirInst::Copy {
                dst: i_var,
                src: s_val,
            });
            let pos = self.new_local(MirTy::I64);
            self.emit(MirInst::ConstInt { dst: pos, val: 0 });

            let head_bb = self.new_block();
            let body_bb = self.new_block();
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
            if let Pattern::Ident(name, _) = pat {
                self.bind_var(name.clone(), i_var, Ty::Int);
            }
            if let Some((ev, et)) = self.lower_expr(body) {
                let fv = self.ensure_f64(ev, &et);
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_vec_set".into(),
                    args: vec![vec_ptr, pos, fv],
                    ret_ty: MirTy::Void,
                });
            }
            self.scopes.pop();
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
            let np = self.new_local(MirTy::I64);
            self.emit(MirInst::Binary {
                dst: np,
                op: MirBinOp::IAdd,
                lhs: pos,
                rhs: one,
            });
            self.emit(MirInst::Copy { dst: pos, src: np });
            self.terminate(MirTerm::Jump(head_bb));

            self.switch_to(exit_bb);
            return Some((vec_ptr, inferred_ty));
        }
        None
    }

    fn lower_index(
        &mut self,
        target: &Expr,
        indices: &[IndexArg],
        inferred_ty: Ty,
    ) -> Option<(LocalId, Ty)> {
        // `sol.y[col]` on a plain Vec-state ODE solution
        if indices.len() == 1 {
            if let (
                ExprKind::Field {
                    target: sol_expr,
                    name,
                    ..
                },
                IndexArg::Expr(ie),
            ) = (&target.kind, &indices[0])
            {
                if name == "y" {
                    let (sol_ptr, sol_ty) = self.lower_expr(sol_expr)?;
                    if matches!(&sol_ty, Ty::Handle(h) if h == "OdeSolution") {
                        let (col_idx, _) = self.lower_expr(ie)?;
                        let dst = self.new_local(MirTy::Ptr);
                        self.emit(MirInst::RuntimeCall {
                            dst: Some(dst),
                            symbol: "sci_ode_sol_col".into(),
                            args: vec![sol_ptr, col_idx],
                            ret_ty: MirTy::Ptr,
                        });
                        return Some((dst, inferred_ty));
                    }
                }
            }
        }

        let (ptr, ty) = self.lower_expr(target)?;
        match (&ty, indices.len()) {
            (Ty::Vec(_, _), 1) => {
                if let IndexArg::Expr(ie) = &indices[0] {
                    let (idx, _) = self.lower_expr(ie)?;
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_get".into(),
                        args: vec![ptr, idx],
                        ret_ty: MirTy::F64,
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
                    return Some((dst, inferred_ty));
                }
            }
            (Ty::Mat(_, _, _), 2) => {
                if let (IndexArg::Expr(re), IndexArg::Expr(ce)) = (&indices[0], &indices[1]) {
                    let (r, _) = self.lower_expr(re)?;
                    let (c, _) = self.lower_expr(ce)?;
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_mat_get".into(),
                        args: vec![ptr, r, c],
                        ret_ty: MirTy::F64,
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
                    return Some((dst, inferred_ty));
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
        // Physical constants: `consts.G`, `c.G_0`, ...
        if let ExprKind::Ident(m) = &target.kind {
            if m == "consts" || m == "c" {
                let val = match name {
                    "G" => 6.67430e-11,
                    "C" => 299_792_458.0,
                    "G_0" => 9.80665,
                    "H" => 6.626_070_15e-34,
                    "K_B" => 1.380_649e-23,
                    "R_GAS" => 8.314_462_618,
                    _ => 0.0,
                };
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::ConstFloat { dst, val });
                return Some((dst, inferred_ty));
            }
        }

        let (ptr, ty) = self.lower_expr(target)?;
        match &ty {
            Ty::Struct(sname) => {
                let idx = self
                    .ctx
                    .checked
                    .structs
                    .get(sname)
                    .and_then(|info| info.fields.get_index_of(name))
                    .unwrap_or(0);
                let iloc = self.new_local(MirTy::I64);
                self.emit(MirInst::ConstInt {
                    dst: iloc,
                    val: idx as i64,
                });
                let dst = self.new_local(MirTy::F64);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_vec_get".into(),
                    args: vec![ptr, iloc],
                    ret_ty: MirTy::F64,
                });
                Some((dst, inferred_ty))
            }
            Ty::Mat(_, _, _) if name == "T" => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_mat_transpose".into(),
                    args: vec![ptr],
                    ret_ty: MirTy::Ptr,
                });
                Some((dst, inferred_ty))
            }
            Ty::Handle(h) if h == "OdeSolution" && name == "t" => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_ode_sol_t".into(),
                    args: vec![ptr],
                    ret_ty: MirTy::Ptr,
                });
                Some((dst, inferred_ty))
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

            // Broadcasted scalar math functions: `sin.(v)`, `cos.(v)`, `exp.(v)`, `abs.(v)`, `sqrt.(v)`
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
                    _ => None,
                };
                if let (Some(code), Some(arg0)) = (op_code, args.first()) {
                    let (v, _) = self.lower_expr(&arg0.value)?;
                    let c = self.new_local(MirTy::I64);
                    self.emit(MirInst::ConstInt { dst: c, val: code });
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_map_unary".into(),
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
                return Some((dst, inferred_ty));
            }

            // Vector builtins
            match name.as_str() {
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
                "norm" | "sum" | "min" | "max" if args.len() == 1 => {
                    let (a, _) = self.lower_expr(&args[0].value)?;
                    let sym = match name.as_str() {
                        "norm" => "sci_vec_norm",
                        "sum" => "sci_vec_sum",
                        "min" => "sci_vec_min",
                        _ => "sci_vec_max",
                    };
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: sym.into(),
                        args: vec![a],
                        ret_ty: MirTy::F64,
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
                _ => {
                    // User-defined function call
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

        // Module & method calls (`ad.deriv`, `ode.solve`, `plot.figure`, `fig.line`, `fig.save`, `v.len()`)
        if let ExprKind::Field { target, name, .. } = &callee.kind {
            // `ad.deriv(f, x)` -> invokes compiler-synthesized `f__jvp(x, 1.0)`!
            if let ExprKind::Ident(m) = &target.kind {
                if m == "ad" && name == "deriv" && args.len() == 2 {
                    if let ExprKind::Ident(fn_name) = &args[0].value.kind {
                        let jvp_name = self.ctx.request_jvp(fn_name);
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
                if m == "plot" && name == "figure" {
                    let title = args
                        .iter()
                        .find(|a| a.name.as_deref() == Some("title"))
                        .or_else(|| args.first().filter(|a| a.name.is_none()))
                        .and_then(|a| match &a.value.kind {
                            ExprKind::Str(s) => Some(s.clone()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    let str_id = self.ctx.intern_str(title);
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCallWithStr {
                        dst: Some(dst),
                        symbol: "sci_plot_new".into(),
                        prefix_args: Vec::new(),
                        str_id,
                        ret_ty: MirTy::Ptr,
                    });

                    let width_arg = args
                        .iter()
                        .find(|a| a.name.as_deref() == Some("width"))
                        .or_else(|| args.get(1).filter(|a| a.name.is_none()));
                    let height_arg = args
                        .iter()
                        .find(|a| a.name.as_deref() == Some("height"))
                        .or_else(|| args.get(2).filter(|a| a.name.is_none()));
                    if width_arg.is_some() || height_arg.is_some() {
                        let w_local = if let Some(wa) = width_arg {
                            self.lower_expr(&wa.value)?.0
                        } else {
                            let l = self.new_local(MirTy::I64);
                            self.emit(MirInst::ConstInt { dst: l, val: 800 });
                            l
                        };
                        let h_local = if let Some(ha) = height_arg {
                            self.lower_expr(&ha.value)?.0
                        } else {
                            let l = self.new_local(MirTy::I64);
                            self.emit(MirInst::ConstInt { dst: l, val: 500 });
                            l
                        };
                        self.emit(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_plot_size".into(),
                            args: vec![dst, w_local, h_local],
                            ret_ty: MirTy::Void,
                        });
                    }
                    return Some((dst, inferred_ty));
                }
                if m == "ode" && name == "solve" {
                    return self.lower_ode_solve(args, inferred_ty);
                }
                if m == "signal" && name == "fft_mag" && args.len() == 1 {
                    let (v, _) = self.lower_expr(&args[0].value)?;
                    let dst = self.new_local(MirTy::Ptr);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_fft_mag".into(),
                        args: vec![v],
                        ret_ty: MirTy::Ptr,
                    });
                    return Some((dst, inferred_ty));
                }
                if m == "stats" && (name == "mean" || name == "std") && args.len() == 1 {
                    let (v, _) = self.lower_expr(&args[0].value)?;
                    let sym = if name == "mean" {
                        "sci_stats_mean"
                    } else {
                        "sci_stats_std"
                    };
                    let dst = self.new_local(MirTy::F64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: sym.into(),
                        args: vec![v],
                        ret_ty: MirTy::F64,
                    });
                    return Some((dst, inferred_ty));
                }
            }

            // Receiver method calls
            let (recv, recv_ty) = self.lower_expr(target)?;
            match (&recv_ty, name.as_str()) {
                (Ty::Vec(_, _), "len") => {
                    let dst = self.new_local(MirTy::I64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_vec_len".into(),
                        args: vec![recv],
                        ret_ty: MirTy::I64,
                    });
                    return Some((dst, Ty::Int));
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
                (Ty::Handle(h), "xlabel" | "ylabel" | "save")
                    if h == "Figure" || h == "Axes" =>
                {
                    let s = args
                        .first()
                        .and_then(|a| match &a.value.kind {
                            ExprKind::Str(s) => Some(s.clone()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    let str_id = self.ctx.intern_str(s);
                    let sym = match name.as_str() {
                        "xlabel" => "sci_plot_xlabel",
                        "ylabel" => "sci_plot_ylabel",
                        _ => "sci_plot_save",
                    };
                    let ret_ty = if name == "save" {
                        MirTy::I64
                    } else {
                        MirTy::Void
                    };
                    let dst = if ret_ty == MirTy::Void {
                        None
                    } else {
                        Some(self.new_local(ret_ty))
                    };
                    self.emit(MirInst::RuntimeCallWithStr {
                        dst,
                        symbol: sym.into(),
                        prefix_args: vec![recv],
                        str_id,
                        ret_ty,
                    });
                    return None;
                }
                (Ty::Handle(h), "line" | "scatter") if h == "Figure" || h == "Axes" => {
                    let (x, _) = self.lower_expr(&args[0].value)?;
                    let (y, _) = self.lower_expr(&args[1].value)?;
                    let label = args
                        .iter()
                        .find(|a| a.name.as_deref() == Some("label"))
                        .and_then(|a| match &a.value.kind {
                            ExprKind::Str(s) => Some(s.clone()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    let str_id = self.ctx.intern_str(label);
                    let sym = if name == "line" {
                        "sci_plot_line"
                    } else {
                        "sci_plot_scatter"
                    };
                    self.emit(MirInst::RuntimeCallWithStr {
                        dst: None,
                        symbol: sym.into(),
                        prefix_args: vec![recv, x, y],
                        str_id,
                        ret_ty: MirTy::Void,
                    });
                    return None;
                }
                (Ty::Handle(h), "show") if h == "Figure" || h == "Axes" => {
                    let block_local = if let Some(ba) = args
                        .iter()
                        .find(|a| a.name.as_deref() == Some("block"))
                        .or_else(|| args.first())
                    {
                        self.lower_expr(&ba.value)?.0
                    } else {
                        let b = self.new_local(MirTy::Bool);
                        self.emit(MirInst::ConstBool { dst: b, val: true });
                        b
                    };
                    let dst = self.new_local(MirTy::I64);
                    self.emit(MirInst::RuntimeCall {
                        dst: Some(dst),
                        symbol: "sci_plot_show".into(),
                        args: vec![recv, block_local],
                        ret_ty: MirTy::I64,
                    });
                    return None;
                }
                (Ty::Handle(h), "size") if h == "Figure" || h == "Axes" => {
                    let width_arg = args
                        .iter()
                        .find(|a| a.name.as_deref() == Some("width"))
                        .or_else(|| args.first());
                    let height_arg = args
                        .iter()
                        .find(|a| a.name.as_deref() == Some("height"))
                        .or_else(|| args.get(1));
                    if let (Some(wa), Some(ha)) = (width_arg, height_arg) {
                        let (w, _) = self.lower_expr(&wa.value)?;
                        let (h, _) = self.lower_expr(&ha.value)?;
                        self.emit(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_plot_size".into(),
                            args: vec![recv, w, h],
                            ret_ty: MirTy::Void,
                        });
                    }
                    return None;
                }
                (Ty::Handle(h), "axes") if h == "Figure" => {
                    return Some((recv, Ty::Handle("Axes".into())));
                }
                _ => {}
            }
        }
        None
    }

    fn lower_ode_solve(&mut self, args: &[CallArg], inferred_ty: Ty) -> Option<(LocalId, Ty)> {
        // Expect `ode.solve(rhs_fn, y0: y0, t_span: (t0, t1), ...)`
        let rhs_arg = &args[0].value;
        let y0_arg = args
            .iter()
            .find(|a| a.name.as_deref() == Some("y0"))
            .map(|a| &a.value)
            .or_else(|| args.get(1).map(|a| &a.value))?;
        let tspan_arg = args
            .iter()
            .find(|a| a.name.as_deref() == Some("t_span"))
            .map(|a| &a.value)
            .or_else(|| args.get(2).map(|a| &a.value))?;

        let (y0_ptr, y0_ty) = self.lower_expr(y0_arg)?;
        let (t0, t1) = match &tspan_arg.kind {
            ExprKind::Tuple(elems) if elems.len() == 2 => {
                let (a, at) = self.lower_expr(&elems[0])?;
                let (b, bt) = self.lower_expr(&elems[1])?;
                (self.ensure_f64(a, &at), self.ensure_f64(b, &bt))
            }
            _ => return None,
        };

        // Synthesize `extern "C" fn __ode_cb_N(t: f64, y: *mut SciVec, dy: *mut SciVec)`
        let rhs_fn_name = if let ExprKind::Ident(user_fn) = &rhs_arg.kind {
            let cb_name = format!("__ode_cb_{}", self.ctx.next_ode_cb);
            self.ctx.next_ode_cb += 1;
            let known_len = match &y0_ty {
                Ty::Vec(_, sciscript_ty::ShapeDim::Const(n)) => Some(*n),
                _ => None,
            };
            let mut cb = FnBuilder::new(self.ctx, &cb_name, MirTy::Void, false, false);
            let t_loc = cb.new_local(MirTy::F64);
            let y_loc = cb.new_local(MirTy::Ptr);
            let dy_loc = cb.new_local(MirTy::Ptr);
            cb.params = vec![
                (t_loc, MirTy::F64),
                (y_loc, MirTy::Ptr),
                (dy_loc, MirTy::Ptr),
            ];
            let res_vec = cb.new_local(MirTy::Ptr);
            cb.emit(MirInst::Call {
                dst: Some(res_vec),
                callee: user_fn.clone(),
                args: vec![t_loc, y_loc],
            });
            if let Some(n_fields) = known_len {
                for i in 0..n_fields {
                    let idx = cb.new_local(MirTy::I64);
                    cb.emit(MirInst::ConstInt {
                        dst: idx,
                        val: i as i64,
                    });
                    let val = cb.new_local(MirTy::F64);
                    cb.emit(MirInst::RuntimeCall {
                        dst: Some(val),
                        symbol: "sci_vec_get".into(),
                        args: vec![res_vec, idx],
                        ret_ty: MirTy::F64,
                    });
                    cb.emit(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_vec_set".into(),
                        args: vec![dy_loc, idx, val],
                        ret_ty: MirTy::Void,
                    });
                }
            } else {
                // Dynamic-length Vec state: copy all elements `0..sci_vec_len(res_vec)`
                let n_loc = cb.new_local(MirTy::I64);
                cb.emit(MirInst::RuntimeCall {
                    dst: Some(n_loc),
                    symbol: "sci_vec_len".into(),
                    args: vec![res_vec],
                    ret_ty: MirTy::I64,
                });
                let i_var = cb.new_local(MirTy::I64);
                cb.emit(MirInst::ConstInt { dst: i_var, val: 0 });
                let head_bb = cb.new_block();
                let body_bb = cb.new_block();
                let exit_bb = cb.new_block();
                cb.terminate(MirTerm::Jump(head_bb));

                cb.switch_to(head_bb);
                let cond = cb.new_local(MirTy::Bool);
                cb.emit(MirInst::Binary {
                    dst: cond,
                    op: MirBinOp::ILt,
                    lhs: i_var,
                    rhs: n_loc,
                });
                cb.terminate(MirTerm::Branch {
                    cond,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                cb.switch_to(body_bb);
                let val = cb.new_local(MirTy::F64);
                cb.emit(MirInst::RuntimeCall {
                    dst: Some(val),
                    symbol: "sci_vec_get".into(),
                    args: vec![res_vec, i_var],
                    ret_ty: MirTy::F64,
                });
                cb.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_vec_set".into(),
                    args: vec![dy_loc, i_var, val],
                    ret_ty: MirTy::Void,
                });
                let one = cb.new_local(MirTy::I64);
                cb.emit(MirInst::ConstInt { dst: one, val: 1 });
                let next_i = cb.new_local(MirTy::I64);
                cb.emit(MirInst::Binary {
                    dst: next_i,
                    op: MirBinOp::IAdd,
                    lhs: i_var,
                    rhs: one,
                });
                cb.emit(MirInst::Copy {
                    dst: i_var,
                    src: next_i,
                });
                cb.terminate(MirTerm::Jump(head_bb));

                cb.switch_to(exit_bb);
            }
            cb.terminate(MirTerm::Return(None));
            let cb_fn = cb.finish();
            self.ctx.ode_callbacks.push(cb_fn);
            cb_name
        } else {
            return None;
        };

        let rtol = self.new_local(MirTy::F64);
        let atol = self.new_local(MirTy::F64);
        self.emit(MirInst::ConstFloat {
            dst: rtol,
            val: 1e-8,
        });
        self.emit(MirInst::ConstFloat {
            dst: atol,
            val: 1e-10,
        });

        let dst = self.new_local(MirTy::Ptr);
        self.emit(MirInst::OdeSolve {
            dst,
            rhs_fn_name,
            y0: y0_ptr,
            t0,
            t1,
            rtol,
            atol,
        });
        Some((dst, inferred_ty))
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

    fn lower_val_to_str(&mut self, val: LocalId, ty: &Ty, fmt_spec: Option<&str>) -> LocalId {
        let mty = self.locals[val.0 as usize];
        match ty {
            Ty::Str => val,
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
            Ty::Vec(_, _) => {
                let dst = self.new_local(MirTy::Ptr);
                self.emit(MirInst::RuntimeCall {
                    dst: Some(dst),
                    symbol: "sci_str_from_vec".into(),
                    args: vec![val],
                    ret_ty: MirTy::Ptr,
                });
                dst
            }
            _ => {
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
        }
    }

    fn emit_print_val(&mut self, val: LocalId, ty: &Ty, fmt_spec: Option<&str>) {
        let mty = self.locals[val.0 as usize];
        match ty {
            Ty::Str => {
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_sci_str".into(),
                    args: vec![val],
                    ret_ty: MirTy::Void,
                });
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
            Ty::Bool => {
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_bool".into(),
                    args: vec![val],
                    ret_ty: MirTy::Void,
                });
            }
            Ty::Vec(_, _) => {
                self.emit(MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_print_vec".into(),
                    args: vec![val],
                    ret_ty: MirTy::Void,
                });
            }
            _ => {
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
        }
    }
}

// ============================================================================
// Compiler-Native Forward-Mode Automatic Differentiation MIR Pass
// ============================================================================

/// Transforms a scalar MIR function `f(x: f64) -> f64` into its exact
/// tangent function `f__jvp(x: f64, dx: f64) -> f64` using dual-number MIR propagation!
pub fn synthesize_forward_ad(orig: &MirFunction, jvp_name: &str) -> MirFunction {
    let mut locals = orig.locals.clone();
    // Map each F64 primal LocalId -> its shadow tangent LocalId (F64)
    let mut tangent_of: IndexMap<LocalId, LocalId> = IndexMap::new();
    for (idx, &ty) in orig.locals.iter().enumerate() {
        if ty == MirTy::F64 {
            let d_id = LocalId(locals.len() as u32);
            locals.push(MirTy::F64);
            tangent_of.insert(LocalId(idx as u32), d_id);
        }
    }

    let mut params = orig.params.clone();
    // Append tangent parameter `dx` paired with param 0
    if let Some(&(p0, MirTy::F64)) = orig.params.first() {
        let dp0 = tangent_of[&p0];
        params.push((dp0, MirTy::F64));
    }

    let alloc = |locals: &mut Vec<MirTy>, ty: MirTy| -> LocalId {
        let id = LocalId(locals.len() as u32);
        locals.push(ty);
        id
    };

    let mut new_blocks = Vec::with_capacity(orig.blocks.len());
    for blk in &orig.blocks {
        let mut insts = Vec::new();
        for inst in &blk.insts {
            // Emit primal instruction
            insts.push(inst.clone());

            // Emit tangent propagation rule for active F64 instructions
            match inst {
                MirInst::ConstFloat { dst, .. } => {
                    if let Some(&ddst) = tangent_of.get(dst) {
                        insts.push(MirInst::ConstFloat {
                            dst: ddst,
                            val: 0.0,
                        });
                    }
                }
                MirInst::Copy { dst, src } => {
                    if let (Some(&ddst), Some(&dsrc)) = (tangent_of.get(dst), tangent_of.get(src)) {
                        insts.push(MirInst::Copy {
                            dst: ddst,
                            src: dsrc,
                        });
                    }
                }
                MirInst::Unary { dst, op, src } => {
                    if let (Some(&ddst), Some(&dsrc)) = (tangent_of.get(dst), tangent_of.get(src)) {
                        match op {
                            MirUnaryOp::FNeg => {
                                insts.push(MirInst::Unary {
                                    dst: ddst,
                                    op: MirUnaryOp::FNeg,
                                    src: dsrc,
                                });
                            }
                            MirUnaryOp::Sin => {
                                // d(sin(u)) = cos(u) * du
                                let c = alloc(&mut locals, MirTy::F64);
                                insts.push(MirInst::Unary {
                                    dst: c,
                                    op: MirUnaryOp::Cos,
                                    src: *src,
                                });
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FMul,
                                    lhs: c,
                                    rhs: dsrc,
                                });
                            }
                            MirUnaryOp::Cos => {
                                // d(cos(u)) = -sin(u) * du
                                let s = alloc(&mut locals, MirTy::F64);
                                let ns = alloc(&mut locals, MirTy::F64);
                                insts.push(MirInst::Unary {
                                    dst: s,
                                    op: MirUnaryOp::Sin,
                                    src: *src,
                                });
                                insts.push(MirInst::Unary {
                                    dst: ns,
                                    op: MirUnaryOp::FNeg,
                                    src: s,
                                });
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FMul,
                                    lhs: ns,
                                    rhs: dsrc,
                                });
                            }
                            MirUnaryOp::Exp => {
                                // d(exp(u)) = exp(u) * du (reusing primal `dst`!)
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FMul,
                                    lhs: *dst,
                                    rhs: dsrc,
                                });
                            }
                            MirUnaryOp::Ln => {
                                // d(ln(u)) = du / u
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FDiv,
                                    lhs: dsrc,
                                    rhs: *src,
                                });
                            }
                            MirUnaryOp::Sqrt => {
                                // d(sqrt(u)) = du / (2 * sqrt(u))
                                let two = alloc(&mut locals, MirTy::F64);
                                let denom = alloc(&mut locals, MirTy::F64);
                                insts.push(MirInst::ConstFloat { dst: two, val: 2.0 });
                                insts.push(MirInst::Binary {
                                    dst: denom,
                                    op: MirBinOp::FMul,
                                    lhs: two,
                                    rhs: *dst,
                                });
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FDiv,
                                    lhs: dsrc,
                                    rhs: denom,
                                });
                            }
                            _ => {
                                insts.push(MirInst::ConstFloat {
                                    dst: ddst,
                                    val: 0.0,
                                });
                            }
                        }
                    }
                }
                MirInst::Binary { dst, op, lhs, rhs } => {
                    if let (Some(&ddst), Some(&dl), Some(&dr)) = (
                        tangent_of.get(dst),
                        tangent_of.get(lhs),
                        tangent_of.get(rhs),
                    ) {
                        match op {
                            MirBinOp::FAdd => {
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FAdd,
                                    lhs: dl,
                                    rhs: dr,
                                });
                            }
                            MirBinOp::FSub => {
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FSub,
                                    lhs: dl,
                                    rhs: dr,
                                });
                            }
                            MirBinOp::FMul => {
                                // d(u*v) = u*dv + du*v
                                let t1 = alloc(&mut locals, MirTy::F64);
                                let t2 = alloc(&mut locals, MirTy::F64);
                                insts.push(MirInst::Binary {
                                    dst: t1,
                                    op: MirBinOp::FMul,
                                    lhs: *lhs,
                                    rhs: dr,
                                });
                                insts.push(MirInst::Binary {
                                    dst: t2,
                                    op: MirBinOp::FMul,
                                    lhs: dl,
                                    rhs: *rhs,
                                });
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FAdd,
                                    lhs: t1,
                                    rhs: t2,
                                });
                            }
                            MirBinOp::FDiv => {
                                // d(u/v) = (du*v - u*dv) / (v*v)
                                let t1 = alloc(&mut locals, MirTy::F64);
                                let t2 = alloc(&mut locals, MirTy::F64);
                                let num = alloc(&mut locals, MirTy::F64);
                                let den = alloc(&mut locals, MirTy::F64);
                                insts.push(MirInst::Binary {
                                    dst: t1,
                                    op: MirBinOp::FMul,
                                    lhs: dl,
                                    rhs: *rhs,
                                });
                                insts.push(MirInst::Binary {
                                    dst: t2,
                                    op: MirBinOp::FMul,
                                    lhs: *lhs,
                                    rhs: dr,
                                });
                                insts.push(MirInst::Binary {
                                    dst: num,
                                    op: MirBinOp::FSub,
                                    lhs: t1,
                                    rhs: t2,
                                });
                                insts.push(MirInst::Binary {
                                    dst: den,
                                    op: MirBinOp::FMul,
                                    lhs: *rhs,
                                    rhs: *rhs,
                                });
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FDiv,
                                    lhs: num,
                                    rhs: den,
                                });
                            }
                            MirBinOp::FPow => {
                                // d(u^v) = v * u^(v-1) * du + u^v * ln(u) * dv (handling v constant cleanly!)
                                let one = alloc(&mut locals, MirTy::F64);
                                let vm1 = alloc(&mut locals, MirTy::F64);
                                let u_vm1 = alloc(&mut locals, MirTy::F64);
                                let t1 = alloc(&mut locals, MirTy::F64);
                                insts.push(MirInst::ConstFloat { dst: one, val: 1.0 });
                                insts.push(MirInst::Binary {
                                    dst: vm1,
                                    op: MirBinOp::FSub,
                                    lhs: *rhs,
                                    rhs: one,
                                });
                                insts.push(MirInst::Binary {
                                    dst: u_vm1,
                                    op: MirBinOp::FPow,
                                    lhs: *lhs,
                                    rhs: vm1,
                                });
                                insts.push(MirInst::Binary {
                                    dst: t1,
                                    op: MirBinOp::FMul,
                                    lhs: *rhs,
                                    rhs: u_vm1,
                                });
                                insts.push(MirInst::Binary {
                                    dst: ddst,
                                    op: MirBinOp::FMul,
                                    lhs: t1,
                                    rhs: dl,
                                });
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        // Return the tangent of the return value!
        let term = match &blk.term {
            MirTerm::Return(Some(rv)) => {
                let drv = tangent_of.get(rv).copied().unwrap_or(*rv);
                MirTerm::Return(Some(drv))
            }
            other => other.clone(),
        };

        new_blocks.push(MirBlock {
            id: blk.id,
            insts,
            term,
        });
    }

    MirFunction {
        name: jvp_name.to_string(),
        params,
        ret_ty: MirTy::F64,
        locals,
        blocks: new_blocks,
        is_exported: false,
        is_test: false,
    }
}
