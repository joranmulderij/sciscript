//! Native machine code generation using Cranelift (both JIT and AOT `.o` object emission).

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{AbiParam, InstBuilder, Signature, Value, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use indexmap::IndexMap;
use sciscript_mir::*;

/// A compiled in-memory native JIT module ready for execution.
pub struct CompiledJit {
    module: JITModule,
    func_ids: IndexMap<String, FuncId>,
    test_names: Vec<String>,
}

impl CompiledJit {
    /// Execute the compiled `main()` function natively, capturing runtime errors cleanly.
    pub fn run_main(&self) -> Result<(), String> {
        let id = *self
            .func_ids
            .get("main")
            .ok_or_else(|| "no `main` function found".to_string())?;
        let ptr = self.module.get_finalized_function(id);
        let f: extern "C" fn() = unsafe { std::mem::transmute(ptr) };
        sciscript_rt::begin_runtime_capture();
        f();
        let err = sciscript_rt::end_runtime_capture();
        if let Some(msg) = err {
            return Err(format!("runtime error: {msg}"));
        }
        sciscript_rt::sci_rt_run_exit_hooks();
        Ok(())
    }

    /// Call a compiled 0-arg function returning `f64` (useful for tests & REPL evaluation).
    pub fn call_f64(&self, name: &str) -> Result<f64, String> {
        let id = *self
            .func_ids
            .get(name)
            .ok_or_else(|| format!("function `{name}` not found"))?;
        let ptr = self.module.get_finalized_function(id);
        let f: extern "C" fn() -> f64 = unsafe { std::mem::transmute(ptr) };
        sciscript_rt::begin_runtime_capture();
        let val = f();
        if let Some(msg) = sciscript_rt::end_runtime_capture() {
            return Err(format!("runtime error: {msg}"));
        }
        Ok(val)
    }

    /// Call a compiled 1-arg `fn(f64) -> f64` natively.
    pub fn call_f64_1(&self, name: &str, x: f64) -> Result<f64, String> {
        let id = *self
            .func_ids
            .get(name)
            .ok_or_else(|| format!("function `{name}` not found"))?;
        let ptr = self.module.get_finalized_function(id);
        let f: extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(ptr) };
        sciscript_rt::begin_runtime_capture();
        let val = f(x);
        if let Some(msg) = sciscript_rt::end_runtime_capture() {
            return Err(format!("runtime error: {msg}"));
        }
        Ok(val)
    }

    /// Call a compiled 0-arg function returning `i64`.
    pub fn call_i64(&self, name: &str) -> Result<i64, String> {
        let id = *self
            .func_ids
            .get(name)
            .ok_or_else(|| format!("function `{name}` not found"))?;
        let ptr = self.module.get_finalized_function(id);
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(ptr) };
        sciscript_rt::begin_runtime_capture();
        let val = f();
        if let Some(msg) = sciscript_rt::end_runtime_capture() {
            return Err(format!("runtime error: {msg}"));
        }
        Ok(val)
    }

    /// Run all `@test` functions in this module, returning `(name, Ok/Err)`.
    pub fn run_tests(&self) -> Vec<(String, Result<(), String>)> {
        let mut results = Vec::new();
        for name in &self.test_names {
            let id = self.func_ids[name];
            let ptr = self.module.get_finalized_function(id);
            let f: extern "C-unwind" fn() = unsafe { std::mem::transmute(ptr) };
            sciscript_rt::begin_test_capture();
            let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f()));
            let captured_err = sciscript_rt::end_test_capture();
            let res = match (unwind_res, captured_err) {
                (Err(_), _) => Err("panic inside test".to_string()),
                (Ok(()), Some(msg)) => Err(msg),
                (Ok(()), None) => Ok(()),
            };
            results.push((name.clone(), res));
        }
        results
    }
}

/// Compile a `MirModule` to executable in-memory native machine code via Cranelift JIT.
pub fn compile_jit(mir: &MirModule) -> Result<CompiledJit, String> {
    compile_jit_with_symbols(mir, &[])
}

/// Compile a `MirModule` to executable in-memory native machine code via Cranelift JIT,
/// registering `extra_symbols` (e.g., from `sciscript-stdlib` or custom packages) alongside core runtime symbols.
pub fn compile_jit_with_symbols<'a>(
    mir: &MirModule,
    extra_symbols: &[(&'a str, *const u8)],
) -> Result<CompiledJit, String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| e.to_string())?;
    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())?;

    let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    for (sym, ptr) in sciscript_rt::jit_symbols() {
        jit_builder.symbol(sym, ptr);
    }
    for &(sym, ptr) in extra_symbols {
        jit_builder.symbol(sym, ptr);
    }

    let mut module = JITModule::new(jit_builder);
    let func_ids = emit_module(&mut module, mir, false)?;
    module
        .finalize_definitions()
        .map_err(|e| format!("JIT finalize error: {e}"))?;

    let test_names = mir
        .functions
        .iter()
        .filter(|f| f.is_test)
        .map(|f| f.name.clone())
        .collect();

    Ok(CompiledJit {
        module,
        func_ids,
        test_names,
    })
}

/// Compile a `MirModule` to a native relocatable object file (`.o` bytes) via Cranelift ObjectModule.
/// Emits a C `main(int, char**)` wrapper calling SciScript's `sci_main` so `cc` links a standalone binary!
pub fn compile_object(mir: &MirModule) -> Result<Vec<u8>, String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("is_pic", "true")
        .map_err(|e| e.to_string())?;
    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())?;

    let obj_builder = ObjectBuilder::new(
        isa,
        "sciscript_module",
        cranelift_module::default_libcall_names(),
    )
    .map_err(|e| e.to_string())?;
    let mut module = ObjectModule::new(obj_builder);

    emit_module(&mut module, mir, true)?;

    let mut product = module.finish();
    #[cfg(target_os = "macos")]
    {
        use cranelift_object::object::write::MachOBuildVersion;
        let mut build_version = MachOBuildVersion::default();
        build_version.platform = 1; // PLATFORM_MACOS
        build_version.minos = 11 << 16; // macOS 11.0.0
        build_version.sdk = 11 << 16;
        product.object.set_macho_build_version(build_version);
    }
    product
        .emit()
        .map_err(|e| format!("object emit error: {e}"))
}

fn cl_type(ty: MirTy, ptr_ty: types::Type) -> Option<types::Type> {
    match ty {
        MirTy::I64 => Some(types::I64),
        MirTy::F64 => Some(types::F64),
        MirTy::Bool => Some(types::I8),
        MirTy::Ptr | MirTy::RawPtr => Some(ptr_ty),
        MirTy::Void => None,
    }
}

fn emit_module<M: Module>(
    module: &mut M,
    mir: &MirModule,
    emit_c_main_wrapper: bool,
) -> Result<IndexMap<String, FuncId>, String> {
    let ptr_ty = module.target_config().pointer_type();

    // 1. Emit static string data objects
    let mut str_data: Vec<(DataId, usize)> = Vec::with_capacity(mir.strings.len());
    for (idx, s) in mir.strings.iter().enumerate() {
        let sym = format!("__sci_str_{idx}");
        let id = module
            .declare_data(&sym, Linkage::Local, false, false)
            .map_err(|e| e.to_string())?;
        let mut desc = DataDescription::new();
        let bytes = if s.is_empty() {
            vec![0u8]
        } else {
            s.as_bytes().to_vec()
        };
        desc.define(bytes.into_boxed_slice());
        module.define_data(id, &desc).map_err(|e| e.to_string())?;
        str_data.push((id, s.len()));
    }

    // 2. Declare all SciScript functions
    let mut func_ids: IndexMap<String, FuncId> = IndexMap::new();
    for f in &mir.functions {
        let mut sig = module.make_signature();
        for &(_, pty) in &f.params {
            if let Some(t) = cl_type(pty, ptr_ty) {
                sig.params.push(AbiParam::new(t));
            }
        }
        if let Some(rt) = cl_type(f.ret_ty, ptr_ty) {
            sig.returns.push(AbiParam::new(rt));
        }
        let symbol_name = if emit_c_main_wrapper && f.name == "main" {
            "sci_user_main".to_string()
        } else {
            f.name.clone()
        };
        let linkage = if f.is_exported {
            Linkage::Export
        } else {
            Linkage::Local
        };
        let id = module
            .declare_function(&symbol_name, linkage, &sig)
            .map_err(|e| e.to_string())?;
        func_ids.insert(f.name.clone(), id);
    }

    // 3. Compile each MIR function body
    let mut ctx = module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut rt_cache: IndexMap<String, FuncId> = IndexMap::new();

    for f in &mir.functions {
        ctx.clear();
        let fid = func_ids[&f.name];
        let mut sig = module.make_signature();
        for &(_, pty) in &f.params {
            if let Some(t) = cl_type(pty, ptr_ty) {
                sig.params.push(AbiParam::new(t));
            }
        }
        if let Some(rt) = cl_type(f.ret_ty, ptr_ty) {
            sig.returns.push(AbiParam::new(rt));
        }
        ctx.func.signature = sig;

        // Pre-declare external runtime symbols used in this function
        for blk in &f.blocks {
            for inst in &blk.insts {
                match inst {
                    MirInst::RuntimeCall {
                        symbol,
                        args,
                        ret_ty,
                        ..
                    } => {
                        let arg_tys: Vec<MirTy> =
                            args.iter().map(|l| f.locals[l.0 as usize]).collect();
                        declare_rt_sym(module, &mut rt_cache, symbol, &arg_tys, *ret_ty, ptr_ty)?;
                    }
                    MirInst::RuntimeCallWithStr {
                        symbol,
                        prefix_args,
                        ret_ty,
                        ..
                    } => {
                        let mut arg_tys: Vec<MirTy> =
                            prefix_args.iter().map(|l| f.locals[l.0 as usize]).collect();
                        arg_tys.push(MirTy::Ptr);
                        arg_tys.push(MirTy::I64);
                        declare_rt_sym(module, &mut rt_cache, symbol, &arg_tys, *ret_ty, ptr_ty)?;
                    }
                    MirInst::PrintStr { .. } => {
                        declare_rt_sym(
                            module,
                            &mut rt_cache,
                            "sci_print_str",
                            &[MirTy::Ptr, MirTy::I64],
                            MirTy::Void,
                            ptr_ty,
                        )?;
                    }
                    MirInst::FnAddr { .. } => {}
                    MirInst::ExternFnAddr { symbol, .. } => {
                        declare_rt_sym(
                            module,
                            &mut rt_cache,
                            symbol,
                            &[MirTy::RawPtr],
                            MirTy::Void,
                            ptr_ty,
                        )?;
                    }
                    MirInst::Retain { .. } => {
                        declare_rt_sym(
                            module,
                            &mut rt_cache,
                            "sci_retain",
                            &[MirTy::Ptr],
                            MirTy::Void,
                            ptr_ty,
                        )?;
                    }
                    MirInst::Release { .. } => {
                        declare_rt_sym(
                            module,
                            &mut rt_cache,
                            "sci_release",
                            &[MirTy::Ptr],
                            MirTy::Void,
                            ptr_ty,
                        )?;
                    }
                    MirInst::Unary { op, .. } => {
                        if let Some(sym) = unary_rt_symbol(*op) {
                            declare_rt_sym(
                                module,
                                &mut rt_cache,
                                sym,
                                &[MirTy::F64],
                                MirTy::F64,
                                ptr_ty,
                            )?;
                        }
                    }
                    MirInst::Binary {
                        op: MirBinOp::FPow, ..
                    } => {
                        declare_rt_sym(
                            module,
                            &mut rt_cache,
                            "sci_pow",
                            &[MirTy::F64, MirTy::F64],
                            MirTy::F64,
                            ptr_ty,
                        )?;
                    }
                    MirInst::Binary {
                        op: MirBinOp::IDiv, ..
                    } => {
                        declare_rt_sym(
                            module,
                            &mut rt_cache,
                            "sci_idiv",
                            &[MirTy::I64, MirTy::I64],
                            MirTy::I64,
                            ptr_ty,
                        )?;
                    }
                    MirInst::Binary {
                        op: MirBinOp::IRem, ..
                    } => {
                        declare_rt_sym(
                            module,
                            &mut rt_cache,
                            "sci_irem",
                            &[MirTy::I64, MirTy::I64],
                            MirTy::I64,
                            ptr_ty,
                        )?;
                    }
                    _ => {}
                }
            }
        }

        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);

        // Create Cranelift blocks matching MIR blocks
        let cl_blocks: Vec<_> = (0..f.blocks.len())
            .map(|_| builder.create_block())
            .collect();

        // Declare variables for all MIR locals
        let mut vars: Vec<Option<Variable>> = Vec::with_capacity(f.locals.len());
        for (idx, &lty) in f.locals.iter().enumerate() {
            if let Some(ct) = cl_type(lty, ptr_ty) {
                let v = Variable::from_u32(idx as u32);
                builder.declare_var(v, ct);
                vars.push(Some(v));
            } else {
                vars.push(None);
            }
        }

        // Entry block receives function parameters
        builder.append_block_params_for_function_params(cl_blocks[0]);
        builder.switch_to_block(cl_blocks[0]);

        // Zero-initialize non-param locals so Cranelift SSA never sees undef on conditional paths
        for (i, &lty) in f.locals.iter().enumerate() {
            if let Some(v) = vars[i] {
                let zero = match lty {
                    MirTy::I64 => builder.ins().iconst(types::I64, 0),
                    MirTy::F64 => builder.ins().f64const(0.0),
                    MirTy::Bool => builder.ins().iconst(types::I8, 0),
                    MirTy::Ptr | MirTy::RawPtr => builder.ins().iconst(ptr_ty, 0),
                    MirTy::Void => continue,
                };
                builder.def_var(v, zero);
            }
        }

        let entry_params: Vec<Value> = builder.block_params(cl_blocks[0]).to_vec();
        for ((loc, _), &val) in f.params.iter().zip(entry_params.iter()) {
            if let Some(v) = vars[loc.0 as usize] {
                builder.def_var(v, val);
            }
        }

        // Lower each basic block
        for (b_idx, mir_blk) in f.blocks.iter().enumerate() {
            if b_idx > 0 {
                builder.switch_to_block(cl_blocks[b_idx]);
            }

            for inst in &mir_blk.insts {
                emit_inst(
                    module,
                    &mut builder,
                    inst,
                    &vars,
                    &func_ids,
                    &rt_cache,
                    &str_data,
                    ptr_ty,
                );
            }

            match &mir_blk.term {
                MirTerm::Return(opt) => {
                    if let Some(loc) = opt {
                        if let Some(v) = vars[loc.0 as usize] {
                            let rv = builder.use_var(v);
                            builder.ins().return_(&[rv]);
                        } else {
                            builder.ins().return_(&[]);
                        }
                    } else if let Some(ct) = cl_type(f.ret_ty, ptr_ty) {
                        let dummy = match f.ret_ty {
                            MirTy::F64 => builder.ins().f64const(0.0),
                            _ => builder.ins().iconst(ct, 0),
                        };
                        builder.ins().return_(&[dummy]);
                    } else {
                        builder.ins().return_(&[]);
                    }
                }
                MirTerm::Jump(target) => {
                    builder.ins().jump(cl_blocks[target.0 as usize], &[]);
                }
                MirTerm::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let cv = builder.use_var(vars[cond.0 as usize].unwrap());
                    builder.ins().brif(
                        cv,
                        cl_blocks[then_bb.0 as usize],
                        &[],
                        cl_blocks[else_bb.0 as usize],
                        &[],
                    );
                }
            }
        }

        builder.seal_all_blocks();
        builder.finalize();

        module
            .define_function(fid, &mut ctx)
            .map_err(|e| format!("codegen error in `{}`: {e:?}", f.name))?;
    }

    // 4. For AOT executable, emit C `main() -> i32` enabling AOT error mode, calling `sci_user_main()`, then `sci_rt_run_exit_hooks()`
    if emit_c_main_wrapper {
        if let Some(&user_main_id) = func_ids.get("main") {
            let void_sig = module.make_signature();
            let aot_mode_id = module
                .declare_function("sci_rt_enter_aot_mode", Linkage::Import, &void_sig)
                .map_err(|e| e.to_string())?;
            let exit_id = module
                .declare_function("sci_rt_run_exit_hooks", Linkage::Import, &void_sig)
                .map_err(|e| e.to_string())?;

            ctx.clear();
            let mut sig = module.make_signature();
            sig.returns.push(AbiParam::new(types::I32));
            let c_main_id = module
                .declare_function("main", Linkage::Export, &sig)
                .map_err(|e| e.to_string())?;
            ctx.func.signature = sig;

            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = builder.create_block();
            builder.switch_to_block(entry);
            let aot_ref = module.declare_func_in_func(aot_mode_id, builder.func);
            builder.ins().call(aot_ref, &[]);
            let fref = module.declare_func_in_func(user_main_id, builder.func);
            builder.ins().call(fref, &[]);
            let exit_ref = module.declare_func_in_func(exit_id, builder.func);
            builder.ins().call(exit_ref, &[]);
            let zero = builder.ins().iconst(types::I32, 0);
            builder.ins().return_(&[zero]);
            builder.seal_all_blocks();
            builder.finalize();

            module
                .define_function(c_main_id, &mut ctx)
                .map_err(|e| format!("codegen error in C main wrapper: {e:?}"))?;
        }
    }

    Ok(func_ids)
}

fn unary_rt_symbol(op: MirUnaryOp) -> Option<&'static str> {
    Some(match op {
        MirUnaryOp::Sin => "sci_sin",
        MirUnaryOp::Cos => "sci_cos",
        MirUnaryOp::Tan => "sci_tan",
        MirUnaryOp::Exp => "sci_exp",
        MirUnaryOp::Ln => "sci_ln",
        _ => return None,
    })
}

fn declare_rt_sym<M: Module>(
    module: &mut M,
    cache: &mut IndexMap<String, FuncId>,
    symbol: &str,
    arg_tys: &[MirTy],
    ret_ty: MirTy,
    ptr_ty: types::Type,
) -> Result<FuncId, String> {
    if let Some(&id) = cache.get(symbol) {
        return Ok(id);
    }
    let mut sig: Signature = module.make_signature();
    for &t in arg_tys {
        if let Some(ct) = cl_type(t, ptr_ty) {
            sig.params.push(AbiParam::new(ct));
        }
    }
    if let Some(rt) = cl_type(ret_ty, ptr_ty) {
        sig.returns.push(AbiParam::new(rt));
    }
    let id = module
        .declare_function(symbol, Linkage::Import, &sig)
        .map_err(|e| e.to_string())?;
    cache.insert(symbol.to_string(), id);
    Ok(id)
}

#[allow(clippy::too_many_arguments)]
fn emit_inst<M: Module>(
    module: &mut M,
    builder: &mut FunctionBuilder<'_>,
    inst: &MirInst,
    vars: &[Option<Variable>],
    func_ids: &IndexMap<String, FuncId>,
    rt_cache: &IndexMap<String, FuncId>,
    str_data: &[(DataId, usize)],
    ptr_ty: types::Type,
) {
    let use_v =
        |b: &mut FunctionBuilder<'_>, loc: LocalId| b.use_var(vars[loc.0 as usize].unwrap());
    let def_v = |b: &mut FunctionBuilder<'_>, loc: LocalId, val: Value| {
        if let Some(v) = vars[loc.0 as usize] {
            b.def_var(v, val);
        }
    };

    match inst {
        MirInst::ConstInt { dst, val } => {
            let v = builder.ins().iconst(types::I64, *val);
            def_v(builder, *dst, v);
        }
        MirInst::ConstFloat { dst, val } => {
            let v = builder.ins().f64const(*val);
            def_v(builder, *dst, v);
        }
        MirInst::ConstBool { dst, val } => {
            let v = builder.ins().iconst(types::I8, i64::from(*val));
            def_v(builder, *dst, v);
        }
        MirInst::ConstNull { dst } => {
            let v = builder.ins().iconst(ptr_ty, 0);
            def_v(builder, *dst, v);
        }
        MirInst::Copy { dst, src } => {
            let v = use_v(builder, *src);
            def_v(builder, *dst, v);
        }
        MirInst::Retain { src } => {
            let p = use_v(builder, *src);
            let fid = rt_cache["sci_retain"];
            let fref = module.declare_func_in_func(fid, builder.func);
            builder.ins().call(fref, &[p]);
        }
        MirInst::Release { src } => {
            let p = use_v(builder, *src);
            let fid = rt_cache["sci_release"];
            let fref = module.declare_func_in_func(fid, builder.func);
            builder.ins().call(fref, &[p]);
        }
        MirInst::Unary { dst, op, src } => {
            let x = use_v(builder, *src);
            let res = match op {
                MirUnaryOp::INeg => builder.ins().ineg(x),
                MirUnaryOp::FNeg => builder.ins().fneg(x),
                MirUnaryOp::Not => {
                    let one = builder.ins().iconst(types::I8, 1);
                    builder.ins().bxor(x, one)
                }
                MirUnaryOp::I2F => builder.ins().fcvt_from_sint(types::F64, x),
                MirUnaryOp::B2F => {
                    let ext = builder.ins().uextend(types::I64, x);
                    builder.ins().fcvt_from_sint(types::F64, ext)
                }
                MirUnaryOp::F2I => builder.ins().fcvt_to_sint_sat(types::I64, x),
                MirUnaryOp::Sqrt => builder.ins().sqrt(x),
                MirUnaryOp::Abs => builder.ins().fabs(x),
                MirUnaryOp::Sin
                | MirUnaryOp::Cos
                | MirUnaryOp::Tan
                | MirUnaryOp::Exp
                | MirUnaryOp::Ln => {
                    let sym = unary_rt_symbol(*op).unwrap();
                    let fid = rt_cache[sym];
                    let fref = module.declare_func_in_func(fid, builder.func);
                    let call = builder.ins().call(fref, &[x]);
                    builder.inst_results(call)[0]
                }
            };
            def_v(builder, *dst, res);
        }
        MirInst::Binary { dst, op, lhs, rhs } => {
            let l = use_v(builder, *lhs);
            let r = use_v(builder, *rhs);
            let res = match op {
                MirBinOp::IAdd => builder.ins().iadd(l, r),
                MirBinOp::ISub => builder.ins().isub(l, r),
                MirBinOp::IMul => builder.ins().imul(l, r),
                MirBinOp::IDiv => {
                    let fid = rt_cache["sci_idiv"];
                    let fref = module.declare_func_in_func(fid, builder.func);
                    let call = builder.ins().call(fref, &[l, r]);
                    builder.inst_results(call)[0]
                }
                MirBinOp::IRem => {
                    let fid = rt_cache["sci_irem"];
                    let fref = module.declare_func_in_func(fid, builder.func);
                    let call = builder.ins().call(fref, &[l, r]);
                    builder.inst_results(call)[0]
                }
                MirBinOp::FAdd => builder.ins().fadd(l, r),
                MirBinOp::FSub => builder.ins().fsub(l, r),
                MirBinOp::FMul => builder.ins().fmul(l, r),
                MirBinOp::FDiv => builder.ins().fdiv(l, r),
                MirBinOp::FPow => {
                    let fid = rt_cache["sci_pow"];
                    let fref = module.declare_func_in_func(fid, builder.func);
                    let call = builder.ins().call(fref, &[l, r]);
                    builder.inst_results(call)[0]
                }
                MirBinOp::IEq => builder.ins().icmp(IntCC::Equal, l, r),
                MirBinOp::INe => builder.ins().icmp(IntCC::NotEqual, l, r),
                MirBinOp::ILt => builder.ins().icmp(IntCC::SignedLessThan, l, r),
                MirBinOp::ILe => builder.ins().icmp(IntCC::SignedLessThanOrEqual, l, r),
                MirBinOp::IGt => builder.ins().icmp(IntCC::SignedGreaterThan, l, r),
                MirBinOp::IGe => builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, l, r),
                MirBinOp::FEq => builder.ins().fcmp(FloatCC::Equal, l, r),
                MirBinOp::FNe => builder.ins().fcmp(FloatCC::NotEqual, l, r),
                MirBinOp::FLt => builder.ins().fcmp(FloatCC::LessThan, l, r),
                MirBinOp::FLe => builder.ins().fcmp(FloatCC::LessThanOrEqual, l, r),
                MirBinOp::FGt => builder.ins().fcmp(FloatCC::GreaterThan, l, r),
                MirBinOp::FGe => builder.ins().fcmp(FloatCC::GreaterThanOrEqual, l, r),
                MirBinOp::And => builder.ins().band(l, r),
                MirBinOp::Or => builder.ins().bor(l, r),
            };
            def_v(builder, *dst, res);
        }
        MirInst::Call { dst, callee, args } => {
            if let Some(&fid) = func_ids.get(callee) {
                let fref = module.declare_func_in_func(fid, builder.func);
                let arg_vals: Vec<Value> = args.iter().map(|&a| use_v(builder, a)).collect();
                let call = builder.ins().call(fref, &arg_vals);
                if let Some(d) = dst {
                    if let Some(&res) = builder.inst_results(call).first() {
                        def_v(builder, *d, res);
                    }
                }
            }
        }
        MirInst::RuntimeCall {
            dst, symbol, args, ..
        } => {
            let fid = rt_cache[symbol];
            let fref = module.declare_func_in_func(fid, builder.func);
            let arg_vals: Vec<Value> = args.iter().map(|&a| use_v(builder, a)).collect();
            let call = builder.ins().call(fref, &arg_vals);
            if let Some(d) = dst {
                if let Some(&res) = builder.inst_results(call).first() {
                    def_v(builder, *d, res);
                }
            }
        }
        MirInst::PrintStr { str_id } => {
            let (did, len) = str_data[*str_id as usize];
            let gv = module.declare_data_in_func(did, builder.func);
            let ptr = builder.ins().global_value(ptr_ty, gv);
            let len_v = builder.ins().iconst(types::I64, len as i64);
            let fid = rt_cache["sci_print_str"];
            let fref = module.declare_func_in_func(fid, builder.func);
            builder.ins().call(fref, &[ptr, len_v]);
        }
        MirInst::RuntimeCallWithStr {
            dst,
            symbol,
            prefix_args,
            str_id,
            ..
        } => {
            let (did, len) = str_data[*str_id as usize];
            let gv = module.declare_data_in_func(did, builder.func);
            let ptr = builder.ins().global_value(ptr_ty, gv);
            let len_v = builder.ins().iconst(types::I64, len as i64);
            let mut arg_vals: Vec<Value> = prefix_args.iter().map(|&a| use_v(builder, a)).collect();
            arg_vals.push(ptr);
            arg_vals.push(len_v);
            let fid = rt_cache[symbol];
            let fref = module.declare_func_in_func(fid, builder.func);
            let call = builder.ins().call(fref, &arg_vals);
            if let Some(d) = dst {
                if let Some(&res) = builder.inst_results(call).first() {
                    def_v(builder, *d, res);
                }
            }
        }
        MirInst::FnAddr { dst, name } => {
            if let Some(&fid) = func_ids.get(name) {
                let fref = module.declare_func_in_func(fid, builder.func);
                let addr = builder.ins().func_addr(ptr_ty, fref);
                def_v(builder, *dst, addr);
            }
        }
        MirInst::ExternFnAddr { dst, symbol } => {
            let fid = rt_cache[symbol];
            let fref = module.declare_func_in_func(fid, builder.func);
            let addr = builder.ins().func_addr(ptr_ty, fref);
            def_v(builder, *dst, addr);
        }
    }
}
