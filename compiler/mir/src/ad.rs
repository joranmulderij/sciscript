//! General interprocedural compiler-native Forward-Mode Automatic Differentiation (JVP)
//! MIR pass supporting scalars, vectors, matrices, structs, enums, tuples, nested containers,
//! dense linear algebra, helper functions/methods, `ad.deriv`, `ad.value_and_deriv`,
//! `ad.grad`, `ad.value_and_grad`, and `ad.stop_grad`.

use std::collections::{HashSet, VecDeque};

use indexmap::IndexMap;
use sciscript_diag::{DiagBag, Diagnostic};
use sciscript_span::Span;

use crate::{
    for_each_use, inst_dst, BlockId, LocalId, MirBinOp, MirBlock, MirFunction, MirInst, MirTerm,
    MirTy, MirUnaryOp,
};

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum AdRequestKind {
    /// `ad.deriv(f, x)` -> `f__jvp(x: F64, dx: F64) -> F64`
    Deriv,
    /// `ad.value_and_deriv(f, x)` -> `f__jvp_pair(x: F64, dx: F64) -> Ptr (f64, f64)`
    ValueAndDeriv,
    /// `ad.grad(f, x)` -> `f__grad(x: Ptr) -> Ptr (SciVec)`
    Grad,
    /// `ad.value_and_grad(f, x)` -> `f__value_and_grad(x: Ptr) -> Ptr (f64, SciVec)`
    ValueAndGrad,
    /// `ad.value_and_grad(eval)` for `fn(Vec<float, _>) -> Eval` -> `eval__problem_vag(x: Ptr) -> Ptr (Eval)`
    ProblemValueAndGrad,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum JvpReturnMode {
    /// Return only the scalar tangent `F64` (top-level `ad.deriv` and inner `ad.grad` JVP).
    ScalarTangentOnly,
    /// Return `(primal, tangent)` as a 2-slot `SciTuple` for `F64`/`Ptr`, or raw return for `I64`/`Bool`/`RawPtr`/`Void`.
    Pair,
}

#[derive(Clone, Debug)]
struct JvpJob {
    fn_name: String,
    out_name: String,
    mode: JvpReturnMode,
    /// If true, only param 0 starts active (top-level `ad.deriv` / `ad.grad` entry points).
    /// If false, all `F64` and `Ptr` params start active (interprocedural helpers).
    only_param0_active: bool,
    call_span: Span,
}

/// Runs the worklist-based interprocedural Forward-Mode AD pass for all AD requests in a module.
pub fn run_ad_pass(
    functions: &mut Vec<MirFunction>,
    requests: Vec<(AdRequestKind, String, String, Span)>,
    diags: &mut DiagBag,
) {
    if requests.is_empty() {
        return;
    }

    let mut orig_map: IndexMap<String, MirFunction> = IndexMap::new();
    for f in functions.iter() {
        orig_map.insert(f.name.clone(), f.clone());
    }

    let mutated_params = compute_mutated_params(&orig_map);

    let mut worklist: VecDeque<JvpJob> = VecDeque::new();
    let mut scheduled: HashSet<String> = HashSet::new();
    let mut extra_wrappers: Vec<MirFunction> = Vec::new();

    for (kind, target_fn, out_name, call_span) in requests {
        let Some(orig) = orig_map.get(&target_fn) else {
            diags.push(
                Diagnostic::error(format!(
                    "cannot synthesize analytical derivative for `{target_fn}`: function body is not available in MIR"
                ))
                .with_code("E0211")
                .with_label(call_span, "no MIR body available for AD"),
            );
            continue;
        };

        match kind {
            AdRequestKind::Deriv => {
                if orig.params.len() != 1 || orig.params[0].1 != MirTy::F64 || orig.ret_ty != MirTy::F64 {
                    diags.push(
                        Diagnostic::error(format!(
                            "cannot synthesize analytical derivative for `{target_fn}`: `ad.deriv` requires `fn(float) -> float`"
                        ))
                        .with_code("E0211")
                        .with_label(call_span, "unsupported signature for `ad.deriv`"),
                    );
                    continue;
                }
                if scheduled.insert(out_name.clone()) {
                    worklist.push_back(JvpJob {
                        fn_name: target_fn,
                        out_name,
                        mode: JvpReturnMode::ScalarTangentOnly,
                        only_param0_active: true,
                        call_span,
                    });
                }
            }
            AdRequestKind::ValueAndDeriv => {
                if orig.params.len() != 1 || orig.params[0].1 != MirTy::F64 || orig.ret_ty != MirTy::F64 {
                    diags.push(
                        Diagnostic::error(format!(
                            "cannot synthesize analytical derivative for `{target_fn}`: `ad.value_and_deriv` requires `fn(float) -> float`"
                        ))
                        .with_code("E0211")
                        .with_label(call_span, "unsupported signature for `ad.value_and_deriv`"),
                    );
                    continue;
                }
                if scheduled.insert(out_name.clone()) {
                    worklist.push_back(JvpJob {
                        fn_name: target_fn,
                        out_name,
                        mode: JvpReturnMode::Pair,
                        only_param0_active: true,
                        call_span,
                    });
                }
            }
            AdRequestKind::Grad => {
                if orig.params.is_empty()
                    || orig.params[0].1 != MirTy::Ptr
                    || orig.ret_ty != MirTy::F64
                {
                    diags.push(
                        Diagnostic::error(format!(
                            "cannot synthesize analytical gradient for `{target_fn}`: `ad.grad` requires `fn(Vec<float, _>, ...) -> float`"
                        ))
                        .with_code("E0211")
                        .with_label(call_span, "unsupported signature for `ad.grad`"),
                    );
                    continue;
                }
                let inner_jvp = format!("{target_fn}__jvp");
                if scheduled.insert(inner_jvp.clone()) {
                    worklist.push_back(JvpJob {
                        fn_name: target_fn.clone(),
                        out_name: inner_jvp.clone(),
                        mode: JvpReturnMode::ScalarTangentOnly,
                        only_param0_active: true,
                        call_span,
                    });
                }
                let extra_param_tys: Vec<MirTy> =
                    orig.params.iter().skip(1).map(|&(_, ty)| ty).collect();
                if scheduled.insert(out_name.clone()) {
                    extra_wrappers.push(build_grad_wrapper(
                        &inner_jvp,
                        &out_name,
                        &extra_param_tys,
                    ));
                }
            }
            AdRequestKind::ValueAndGrad => {
                if orig.params.is_empty()
                    || orig.params[0].1 != MirTy::Ptr
                    || orig.ret_ty != MirTy::F64
                {
                    diags.push(
                        Diagnostic::error(format!(
                            "cannot synthesize analytical gradient for `{target_fn}`: `ad.value_and_grad` requires `fn(Vec<float, _>, ...) -> float`"
                        ))
                        .with_code("E0211")
                        .with_label(call_span, "unsupported signature for `ad.value_and_grad`"),
                    );
                    continue;
                }
                let inner_jvp_pair = format!("{target_fn}__jvp_pair");
                if scheduled.insert(inner_jvp_pair.clone()) {
                    worklist.push_back(JvpJob {
                        fn_name: target_fn.clone(),
                        out_name: inner_jvp_pair.clone(),
                        mode: JvpReturnMode::Pair,
                        only_param0_active: true,
                        call_span,
                    });
                }
                let extra_param_tys: Vec<MirTy> =
                    orig.params.iter().skip(1).map(|&(_, ty)| ty).collect();
                if scheduled.insert(out_name.clone()) {
                    extra_wrappers.push(build_value_and_grad_wrapper(
                        &target_fn,
                        &inner_jvp_pair,
                        &out_name,
                        &extra_param_tys,
                    ));
                }
            }
            AdRequestKind::ProblemValueAndGrad => {
                if orig.params.len() != 1
                    || orig.params[0].1 != MirTy::Ptr
                    || orig.ret_ty != MirTy::Ptr
                {
                    diags.push(
                        Diagnostic::error(format!(
                            "cannot synthesize analytical problem value+Jacobian for `{target_fn}`: requires `fn(Vec<float, _>) -> Eval`"
                        ))
                        .with_code("E0211")
                        .with_label(call_span, "unsupported signature for `ad.value_and_grad`"),
                    );
                    continue;
                }
                let inner_jvp_pair = format!("{target_fn}__jvp_pair");
                if scheduled.insert(inner_jvp_pair.clone()) {
                    worklist.push_back(JvpJob {
                        fn_name: target_fn.clone(),
                        out_name: inner_jvp_pair.clone(),
                        mode: JvpReturnMode::Pair,
                        only_param0_active: true,
                        call_span,
                    });
                }
                if scheduled.insert(out_name.clone()) {
                    extra_wrappers.push(build_problem_vag_wrapper(&inner_jvp_pair, &out_name));
                }
            }
        }
    }

    let mut synthesized: Vec<MirFunction> = Vec::new();
    while let Some(job) = worklist.pop_front() {
        let Some(orig) = orig_map.get(&job.fn_name) else {
            diags.push(
                Diagnostic::error(format!(
                    "cannot synthesize analytical derivative for `{}`: function body is not available in MIR",
                    job.fn_name
                ))
                .with_code("E0211")
                .with_label(job.call_span, "missing MIR body"),
            );
            continue;
        };

        let mut helper_deps: Vec<String> = Vec::new();
        match synthesize_jvp_function(
            orig,
            &job.out_name,
            job.mode,
            job.only_param0_active,
            &orig_map,
            &mutated_params,
            &mut helper_deps,
        ) {
            Ok(jvp_fn) => {
                synthesized.push(jvp_fn);
                for dep in helper_deps {
                    let dep_jvp = format!("{dep}__jvp_pair");
                    if scheduled.insert(dep_jvp.clone()) {
                        worklist.push_back(JvpJob {
                            fn_name: dep,
                            out_name: dep_jvp,
                            mode: JvpReturnMode::Pair,
                            only_param0_active: false,
                            call_span: job.call_span,
                        });
                    }
                }
            }
            Err(reason) => {
                diags.push(
                    Diagnostic::error(format!(
                        "cannot synthesize analytical derivative for `{}`: {reason}",
                        job.fn_name
                    ))
                    .with_code("E0211")
                    .with_label(job.call_span, "non-differentiable target"),
                );
            }
        }
    }

    functions.extend(synthesized);
    functions.extend(extra_wrappers);
}

/// Standalone single-function entry point preserved for unit tests and direct callers.
pub fn synthesize_forward_ad_checked(
    orig: &MirFunction,
    jvp_name: &str,
) -> Result<MirFunction, String> {
    if orig.params.len() != 1 {
        return Err(format!("expected 1 parameter, found {}", orig.params.len()));
    }
    let (_, p0_ty) = orig.params[0];
    if p0_ty != MirTy::F64 {
        return Err(format!(
            "parameter must be scalar float (`F64`), found `{p0_ty:?}`"
        ));
    }
    if orig.ret_ty != MirTy::F64 {
        return Err(format!(
            "return type must be scalar float (`F64`), found `{:?}`",
            orig.ret_ty
        ));
    }
    let mut orig_map = IndexMap::new();
    orig_map.insert(orig.name.clone(), orig.clone());
    let mutated_params = compute_mutated_params(&orig_map);
    let mut helper_deps = Vec::new();
    synthesize_jvp_function(
        orig,
        jvp_name,
        JvpReturnMode::ScalarTangentOnly,
        true,
        &orig_map,
        &mutated_params,
        &mut helper_deps,
    )
}

// ============================================================================
// Mutated-Parameter Interprocedural Analysis
// ============================================================================

fn is_ptr_mutating_runtime_sym(sym: &str) -> bool {
    matches!(
        sym,
        "sci_tuple_set_ptr"
            | "sci_tuple_set_f64"
            | "sci_tuple_set_i64"
            | "sci_tuple_set_bool"
            | "sci_tuple_set_raw_ptr"
            | "sci_vec_set"
            | "sci_vec_push"
            | "sci_vec_pop"
            | "sci_vec_extend"
            | "sci_vec_clear"
            | "sci_vec_insert"
            | "sci_vec_remove"
            | "sci_vec_reverse"
            | "sci_vec_slice_set"
            | "sci_vec_slice_set_scalar"
            | "sci_vec_scatter"
            | "sci_vec_scatter_scalar"
            | "sci_vec_mask_set"
            | "sci_vec_mask_set_scalar"
            | "sci_mat_set"
            | "sci_mat_submat_range_set"
            | "sci_mat_submat_range_set_scalar"
            | "sci_mat_row_range_set"
            | "sci_mat_row_range_set_scalar"
            | "sci_mat_col_range_set"
            | "sci_mat_col_range_set_scalar"
            | "sci_mat_scatter"
            | "sci_mat_scatter_scalar"
            | "sci_mat_scatter_row"
            | "sci_mat_scatter_row_scalar"
            | "sci_mat_scatter_col"
            | "sci_mat_scatter_col_scalar"
            | "sci_obj_vec_set"
            | "sci_obj_vec_push"
            | "sci_obj_vec_pop"
            | "sci_obj_vec_extend"
            | "sci_obj_vec_clear"
            | "sci_obj_vec_insert"
            | "sci_obj_vec_remove"
            | "sci_obj_vec_reverse"
            | "sci_obj_vec_slice_set"
            | "sci_obj_vec_scatter"
            | "sci_obj_vec_mask_set"
    )
}

fn compute_mutated_params(orig_map: &IndexMap<String, MirFunction>) -> IndexMap<String, HashSet<usize>> {
    let mut mutated: IndexMap<String, HashSet<usize>> = IndexMap::new();
    for name in orig_map.keys() {
        mutated.insert(name.clone(), HashSet::new());
    }

    loop {
        let mut changed = false;
        for (name, f) in orig_map {
            let mut mut_locals: HashSet<LocalId> = HashSet::new();
            // Seed with directly mutated locals
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match inst {
                        MirInst::VecSet { vec, .. } => {
                            mut_locals.insert(*vec);
                        }
                        MirInst::MatSet { mat, .. } => {
                            mut_locals.insert(*mat);
                        }
                        MirInst::TupleSetScalar { tup, ty: MirTy::F64, .. } => {
                            mut_locals.insert(*tup);
                        }
                        MirInst::RuntimeCall { symbol, args, .. }
                            if is_ptr_mutating_runtime_sym(symbol) =>
                        {
                            if let Some(&target) = args.first() {
                                mut_locals.insert(target);
                            }
                        }
                        MirInst::Call { callee, args, .. } => {
                            if let Some(callee_mut) = mutated.get(callee) {
                                for &p_idx in callee_mut {
                                    if let Some(&arg) = args.get(p_idx) {
                                        mut_locals.insert(arg);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            // Backward-propagate through aliases (`Copy`, `Select`, `TupleGetPtr`, `ObjVecGet`)
            loop {
                let before = mut_locals.len();
                for blk in &f.blocks {
                    for inst in &blk.insts {
                        match inst {
                            MirInst::Copy { dst, src } if mut_locals.contains(dst) => {
                                mut_locals.insert(*src);
                            }
                            MirInst::Select {
                                dst,
                                then_val,
                                else_val,
                                ..
                            } if mut_locals.contains(dst) => {
                                mut_locals.insert(*then_val);
                                mut_locals.insert(*else_val);
                            }
                            MirInst::TupleGetPtr { dst, tup, .. } if mut_locals.contains(dst) => {
                                mut_locals.insert(*tup);
                            }
                            MirInst::ObjVecGet { dst, vec, .. } if mut_locals.contains(dst) => {
                                mut_locals.insert(*vec);
                            }
                            _ => {}
                        }
                    }
                }
                if mut_locals.len() == before {
                    break;
                }
            }
            let entry = mutated.get_mut(name).unwrap();
            for (p_idx, &(pid, pty)) in f.params.iter().enumerate() {
                if pty == MirTy::Ptr && mut_locals.contains(&pid) && entry.insert(p_idx) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    mutated
}

// ============================================================================
// Activity & Mutable-Shadow Analysis
// ============================================================================

fn is_inactive_result_runtime_sym(sym: &str) -> bool {
    sym.starts_with("sci_print_")
        || sym.starts_with("sci_fmt_")
        || sym.starts_with("sci_str_")
        || matches!(
            sym,
            "sci_assert"
                | "sci_panic"
                | "sci_panic_static"
                | "sci_vec_eq"
                | "sci_mat_eq"
                | "sci_obj_vec_eq"
                | "sci_vec_len"
                | "sci_obj_vec_len"
                | "sci_mat_shape"
                | "sci_vec_cmp"
                | "sci_vec_cmp_scalar"
                | "sci_vec_cmp_scalar_lhs"
                | "sci_mat_cmp"
                | "sci_mat_cmp_scalar"
                | "sci_mat_cmp_scalar_lhs"
                | "sci_range_indices"
                | "sci_mask_to_indices"
                | "sci_live_objects"
                | "sci_ref_count"
                | "sci_extern_wrap"
                | "sci_extern_unwrap"
                | "sci_extern_take"
        )
}

fn analyze_activity(
    orig: &MirFunction,
    only_param0_active: bool,
    mutated_params: &IndexMap<String, HashSet<usize>>,
) -> (HashSet<LocalId>, HashSet<LocalId>) {
    let mut active: HashSet<LocalId> = HashSet::new();
    let mut mutated_ptrs: HashSet<LocalId> = HashSet::new();

    if only_param0_active {
        if let Some(&(p0, ty)) = orig.params.first() {
            if matches!(ty, MirTy::F64 | MirTy::Ptr) {
                active.insert(p0);
            }
        }
    } else {
        for &(pid, ty) in &orig.params {
            if matches!(ty, MirTy::F64 | MirTy::Ptr) {
                active.insert(pid);
            }
        }
    }

    loop {
        let before_a = active.len();
        let before_m = mutated_ptrs.len();
        for blk in &orig.blocks {
            for inst in &blk.insts {
                match inst {
                    MirInst::StopGrad { .. } => {
                        // Explicitly blocks activity from `src` to `dst`!
                    }
                    MirInst::Binary { op, .. }
                        if matches!(
                            op,
                            MirBinOp::IEq
                                | MirBinOp::INe
                                | MirBinOp::ILt
                                | MirBinOp::ILe
                                | MirBinOp::IGt
                                | MirBinOp::IGe
                                | MirBinOp::FEq
                                | MirBinOp::FNe
                                | MirBinOp::FLt
                                | MirBinOp::FLe
                                | MirBinOp::FGt
                                | MirBinOp::FGe
                                | MirBinOp::And
                                | MirBinOp::Or
                        ) => {}
                    MirInst::Unary {
                        op: MirUnaryOp::I2F | MirUnaryOp::B2F,
                        ..
                    } => {}
                    MirInst::VecLen { .. }
                    | MirInst::ObjVecLen { .. }
                    | MirInst::MatRows { .. }
                    | MirInst::MatCols { .. }
                    | MirInst::CheckEq { .. }
                    | MirInst::PrintStr { .. } => {}
                    MirInst::VecSet { vec, val, .. } => {
                        if active.contains(val) || active.contains(vec) {
                            active.insert(*vec);
                            mutated_ptrs.insert(*vec);
                        }
                    }
                    MirInst::MatSet { mat, val, .. } => {
                        if active.contains(val) || active.contains(mat) {
                            active.insert(*mat);
                            mutated_ptrs.insert(*mat);
                        }
                    }
                    MirInst::TupleSetScalar {
                        tup,
                        val,
                        ty: MirTy::F64,
                        ..
                    } => {
                        if active.contains(val) || active.contains(tup) {
                            active.insert(*tup);
                            mutated_ptrs.insert(*tup);
                        }
                    }
                    MirInst::RuntimeCall {
                        dst, symbol, args, ..
                    } => {
                        if is_ptr_mutating_runtime_sym(symbol) {
                            if let Some(&target) = args.first() {
                                if args.iter().any(|a| active.contains(a)) {
                                    active.insert(target);
                                    mutated_ptrs.insert(target);
                                    if let Some(d) = dst {
                                        active.insert(*d);
                                    }
                                }
                            }
                        } else if !is_inactive_result_runtime_sym(symbol) {
                            if args.iter().any(|a| active.contains(a)) {
                                if let Some(d) = dst {
                                    let dty = orig.locals[d.0 as usize];
                                    if matches!(dty, MirTy::F64 | MirTy::Ptr) {
                                        active.insert(*d);
                                    }
                                }
                            }
                        }
                    }
                    MirInst::Call { dst, callee, args } => {
                        let any_active = args.iter().any(|a| active.contains(a));
                        if any_active {
                            if let Some(d) = dst {
                                let dty = orig.locals[d.0 as usize];
                                if matches!(dty, MirTy::F64 | MirTy::Ptr) {
                                    active.insert(*d);
                                }
                            }
                            if let Some(cmut) = mutated_params.get(callee) {
                                for &p_idx in cmut {
                                    if let Some(&arg) = args.get(p_idx) {
                                        active.insert(arg);
                                        mutated_ptrs.insert(arg);
                                    }
                                }
                            }
                        }
                    }
                    MirInst::Copy { dst, src } => {
                        if active.contains(src) {
                            active.insert(*dst);
                        }
                        if mutated_ptrs.contains(dst) {
                            mutated_ptrs.insert(*src);
                            active.insert(*src);
                        }
                    }
                    MirInst::Select {
                        dst,
                        then_val,
                        else_val,
                        ..
                    } => {
                        if active.contains(then_val) || active.contains(else_val) {
                            active.insert(*dst);
                        }
                        if mutated_ptrs.contains(dst) {
                            mutated_ptrs.insert(*then_val);
                            mutated_ptrs.insert(*else_val);
                            active.insert(*then_val);
                            active.insert(*else_val);
                        }
                    }
                    _ => {
                        let mut uses_active = false;
                        for_each_use(inst, |u| {
                            if active.contains(&u) {
                                uses_active = true;
                            }
                        });
                        if uses_active {
                            if let Some(d) = inst_dst(inst) {
                                let dty = orig.locals[d.0 as usize];
                                if matches!(dty, MirTy::F64 | MirTy::Ptr) {
                                    active.insert(d);
                                }
                            }
                        }
                    }
                }
            }
        }
        if active.len() == before_a && mutated_ptrs.len() == before_m {
            break;
        }
    }

    (active, mutated_ptrs)
}

// ============================================================================
// Core JVP Function Synthesizer
// ============================================================================

fn inst_reads_local(inst: &MirInst, target: LocalId) -> bool {
    let mut found = false;
    for_each_use(inst, |u| {
        if u == target {
            found = true;
        }
    });
    found
}

fn replace_inst_dst(inst: &MirInst, new_dst: LocalId) -> MirInst {
    let mut cloned = inst.clone();
    match &mut cloned {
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
        | MirInst::Select { dst, .. } => *dst = new_dst,
        MirInst::Call { dst, .. }
        | MirInst::RuntimeCall { dst, .. }
        | MirInst::RuntimeCallWithStr { dst, .. } => *dst = Some(new_dst),
        MirInst::Retain { .. }
        | MirInst::Release { .. }
        | MirInst::PrintStr { .. }
        | MirInst::VecSet { .. }
        | MirInst::MatSet { .. }
        | MirInst::TupleSetScalar { .. }
        | MirInst::CheckEq { .. } => {}
    }
    cloned
}

fn jvp_pair_ret_ty(orig_ret_ty: MirTy) -> MirTy {
    match orig_ret_ty {
        MirTy::F64 | MirTy::Ptr => MirTy::Ptr,
        other => other,
    }
}

fn synthesize_jvp_function(
    orig: &MirFunction,
    out_name: &str,
    mode: JvpReturnMode,
    only_param0_active: bool,
    orig_map: &IndexMap<String, MirFunction>,
    mutated_params: &IndexMap<String, HashSet<usize>>,
    helper_deps: &mut Vec<String>,
) -> Result<MirFunction, String> {
    let (active, mutated_ptrs) = analyze_activity(orig, only_param0_active, mutated_params);

    let mut locals = orig.locals.clone();
    // Map each F64 or Ptr primal LocalId -> its shadow tangent LocalId (same MirTy!)
    let mut tangent_of: IndexMap<LocalId, LocalId> = IndexMap::new();
    for (idx, &ty) in orig.locals.iter().enumerate() {
        if matches!(ty, MirTy::F64 | MirTy::Ptr) {
            let d_id = LocalId(locals.len() as u32);
            locals.push(ty);
            tangent_of.insert(LocalId(idx as u32), d_id);
        }
    }

    // Build JVP parameter list:
    // - ScalarTangentOnly with 1 param: `(p0, dp0)`
    // - Pair (or multi-param): interleave `(p_i, dp_i)` for every `F64` / `Ptr` param, `p_i` for others.
    let mut params = Vec::new();
    for (i, &(pid, pty)) in orig.params.iter().enumerate() {
        params.push((pid, pty));
        let wants_tangent_param = if only_param0_active {
            i == 0 && matches!(pty, MirTy::F64 | MirTy::Ptr)
        } else {
            matches!(pty, MirTy::F64 | MirTy::Ptr)
        };
        if wants_tangent_param {
            let dp = tangent_of[&pid];
            params.push((dp, pty));
        }
    }

    let ret_ty = match mode {
        JvpReturnMode::ScalarTangentOnly => MirTy::F64,
        JvpReturnMode::Pair => jvp_pair_ret_ty(orig.ret_ty),
    };

    let alloc = |locals: &mut Vec<MirTy>, ty: MirTy| -> LocalId {
        let id = LocalId(locals.len() as u32);
        locals.push(ty);
        id
    };

    // Track locals directly loaded from numeric containers (`VecGet`/`MatGet`), because
    // `Vec<int>`/`Mat<int>` elements are stored as `f64` in `SciVec`/`SciMat` and unpacked
    // via `F2I` (genuine `float as int` casts are already rejected by `sciscript-ty`).
    let mut from_container_get: HashSet<LocalId> = HashSet::new();
    for blk in &orig.blocks {
        for inst in &blk.insts {
            match inst {
                MirInst::VecGet { dst, .. } | MirInst::MatGet { dst, .. } => {
                    from_container_get.insert(*dst);
                }
                _ => {}
            }
        }
    }

    let mut new_blocks = Vec::with_capacity(orig.blocks.len());

    for blk in &orig.blocks {
        let mut insts = Vec::new();
        // Initialize zero tangents for any extra inactive parameters (`i > 0` when `only_param0_active`).
        if blk.id == BlockId(0) && only_param0_active {
            for &(pid, pty) in orig.params.iter().skip(1) {
                if let Some(&dp) = tangent_of.get(&pid) {
                    match pty {
                        MirTy::F64 => {
                            insts.push(MirInst::ConstFloat { dst: dp, val: 0.0 });
                        }
                        MirTy::Ptr => {
                            if mutated_ptrs.contains(&pid) {
                                insts.push(MirInst::RuntimeCall {
                                    dst: Some(dp),
                                    symbol: "sci_ad_zero_like".into(),
                                    args: vec![pid],
                                    ret_ty: MirTy::Ptr,
                                });
                            } else {
                                insts.push(MirInst::ConstNull { dst: dp });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        for inst in &blk.insts {
            // Helper to get an F64 tangent (or allocate 0.0 if non-F64)
            let get_df = |loc: LocalId, locals: &mut Vec<MirTy>, insts: &mut Vec<MirInst>| -> LocalId {
                if let Some(&d) = tangent_of.get(&loc) {
                    if locals[d.0 as usize] == MirTy::F64 {
                        return d;
                    }
                }
                let z = alloc(locals, MirTy::F64);
                insts.push(MirInst::ConstFloat { dst: z, val: 0.0 });
                z
            };
            // Helper to get a Ptr tangent (or allocate null if not tracked)
            let get_dp = |loc: LocalId, locals: &mut Vec<MirTy>, insts: &mut Vec<MirInst>| -> LocalId {
                if let Some(&d) = tangent_of.get(&loc) {
                    if locals[d.0 as usize] == MirTy::Ptr {
                        return d;
                    }
                }
                let z = alloc(locals, MirTy::Ptr);
                insts.push(MirInst::ConstNull { dst: z });
                z
            };

            // Detect in-place aliasing (`dst` also read as an input of `inst`), e.g. `x = x * y`.
            // When aliased, evaluate primal into a fresh temp `eff_dst`, compute tangent into
            // `eff_ddst` using pre-mutation inputs, then copy both into `(orig_dst, orig_ddst)`.
            let orig_dst = inst_dst(inst);
            let aliased_dst = orig_dst.filter(|&d| {
                tangent_of.contains_key(&d) && inst_reads_local(inst, d)
            });

            // Special handling for `Call` (we replace the primal call with `callee__jvp_pair` when active)
            if let MirInst::Call { dst, callee, args } = inst {
                let any_arg_active = args.iter().any(|a| active.contains(a));
                if !any_arg_active {
                    insts.push(inst.clone());
                    if let Some(d) = dst {
                        if let Some(&dd) = tangent_of.get(d) {
                            match locals[dd.0 as usize] {
                                MirTy::F64 => {
                                    insts.push(MirInst::ConstFloat { dst: dd, val: 0.0 });
                                }
                                MirTy::Ptr => {
                                    if mutated_ptrs.contains(d) {
                                        insts.push(MirInst::RuntimeCall {
                                            dst: Some(dd),
                                            symbol: "sci_ad_zero_like".into(),
                                            args: vec![*d],
                                            ret_ty: MirTy::Ptr,
                                        });
                                    } else {
                                        insts.push(MirInst::ConstNull { dst: dd });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    continue;
                }

                let Some(callee_orig) = orig_map.get(callee) else {
                    return Err(format!(
                        "call to `{callee}` with a dependent argument has no analytical derivative"
                    ));
                };

                helper_deps.push(callee.clone());
                let callee_jvp = format!("{callee}__jvp_pair");

                let mut jvp_args = Vec::new();
                for (arg_idx, &a) in args.iter().enumerate() {
                    jvp_args.push(a);
                    let expected_ty = callee_orig
                        .params
                        .get(arg_idx)
                        .map(|&(_, t)| t)
                        .unwrap_or_else(|| orig.locals[a.0 as usize]);
                    match expected_ty {
                        MirTy::F64 => {
                            let da = get_df(a, &mut locals, &mut insts);
                            jvp_args.push(da);
                        }
                        MirTy::Ptr => {
                            let da = get_dp(a, &mut locals, &mut insts);
                            jvp_args.push(da);
                        }
                        _ => {}
                    }
                }

                match callee_orig.ret_ty {
                    MirTy::F64 => {
                        let pair_tmp = alloc(&mut locals, MirTy::Ptr);
                        insts.push(MirInst::Call {
                            dst: Some(pair_tmp),
                            callee: callee_jvp,
                            args: jvp_args,
                        });
                        if let Some(d) = dst {
                            insts.push(MirInst::TupleGetScalar {
                                dst: *d,
                                tup: pair_tmp,
                                idx: 0,
                                ty: MirTy::F64,
                            });
                            if let Some(&dd) = tangent_of.get(d) {
                                insts.push(MirInst::TupleGetScalar {
                                    dst: dd,
                                    tup: pair_tmp,
                                    idx: 1,
                                    ty: MirTy::F64,
                                });
                            }
                        }
                    }
                    MirTy::Ptr => {
                        let pair_tmp = alloc(&mut locals, MirTy::Ptr);
                        insts.push(MirInst::Call {
                            dst: Some(pair_tmp),
                            callee: callee_jvp,
                            args: jvp_args,
                        });
                        if let Some(d) = dst {
                            insts.push(MirInst::TupleGetPtr {
                                dst: *d,
                                tup: pair_tmp,
                                idx: 0,
                            });
                            if let Some(&dd) = tangent_of.get(d) {
                                insts.push(MirInst::TupleGetPtr {
                                    dst: dd,
                                    tup: pair_tmp,
                                    idx: 1,
                                });
                                if mutated_ptrs.contains(d) {
                                    let ensured = alloc(&mut locals, MirTy::Ptr);
                                    insts.push(MirInst::RuntimeCall {
                                        dst: Some(ensured),
                                        symbol: "sci_ad_ensure_shadow".into(),
                                        args: vec![*d, dd],
                                        ret_ty: MirTy::Ptr,
                                    });
                                    insts.push(MirInst::Copy {
                                        dst: dd,
                                        src: ensured,
                                    });
                                }
                            }
                        }
                    }
                    _ => {
                        insts.push(MirInst::Call {
                            dst: *dst,
                            callee: callee_jvp,
                            args: jvp_args,
                        });
                    }
                }
                continue;
            }

            // Special handling for in-place mutating `RuntimeCall`s: emit tangent update BEFORE
            // primal mutation so `*=`, `/=` read pre-mutation primal values!
            if let MirInst::RuntimeCall {
                dst,
                symbol,
                args,
                ..
            } = inst
            {
                if is_ptr_mutating_runtime_sym(symbol) {
                    emit_mutating_runtime_call_jvp(
                        symbol,
                        args,
                        *dst,
                        &tangent_of,
                        &mut locals,
                        &mut insts,
                        inst,
                        &active,
                        &mutated_ptrs,
                    )?;
                    continue;
                }
            }

            // For non-mutating instructions: if `dst` aliases an input, write primal to fresh temp
            let (eff_dst, eff_ddst) = if let Some(d) = aliased_dst {
                let ty = orig.locals[d.0 as usize];
                let p_tmp = alloc(&mut locals, ty);
                let d_tmp = alloc(&mut locals, ty);
                insts.push(replace_inst_dst(inst, p_tmp));
                (Some(p_tmp), Some(d_tmp))
            } else {
                insts.push(inst.clone());
                let dd = orig_dst.and_then(|d| tangent_of.get(&d).copied());
                (orig_dst, dd)
            };

            // Emit tangent propagation rule
            match inst {
                MirInst::ConstFloat { .. } => {
                    if let Some(ddst) = eff_ddst {
                        insts.push(MirInst::ConstFloat {
                            dst: ddst,
                            val: 0.0,
                        });
                    }
                }
                MirInst::ConstNull { .. } => {
                    if let Some(ddst) = eff_ddst {
                        insts.push(MirInst::ConstNull { dst: ddst });
                    }
                }
                MirInst::Copy { src, .. } => {
                    if let (Some(ddst), Some(&dsrc)) = (eff_ddst, tangent_of.get(src)) {
                        insts.push(MirInst::Copy {
                            dst: ddst,
                            src: dsrc,
                        });
                    }
                }
                MirInst::StopGrad { .. } => {
                    if let Some(ddst) = eff_ddst {
                        match locals[ddst.0 as usize] {
                            MirTy::F64 => {
                                insts.push(MirInst::ConstFloat {
                                    dst: ddst,
                                    val: 0.0,
                                });
                            }
                            MirTy::Ptr => {
                                if orig_dst.is_some_and(|d| mutated_ptrs.contains(&d)) {
                                    insts.push(MirInst::RuntimeCall {
                                        dst: Some(ddst),
                                        symbol: "sci_ad_zero_like".into(),
                                        args: vec![eff_dst.unwrap()],
                                        ret_ty: MirTy::Ptr,
                                    });
                                } else {
                                    insts.push(MirInst::ConstNull { dst: ddst });
                                }
                            }
                            _ => {}
                        }
                    }
                }
                MirInst::Select {
                    cond,
                    then_val,
                    else_val,
                    ..
                } => {
                    if let Some(ddst) = eff_ddst {
                        let dty = locals[ddst.0 as usize];
                        let dt = match dty {
                            MirTy::F64 => get_df(*then_val, &mut locals, &mut insts),
                            MirTy::Ptr => get_dp(*then_val, &mut locals, &mut insts),
                            _ => unreachable!(),
                        };
                        let de = match dty {
                            MirTy::F64 => get_df(*else_val, &mut locals, &mut insts),
                            MirTy::Ptr => get_dp(*else_val, &mut locals, &mut insts),
                            _ => unreachable!(),
                        };
                        insts.push(MirInst::Select {
                            dst: ddst,
                            cond: *cond,
                            then_val: dt,
                            else_val: de,
                        });
                    }
                }
                MirInst::Unary { op, src, .. } => {
                    if *op == MirUnaryOp::F2I
                        && active.contains(src)
                        && !from_container_get.contains(src)
                    {
                        return Err(
                            "converting a dependent float to `int` has no analytical derivative"
                                .to_string(),
                        );
                    }
                    if let Some(ddst) = eff_ddst {
                        let primal_out = eff_dst.unwrap();
                        if let Some(&dsrc) = tangent_of.get(src) {
                            emit_unary_jvp(
                                *op,
                                *src,
                                dsrc,
                                primal_out,
                                ddst,
                                active.contains(src),
                                &mut locals,
                                &mut insts,
                            )?;
                        } else {
                            insts.push(MirInst::ConstFloat {
                                dst: ddst,
                                val: 0.0,
                            });
                        }
                    }
                }
                MirInst::Binary { op, lhs, rhs, .. } => {
                    if let Some(ddst) = eff_ddst {
                        if let (Some(&dl), Some(&dr)) = (tangent_of.get(lhs), tangent_of.get(rhs)) {
                            emit_binary_jvp(
                                *op,
                                *lhs,
                                dl,
                                *rhs,
                                dr,
                                ddst,
                                active.contains(lhs) || active.contains(rhs),
                                &mut locals,
                                &mut insts,
                            )?;
                        } else {
                            insts.push(MirInst::ConstFloat {
                                dst: ddst,
                                val: 0.0,
                            });
                        }
                    }
                }
                MirInst::VecGet { vec, idx, .. } => {
                    if let Some(ddst) = eff_ddst {
                        if active.contains(vec) {
                            let dvec = get_dp(*vec, &mut locals, &mut insts);
                            insts.push(MirInst::RuntimeCall {
                                dst: Some(ddst),
                                symbol: "sci_ad_vec_get".into(),
                                args: vec![dvec, *idx],
                                ret_ty: MirTy::F64,
                            });
                        } else {
                            insts.push(MirInst::ConstFloat {
                                dst: ddst,
                                val: 0.0,
                            });
                        }
                    }
                }
                MirInst::VecSet { vec, idx, val } => {
                    if active.contains(vec) || active.contains(val) {
                        let dvec = get_dp(*vec, &mut locals, &mut insts);
                        let dval = get_df(*val, &mut locals, &mut insts);
                        insts.push(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_ad_vec_set".into(),
                            args: vec![dvec, *idx, dval],
                            ret_ty: MirTy::Void,
                        });
                    }
                }
                MirInst::MatGet { mat, row, col, .. } => {
                    if let Some(ddst) = eff_ddst {
                        if active.contains(mat) {
                            let dmat = get_dp(*mat, &mut locals, &mut insts);
                            insts.push(MirInst::RuntimeCall {
                                dst: Some(ddst),
                                symbol: "sci_ad_mat_get".into(),
                                args: vec![dmat, *row, *col],
                                ret_ty: MirTy::F64,
                            });
                        } else {
                            insts.push(MirInst::ConstFloat {
                                dst: ddst,
                                val: 0.0,
                            });
                        }
                    }
                }
                MirInst::MatSet { mat, row, col, val } => {
                    if active.contains(mat) || active.contains(val) {
                        let dmat = get_dp(*mat, &mut locals, &mut insts);
                        let dval = get_df(*val, &mut locals, &mut insts);
                        insts.push(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_ad_mat_set".into(),
                            args: vec![dmat, *row, *col, dval],
                            ret_ty: MirTy::Void,
                        });
                    }
                }
                MirInst::ObjVecGet { vec, idx, .. } => {
                    if let Some(ddst) = eff_ddst {
                        if active.contains(vec) {
                            let dvec = get_dp(*vec, &mut locals, &mut insts);
                            insts.push(MirInst::RuntimeCall {
                                dst: Some(ddst),
                                symbol: "sci_ad_obj_vec_get".into(),
                                args: vec![dvec, *idx],
                                ret_ty: MirTy::Ptr,
                            });
                        } else {
                            insts.push(MirInst::ConstNull { dst: ddst });
                        }
                    }
                }
                MirInst::TupleGetScalar { tup, idx, ty, .. } => {
                    if *ty == MirTy::F64 {
                        if let Some(ddst) = eff_ddst {
                            if active.contains(tup) {
                                let dtup = get_dp(*tup, &mut locals, &mut insts);
                                let idx_loc = alloc(&mut locals, MirTy::I64);
                                insts.push(MirInst::ConstInt {
                                    dst: idx_loc,
                                    val: *idx as i64,
                                });
                                insts.push(MirInst::RuntimeCall {
                                    dst: Some(ddst),
                                    symbol: "sci_ad_tuple_get_f64".into(),
                                    args: vec![dtup, idx_loc],
                                    ret_ty: MirTy::F64,
                                });
                            } else {
                                insts.push(MirInst::ConstFloat {
                                    dst: ddst,
                                    val: 0.0,
                                });
                            }
                        }
                    }
                }
                MirInst::TupleGetPtr { tup, idx, .. } => {
                    if let Some(ddst) = eff_ddst {
                        if active.contains(tup) {
                            let dtup = get_dp(*tup, &mut locals, &mut insts);
                            let idx_loc = alloc(&mut locals, MirTy::I64);
                            insts.push(MirInst::ConstInt {
                                dst: idx_loc,
                                val: *idx as i64,
                            });
                            insts.push(MirInst::RuntimeCall {
                                dst: Some(ddst),
                                symbol: "sci_ad_tuple_get_ptr".into(),
                                args: vec![dtup, idx_loc],
                                ret_ty: MirTy::Ptr,
                            });
                        } else {
                            insts.push(MirInst::ConstNull { dst: ddst });
                        }
                    }
                }
                MirInst::TupleSetScalar { tup, idx, val, ty } => {
                    if *ty == MirTy::F64 && (active.contains(tup) || active.contains(val)) {
                        let dtup = get_dp(*tup, &mut locals, &mut insts);
                        let dval = get_df(*val, &mut locals, &mut insts);
                        let idx_loc = alloc(&mut locals, MirTy::I64);
                        insts.push(MirInst::ConstInt {
                            dst: idx_loc,
                            val: *idx as i64,
                        });
                        insts.push(MirInst::RuntimeCall {
                            dst: None,
                            symbol: "sci_ad_tuple_set_f64".into(),
                            args: vec![dtup, idx_loc, dval],
                            ret_ty: MirTy::Void,
                        });
                    }
                }
                MirInst::RuntimeCall {
                    symbol,
                    args,
                    ret_ty: rty,
                    ..
                } => {
                    emit_runtime_call_jvp(
                        symbol,
                        args,
                        *rty,
                        eff_dst,
                        eff_ddst,
                        orig_dst.is_some_and(|d| mutated_ptrs.contains(&d)),
                        &active,
                        &tangent_of,
                        &mut locals,
                        &mut insts,
                    )?;
                }
                MirInst::RuntimeCallWithStr {
                    symbol,
                    prefix_args,
                    ..
                } => {
                    if let Some(ddst) = eff_ddst {
                        if is_inactive_result_runtime_sym(symbol) {
                            match locals[ddst.0 as usize] {
                                MirTy::F64 => insts.push(MirInst::ConstFloat { dst: ddst, val: 0.0 }),
                                MirTy::Ptr => insts.push(MirInst::ConstNull { dst: ddst }),
                                _ => {}
                            }
                        } else if prefix_args.iter().any(|a| active.contains(a)) {
                            return Err(format!(
                                "runtime function `{symbol}` has no analytical derivative"
                            ));
                        } else {
                            match locals[ddst.0 as usize] {
                                MirTy::F64 => insts.push(MirInst::ConstFloat { dst: ddst, val: 0.0 }),
                                MirTy::Ptr => insts.push(MirInst::ConstNull { dst: ddst }),
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }

            // If `orig_dst` is a `Ptr` that gets mutated later (and wasn't already guaranteed non-null),
            // ensure its shadow container is allocated.
            let already_ensured = matches!(
                inst,
                MirInst::Copy { .. } | MirInst::StopGrad { .. }
            ) || matches!(
                inst,
                MirInst::RuntimeCall { symbol, .. } if matches!(
                    symbol.as_str(),
                    "sci_vec_new"
                        | "sci_vec_ones"
                        | "sci_mat_new"
                        | "sci_mat_ones"
                        | "sci_mat_eye"
                        | "sci_tuple_new"
                        | "sci_obj_vec_new"
                        | "sci_copy"
                        | "sci_deepcopy"
                        | "sci_vec_copy"
                        | "sci_mat_copy"
                )
            );
            if let (Some(od), Some(ed), Some(edd)) = (orig_dst, eff_dst, eff_ddst) {
                if locals[edd.0 as usize] == MirTy::Ptr
                    && mutated_ptrs.contains(&od)
                    && !already_ensured
                {
                    let ensured = alloc(&mut locals, MirTy::Ptr);
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(ensured),
                        symbol: "sci_ad_ensure_shadow".into(),
                        args: vec![ed, edd],
                        ret_ty: MirTy::Ptr,
                    });
                    insts.push(MirInst::Copy {
                        dst: edd,
                        src: ensured,
                    });
                }
            }

            // Commit aliased temps back to `(orig_dst, orig_ddst)`
            if let (Some(od), Some(ed), Some(edd)) = (aliased_dst, eff_dst, eff_ddst) {
                insts.push(MirInst::Copy { dst: od, src: ed });
                if let Some(&orig_dd) = tangent_of.get(&od) {
                    insts.push(MirInst::Copy {
                        dst: orig_dd,
                        src: edd,
                    });
                }
            }
        }

        // Transform block terminator according to `mode`
        let term = match (&blk.term, mode) {
            (MirTerm::Return(Some(rv)), JvpReturnMode::ScalarTangentOnly) => {
                let drv = tangent_of.get(rv).copied().unwrap_or_else(|| {
                    let z = alloc(&mut locals, MirTy::F64);
                    insts.push(MirInst::ConstFloat { dst: z, val: 0.0 });
                    z
                });
                MirTerm::Return(Some(drv))
            }
            (MirTerm::Return(Some(rv)), JvpReturnMode::Pair) => match orig.ret_ty {
                MirTy::F64 => {
                    let drv = tangent_of.get(rv).copied().unwrap_or_else(|| {
                        let z = alloc(&mut locals, MirTy::F64);
                        insts.push(MirInst::ConstFloat { dst: z, val: 0.0 });
                        z
                    });
                    let two = alloc(&mut locals, MirTy::I64);
                    insts.push(MirInst::ConstInt { dst: two, val: 2 });
                    let tup = alloc(&mut locals, MirTy::Ptr);
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(tup),
                        symbol: "sci_tuple_new".into(),
                        args: vec![two],
                        ret_ty: MirTy::Ptr,
                    });
                    insts.push(MirInst::TupleSetScalar {
                        tup,
                        idx: 0,
                        val: *rv,
                        ty: MirTy::F64,
                    });
                    insts.push(MirInst::TupleSetScalar {
                        tup,
                        idx: 1,
                        val: drv,
                        ty: MirTy::F64,
                    });
                    MirTerm::Return(Some(tup))
                }
                MirTy::Ptr => {
                    let drv = tangent_of.get(rv).copied().unwrap_or_else(|| {
                        let z = alloc(&mut locals, MirTy::Ptr);
                        insts.push(MirInst::ConstNull { dst: z });
                        z
                    });
                    let two = alloc(&mut locals, MirTy::I64);
                    insts.push(MirInst::ConstInt { dst: two, val: 2 });
                    let tup = alloc(&mut locals, MirTy::Ptr);
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(tup),
                        symbol: "sci_tuple_new".into(),
                        args: vec![two],
                        ret_ty: MirTy::Ptr,
                    });
                    let i0 = alloc(&mut locals, MirTy::I64);
                    insts.push(MirInst::ConstInt { dst: i0, val: 0 });
                    insts.push(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_tuple_set_ptr".into(),
                        args: vec![tup, i0, *rv],
                        ret_ty: MirTy::Void,
                    });
                    let i1 = alloc(&mut locals, MirTy::I64);
                    insts.push(MirInst::ConstInt { dst: i1, val: 1 });
                    insts.push(MirInst::RuntimeCall {
                        dst: None,
                        symbol: "sci_tuple_set_ptr".into(),
                        args: vec![tup, i1, drv],
                        ret_ty: MirTy::Void,
                    });
                    MirTerm::Return(Some(tup))
                }
                _ => MirTerm::Return(Some(*rv)),
            },
            (other, _) => other.clone(),
        };

        new_blocks.push(MirBlock {
            id: blk.id,
            insts,
            term,
        });
    }

    Ok(MirFunction {
        name: out_name.to_string(),
        params,
        ret_ty,
        locals,
        blocks: new_blocks,
        is_exported: false,
        is_test: false,
    })
}

// ============================================================================
// Scalar Unary / Binary JVP Rules
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn emit_unary_jvp(
    op: MirUnaryOp,
    src: LocalId,
    dsrc: LocalId,
    primal_out: LocalId,
    ddst: LocalId,
    src_active: bool,
    locals: &mut Vec<MirTy>,
    insts: &mut Vec<MirInst>,
) -> Result<(), String> {
    let mut alloc = |ty: MirTy| -> LocalId {
        let id = LocalId(locals.len() as u32);
        locals.push(ty);
        id
    };
    match op {
        MirUnaryOp::FNeg => {
            insts.push(MirInst::Unary {
                dst: ddst,
                op: MirUnaryOp::FNeg,
                src: dsrc,
            });
        }
        MirUnaryOp::Sin => {
            let c = alloc(MirTy::F64);
            insts.push(MirInst::Unary {
                dst: c,
                op: MirUnaryOp::Cos,
                src,
            });
            insts.push(MirInst::Binary {
                dst: ddst,
                op: MirBinOp::FMul,
                lhs: c,
                rhs: dsrc,
            });
        }
        MirUnaryOp::Cos => {
            let s = alloc(MirTy::F64);
            let ns = alloc(MirTy::F64);
            insts.push(MirInst::Unary {
                dst: s,
                op: MirUnaryOp::Sin,
                src,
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
            insts.push(MirInst::Binary {
                dst: ddst,
                op: MirBinOp::FMul,
                lhs: primal_out,
                rhs: dsrc,
            });
        }
        MirUnaryOp::Ln => {
            insts.push(MirInst::Binary {
                dst: ddst,
                op: MirBinOp::FDiv,
                lhs: dsrc,
                rhs: src,
            });
        }
        MirUnaryOp::Sqrt => {
            let two = alloc(MirTy::F64);
            let denom = alloc(MirTy::F64);
            insts.push(MirInst::ConstFloat { dst: two, val: 2.0 });
            insts.push(MirInst::Binary {
                dst: denom,
                op: MirBinOp::FMul,
                lhs: two,
                rhs: primal_out,
            });
            insts.push(MirInst::Binary {
                dst: ddst,
                op: MirBinOp::FDiv,
                lhs: dsrc,
                rhs: denom,
            });
        }
        MirUnaryOp::Tan => {
            let c = alloc(MirTy::F64);
            let c2 = alloc(MirTy::F64);
            insts.push(MirInst::Unary {
                dst: c,
                op: MirUnaryOp::Cos,
                src,
            });
            insts.push(MirInst::Binary {
                dst: c2,
                op: MirBinOp::FMul,
                lhs: c,
                rhs: c,
            });
            insts.push(MirInst::Binary {
                dst: ddst,
                op: MirBinOp::FDiv,
                lhs: dsrc,
                rhs: c2,
            });
        }
        MirUnaryOp::Abs => {
            let zero = alloc(MirTy::F64);
            insts.push(MirInst::ConstFloat {
                dst: zero,
                val: 0.0,
            });
            let neg_du = alloc(MirTy::F64);
            insts.push(MirInst::Unary {
                dst: neg_du,
                op: MirUnaryOp::FNeg,
                src: dsrc,
            });
            let is_lt = alloc(MirTy::Bool);
            insts.push(MirInst::Binary {
                dst: is_lt,
                op: MirBinOp::FLt,
                lhs: src,
                rhs: zero,
            });
            let s1 = alloc(MirTy::F64);
            insts.push(MirInst::Select {
                dst: s1,
                cond: is_lt,
                then_val: neg_du,
                else_val: zero,
            });
            let is_gt = alloc(MirTy::Bool);
            insts.push(MirInst::Binary {
                dst: is_gt,
                op: MirBinOp::FGt,
                lhs: src,
                rhs: zero,
            });
            insts.push(MirInst::Select {
                dst: ddst,
                cond: is_gt,
                then_val: dsrc,
                else_val: s1,
            });
        }
        _ => {
            if src_active {
                return Err(format!(
                    "unary operation `{op:?}` has no analytical derivative"
                ));
            }
            insts.push(MirInst::ConstFloat {
                dst: ddst,
                val: 0.0,
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_binary_jvp(
    op: MirBinOp,
    lhs: LocalId,
    dl: LocalId,
    rhs: LocalId,
    dr: LocalId,
    ddst: LocalId,
    is_active: bool,
    locals: &mut Vec<MirTy>,
    insts: &mut Vec<MirInst>,
) -> Result<(), String> {
    let mut alloc = |ty: MirTy| -> LocalId {
        let id = LocalId(locals.len() as u32);
        locals.push(ty);
        id
    };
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
            let t1 = alloc(MirTy::F64);
            let t2 = alloc(MirTy::F64);
            insts.push(MirInst::Binary {
                dst: t1,
                op: MirBinOp::FMul,
                lhs,
                rhs: dr,
            });
            insts.push(MirInst::Binary {
                dst: t2,
                op: MirBinOp::FMul,
                lhs: dl,
                rhs,
            });
            insts.push(MirInst::Binary {
                dst: ddst,
                op: MirBinOp::FAdd,
                lhs: t1,
                rhs: t2,
            });
        }
        MirBinOp::FDiv => {
            let t1 = alloc(MirTy::F64);
            let t2 = alloc(MirTy::F64);
            let num = alloc(MirTy::F64);
            let den = alloc(MirTy::F64);
            insts.push(MirInst::Binary {
                dst: t1,
                op: MirBinOp::FMul,
                lhs: dl,
                rhs,
            });
            insts.push(MirInst::Binary {
                dst: t2,
                op: MirBinOp::FMul,
                lhs,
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
                lhs: rhs,
                rhs,
            });
            insts.push(MirInst::Binary {
                dst: ddst,
                op: MirBinOp::FDiv,
                lhs: num,
                rhs: den,
            });
        }
        MirBinOp::FPow => {
            insts.push(MirInst::RuntimeCall {
                dst: Some(ddst),
                symbol: "sci_ad_pow_deriv".into(),
                args: vec![lhs, dl, rhs, dr],
                ret_ty: MirTy::F64,
            });
        }
        MirBinOp::FMin => {
            let lt = alloc(MirTy::Bool);
            insts.push(MirInst::Binary {
                dst: lt,
                op: MirBinOp::FLt,
                lhs,
                rhs,
            });
            insts.push(MirInst::Select {
                dst: ddst,
                cond: lt,
                then_val: dl,
                else_val: dr,
            });
        }
        MirBinOp::FMax => {
            let gt = alloc(MirTy::Bool);
            insts.push(MirInst::Binary {
                dst: gt,
                op: MirBinOp::FGt,
                lhs,
                rhs,
            });
            insts.push(MirInst::Select {
                dst: ddst,
                cond: gt,
                then_val: dl,
                else_val: dr,
            });
        }
        _ => {
            if is_active {
                return Err(format!(
                    "binary operation `{op:?}` has no analytical derivative"
                ));
            }
            insts.push(MirInst::ConstFloat {
                dst: ddst,
                val: 0.0,
            });
        }
    }
    Ok(())
}

// ============================================================================
// Runtime Call JVP Rules (Mutators & Pure Runtime Functions)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn emit_mutating_runtime_call_jvp(
    symbol: &str,
    args: &[LocalId],
    dst: Option<LocalId>,
    tangent_of: &IndexMap<LocalId, LocalId>,
    locals: &mut Vec<MirTy>,
    insts: &mut Vec<MirInst>,
    primal_inst: &MirInst,
    active: &HashSet<LocalId>,
    mutated_ptrs: &HashSet<LocalId>,
) -> Result<(), String> {
    let any_active = args.iter().any(|a| active.contains(a));
    if !any_active {
        insts.push(primal_inst.clone());
        if let Some(d) = dst {
            if let Some(&dd) = tangent_of.get(&d) {
                match locals[dd.0 as usize] {
                    MirTy::F64 => insts.push(MirInst::ConstFloat { dst: dd, val: 0.0 }),
                    MirTy::Ptr => insts.push(MirInst::ConstNull { dst: dd }),
                    _ => {}
                }
            }
        }
        return Ok(());
    }

    let get_df = |loc: LocalId, locals: &mut Vec<MirTy>, insts: &mut Vec<MirInst>| -> LocalId {
        if let Some(&d) = tangent_of.get(&loc) {
            if locals[d.0 as usize] == MirTy::F64 {
                return d;
            }
        }
        let z = LocalId(locals.len() as u32);
        locals.push(MirTy::F64);
        insts.push(MirInst::ConstFloat { dst: z, val: 0.0 });
        z
    };
    let get_dp = |loc: LocalId, locals: &mut Vec<MirTy>, insts: &mut Vec<MirInst>| -> LocalId {
        if let Some(&d) = tangent_of.get(&loc) {
            if locals[d.0 as usize] == MirTy::Ptr {
                return d;
            }
        }
        let z = LocalId(locals.len() as u32);
        locals.push(MirTy::Ptr);
        insts.push(MirInst::ConstNull { dst: z });
        z
    };

    // Emit tangent mutation BEFORE primal mutation so compound assignments (`*=`, `/=`)
    // observe the pre-mutation primal values in `args[0]`!
    let dd = dst.and_then(|d| tangent_of.get(&d).copied());
    match symbol {
        "sci_tuple_set_ptr" => {
            let dt = get_dp(args[0], locals, insts);
            let dv = get_dp(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_tuple_set_ptr".into(),
                args: vec![dt, args[1], dv],
                ret_ty: MirTy::Void,
            });
        }
        "sci_tuple_set_f64" => {
            let dt = get_dp(args[0], locals, insts);
            let dv = get_df(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_tuple_set_f64".into(),
                args: vec![dt, args[1], dv],
                ret_ty: MirTy::Void,
            });
        }
        "sci_tuple_set_i64" | "sci_tuple_set_bool" | "sci_tuple_set_raw_ptr" => {
            // Non-differentiable slot types: no tangent update needed.
        }
        "sci_vec_set" => {
            let dv = get_dp(args[0], locals, insts);
            let dval = get_df(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_set".into(),
                args: vec![dv, args[1], dval],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_push" => {
            let dv = get_dp(args[0], locals, insts);
            let dval = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_push".into(),
                args: vec![dv, dval],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_pop" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: dd,
                symbol: "sci_ad_vec_pop".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_extend" => {
            let ddst = get_dp(args[0], locals, insts);
            let dsrc = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_extend".into(),
                args: vec![ddst, args[1], dsrc],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_clear" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_clear".into(),
                args: vec![dv],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_insert" => {
            let dv = get_dp(args[0], locals, insts);
            let dval = get_df(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_insert".into(),
                args: vec![dv, args[1], dval],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_remove" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: dd,
                symbol: "sci_ad_vec_remove".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::F64,
            });
        }
        "sci_vec_reverse" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_reverse".into(),
                args: vec![dv],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_slice_set" => {
            // (v, start, hs, end, he, inc, rhs, op)
            let dv = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[6], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_slice_set".into(),
                args: vec![
                    args[0], dv, args[1], args[2], args[3], args[4], args[5], args[6], drhs,
                    args[7],
                ],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_slice_set_scalar" => {
            // (v, start, hs, end, he, inc, val, op)
            let dv = get_dp(args[0], locals, insts);
            let dval = get_df(args[6], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_slice_set_scalar".into(),
                args: vec![
                    args[0], dv, args[1], args[2], args[3], args[4], args[5], args[6], dval,
                    args[7],
                ],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_scatter" => {
            // (v, idxs, rhs, op)
            let dv = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_scatter".into(),
                args: vec![args[0], dv, args[1], args[2], drhs, args[3]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_scatter_scalar" => {
            // (v, idxs, val, op)
            let dv = get_dp(args[0], locals, insts);
            let dval = get_df(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_scatter_scalar".into(),
                args: vec![args[0], dv, args[1], args[2], dval, args[3]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_mask_set" => {
            // (v, mask, rhs, op)
            let dv = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_mask_set".into(),
                args: vec![args[0], dv, args[1], args[2], drhs, args[3]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_vec_mask_set_scalar" => {
            // (v, mask, val, op)
            let dv = get_dp(args[0], locals, insts);
            let dval = get_df(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_vec_mask_set_scalar".into(),
                args: vec![args[0], dv, args[1], args[2], dval, args[3]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_set" => {
            let dm = get_dp(args[0], locals, insts);
            let dval = get_df(args[3], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_set".into(),
                args: vec![dm, args[1], args[2], dval],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_submat_range_set" => {
            // (m, r0, hr0, r1, hr1, rinc, c0, hc0, c1, hc1, cinc, rhs, op)
            let dm = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[11], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_submat_range_set".into(),
                args: vec![
                    args[0], dm, args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                    args[8], args[9], args[10], args[11], drhs, args[12],
                ],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_submat_range_set_scalar" => {
            let dm = get_dp(args[0], locals, insts);
            let dval = get_df(args[11], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_submat_range_set_scalar".into(),
                args: vec![
                    args[0], dm, args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                    args[8], args[9], args[10], args[11], dval, args[12],
                ],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_row_range_set" => {
            // (m, row, c0, hc0, c1, hc1, cinc, rhs, op)
            let dm = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[7], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_row_range_set".into(),
                args: vec![
                    args[0], dm, args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                    drhs, args[8],
                ],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_row_range_set_scalar" => {
            let dm = get_dp(args[0], locals, insts);
            let dval = get_df(args[7], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_row_range_set_scalar".into(),
                args: vec![
                    args[0], dm, args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                    dval, args[8],
                ],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_col_range_set" => {
            // (m, r0, hr0, r1, hr1, rinc, col, rhs, op)
            let dm = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[7], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_col_range_set".into(),
                args: vec![
                    args[0], dm, args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                    drhs, args[8],
                ],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_col_range_set_scalar" => {
            let dm = get_dp(args[0], locals, insts);
            let dval = get_df(args[7], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_col_range_set_scalar".into(),
                args: vec![
                    args[0], dm, args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                    dval, args[8],
                ],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_scatter" => {
            // (m, rows, cols, rhs, op)
            let dm = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[3], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_scatter".into(),
                args: vec![args[0], dm, args[1], args[2], args[3], drhs, args[4]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_scatter_scalar" => {
            let dm = get_dp(args[0], locals, insts);
            let dval = get_df(args[3], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_scatter_scalar".into(),
                args: vec![args[0], dm, args[1], args[2], args[3], dval, args[4]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_scatter_row" => {
            // (m, row, cols, rhs, op)
            let dm = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[3], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_scatter_row".into(),
                args: vec![args[0], dm, args[1], args[2], args[3], drhs, args[4]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_scatter_row_scalar" => {
            let dm = get_dp(args[0], locals, insts);
            let dval = get_df(args[3], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_scatter_row_scalar".into(),
                args: vec![args[0], dm, args[1], args[2], args[3], dval, args[4]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_scatter_col" => {
            // (m, rows, col, rhs, op)
            let dm = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[3], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_scatter_col".into(),
                args: vec![args[0], dm, args[1], args[2], args[3], drhs, args[4]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_mat_scatter_col_scalar" => {
            let dm = get_dp(args[0], locals, insts);
            let dval = get_df(args[3], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_mat_scatter_col_scalar".into(),
                args: vec![args[0], dm, args[1], args[2], args[3], dval, args[4]],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_set" => {
            let dv = get_dp(args[0], locals, insts);
            let dval = get_dp(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_set".into(),
                args: vec![dv, args[1], dval],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_push" => {
            let dv = get_dp(args[0], locals, insts);
            let dval = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_push".into(),
                args: vec![dv, dval],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_pop" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: dd,
                symbol: "sci_ad_obj_vec_pop".into(),
                args: vec![dv],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_obj_vec_extend" => {
            let ddst = get_dp(args[0], locals, insts);
            let dsrc = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_extend".into(),
                args: vec![ddst, args[1], dsrc],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_clear" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_clear".into(),
                args: vec![dv],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_insert" => {
            let dv = get_dp(args[0], locals, insts);
            let dval = get_dp(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_insert".into(),
                args: vec![dv, args[1], dval],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_remove" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: dd,
                symbol: "sci_ad_obj_vec_remove".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_obj_vec_reverse" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_reverse".into(),
                args: vec![dv],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_slice_set" => {
            // (v, start, hs, end, he, inc, rhs)
            let dv = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[6], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_slice_set".into(),
                args: vec![dv, args[1], args[2], args[3], args[4], args[5], args[6], drhs],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_scatter" => {
            // (v, idxs, rhs)
            let dv = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_scatter".into(),
                args: vec![dv, args[1], args[2], drhs],
                ret_ty: MirTy::Void,
            });
        }
        "sci_obj_vec_mask_set" => {
            // (v, mask, rhs)
            let dv = get_dp(args[0], locals, insts);
            let drhs = get_dp(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_ad_obj_vec_mask_set".into(),
                args: vec![dv, args[1], args[2], drhs],
                ret_ty: MirTy::Void,
            });
        }
        _ => {
            return Err(format!(
                "mutating runtime function `{symbol}` has no analytical derivative"
            ));
        }
    }

    // Emit the primal mutation AFTER tangent mutation
    insts.push(primal_inst.clone());

    // If `dst` is a mutated ptr (e.g. `sci_obj_vec_remove`), ensure shadow if needed
    if let (Some(d), Some(ddst)) = (dst, dd) {
        if locals[ddst.0 as usize] == MirTy::Ptr && mutated_ptrs.contains(&d) {
            let ensured = LocalId(locals.len() as u32);
            locals.push(MirTy::Ptr);
            insts.push(MirInst::RuntimeCall {
                dst: Some(ensured),
                symbol: "sci_ad_ensure_shadow".into(),
                args: vec![d, ddst],
                ret_ty: MirTy::Ptr,
            });
            insts.push(MirInst::Copy {
                dst: ddst,
                src: ensured,
            });
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_runtime_call_jvp(
    symbol: &str,
    args: &[LocalId],
    ret_ty: MirTy,
    primal_out: Option<LocalId>,
    ddst: Option<LocalId>,
    needs_mutable_shadow: bool,
    active: &HashSet<LocalId>,
    tangent_of: &IndexMap<LocalId, LocalId>,
    locals: &mut Vec<MirTy>,
    insts: &mut Vec<MirInst>,
) -> Result<(), String> {
    let alloc = |locals: &mut Vec<MirTy>, ty: MirTy| -> LocalId {
        let id = LocalId(locals.len() as u32);
        locals.push(ty);
        id
    };
    let get_df = |loc: LocalId, locals: &mut Vec<MirTy>, insts: &mut Vec<MirInst>| -> LocalId {
        if let Some(&d) = tangent_of.get(&loc) {
            if locals[d.0 as usize] == MirTy::F64 {
                return d;
            }
        }
        let z = alloc(locals, MirTy::F64);
        insts.push(MirInst::ConstFloat { dst: z, val: 0.0 });
        z
    };
    let get_dp = |loc: LocalId, locals: &mut Vec<MirTy>, insts: &mut Vec<MirInst>| -> LocalId {
        if let Some(&d) = tangent_of.get(&loc) {
            if locals[d.0 as usize] == MirTy::Ptr {
                return d;
            }
        }
        let z = alloc(locals, MirTy::Ptr);
        insts.push(MirInst::ConstNull { dst: z });
        z
    };

    // Container constructors: eagerly allocate matching zero shadow when `needs_mutable_shadow`
    match symbol {
        "sci_vec_new" | "sci_vec_ones" => {
            if let Some(dd) = ddst {
                if needs_mutable_shadow {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_vec_new".into(),
                        args: vec![args[0]],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::ConstNull { dst: dd });
                }
            }
            return Ok(());
        }
        "sci_mat_new" | "sci_mat_ones" => {
            if let Some(dd) = ddst {
                if needs_mutable_shadow {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_mat_new".into(),
                        args: vec![args[0], args[1]],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::ConstNull { dst: dd });
                }
            }
            return Ok(());
        }
        "sci_mat_eye" => {
            if let Some(dd) = ddst {
                if needs_mutable_shadow {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_mat_new".into(),
                        args: vec![args[0], args[0]],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::ConstNull { dst: dd });
                }
            }
            return Ok(());
        }
        "sci_tuple_new" => {
            if let Some(dd) = ddst {
                if needs_mutable_shadow {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_tuple_new".into(),
                        args: vec![args[0]],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::ConstNull { dst: dd });
                }
            }
            return Ok(());
        }
        "sci_obj_vec_new" => {
            if let Some(dd) = ddst {
                if needs_mutable_shadow {
                    let one_rc = alloc(locals, MirTy::Bool);
                    insts.push(MirInst::ConstBool {
                        dst: one_rc,
                        val: true,
                    });
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_obj_vec_new".into(),
                        args: vec![args[0], one_rc],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::ConstNull { dst: dd });
                }
            }
            return Ok(());
        }
        "sci_copy" => {
            if let Some(dd) = ddst {
                let dp = get_dp(args[0], locals, insts);
                if needs_mutable_shadow {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_ad_copy_or_zero".into(),
                        args: vec![args[0], dp],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_copy".into(),
                        args: vec![dp],
                        ret_ty: MirTy::Ptr,
                    });
                }
            }
            return Ok(());
        }
        "sci_deepcopy" => {
            if let Some(dd) = ddst {
                let dp = get_dp(args[0], locals, insts);
                if needs_mutable_shadow {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_ad_deepcopy_or_zero".into(),
                        args: vec![args[0], dp],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_deepcopy".into(),
                        args: vec![dp],
                        ret_ty: MirTy::Ptr,
                    });
                }
            }
            return Ok(());
        }
        "sci_vec_copy" => {
            if let Some(dd) = ddst {
                let dv = get_dp(args[0], locals, insts);
                if needs_mutable_shadow {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_ad_copy_or_zero".into(),
                        args: vec![args[0], dv],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_ad_vec_copy".into(),
                        args: vec![dv],
                        ret_ty: MirTy::Ptr,
                    });
                }
            }
            return Ok(());
        }
        "sci_mat_copy" => {
            if let Some(dd) = ddst {
                let dm = get_dp(args[0], locals, insts);
                if needs_mutable_shadow {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_ad_copy_or_zero".into(),
                        args: vec![args[0], dm],
                        ret_ty: MirTy::Ptr,
                    });
                } else {
                    insts.push(MirInst::RuntimeCall {
                        dst: Some(dd),
                        symbol: "sci_ad_mat_copy".into(),
                        args: vec![dm],
                        ret_ty: MirTy::Ptr,
                    });
                }
            }
            return Ok(());
        }
        _ => {}
    }

    if is_inactive_result_runtime_sym(symbol) {
        if let Some(dd) = ddst {
            match locals[dd.0 as usize] {
                MirTy::F64 => insts.push(MirInst::ConstFloat { dst: dd, val: 0.0 }),
                MirTy::Ptr => insts.push(MirInst::ConstNull { dst: dd }),
                _ => {}
            }
        }
        return Ok(());
    }

    let any_active = args.iter().any(|a| active.contains(a));
    if !any_active {
        if let Some(dd) = ddst {
            match locals[dd.0 as usize] {
                MirTy::F64 => insts.push(MirInst::ConstFloat { dst: dd, val: 0.0 }),
                MirTy::Ptr => insts.push(MirInst::ConstNull { dst: dd }),
                _ => {}
            }
        }
        return Ok(());
    }

    // Active runtime calls: dispatch to exact analytical JVP rules
    let Some(dd) = ddst else {
        if matches!(symbol, "sci_floor" | "sci_ceil" | "sci_round" | "sci_sign") {
            return Err(format!("runtime function `{symbol}` has no analytical derivative"));
        }
        return Ok(());
    };

    match symbol {
        // ---- Scalar math ----
        "sci_sinh" => {
            let u = args[0];
            let du = get_df(u, locals, insts);
            let c = alloc(locals, MirTy::F64);
            insts.push(MirInst::RuntimeCall {
                dst: Some(c),
                symbol: "sci_cosh".into(),
                args: vec![u],
                ret_ty: MirTy::F64,
            });
            insts.push(MirInst::Binary {
                dst: dd,
                op: MirBinOp::FMul,
                lhs: c,
                rhs: du,
            });
        }
        "sci_cosh" => {
            let u = args[0];
            let du = get_df(u, locals, insts);
            let s = alloc(locals, MirTy::F64);
            insts.push(MirInst::RuntimeCall {
                dst: Some(s),
                symbol: "sci_sinh".into(),
                args: vec![u],
                ret_ty: MirTy::F64,
            });
            insts.push(MirInst::Binary {
                dst: dd,
                op: MirBinOp::FMul,
                lhs: s,
                rhs: du,
            });
        }
        "sci_tanh" => {
            let u = args[0];
            let du = get_df(u, locals, insts);
            let p = primal_out.unwrap();
            let one = alloc(locals, MirTy::F64);
            let t2 = alloc(locals, MirTy::F64);
            let sech2 = alloc(locals, MirTy::F64);
            insts.push(MirInst::ConstFloat { dst: one, val: 1.0 });
            insts.push(MirInst::Binary {
                dst: t2,
                op: MirBinOp::FMul,
                lhs: p,
                rhs: p,
            });
            insts.push(MirInst::Binary {
                dst: sech2,
                op: MirBinOp::FSub,
                lhs: one,
                rhs: t2,
            });
            insts.push(MirInst::Binary {
                dst: dd,
                op: MirBinOp::FMul,
                lhs: sech2,
                rhs: du,
            });
        }
        "sci_atan" => {
            let u = args[0];
            let du = get_df(u, locals, insts);
            let one = alloc(locals, MirTy::F64);
            let u2 = alloc(locals, MirTy::F64);
            let denom = alloc(locals, MirTy::F64);
            insts.push(MirInst::ConstFloat { dst: one, val: 1.0 });
            insts.push(MirInst::Binary {
                dst: u2,
                op: MirBinOp::FMul,
                lhs: u,
                rhs: u,
            });
            insts.push(MirInst::Binary {
                dst: denom,
                op: MirBinOp::FAdd,
                lhs: one,
                rhs: u2,
            });
            insts.push(MirInst::Binary {
                dst: dd,
                op: MirBinOp::FDiv,
                lhs: du,
                rhs: denom,
            });
        }
        "sci_asin" | "sci_acos" => {
            let u = args[0];
            let du = get_df(u, locals, insts);
            let one = alloc(locals, MirTy::F64);
            let u2 = alloc(locals, MirTy::F64);
            let diff = alloc(locals, MirTy::F64);
            let denom = alloc(locals, MirTy::F64);
            insts.push(MirInst::ConstFloat { dst: one, val: 1.0 });
            insts.push(MirInst::Binary {
                dst: u2,
                op: MirBinOp::FMul,
                lhs: u,
                rhs: u,
            });
            insts.push(MirInst::Binary {
                dst: diff,
                op: MirBinOp::FSub,
                lhs: one,
                rhs: u2,
            });
            insts.push(MirInst::Unary {
                dst: denom,
                op: MirUnaryOp::Sqrt,
                src: diff,
            });
            let q = alloc(locals, MirTy::F64);
            insts.push(MirInst::Binary {
                dst: q,
                op: MirBinOp::FDiv,
                lhs: du,
                rhs: denom,
            });
            if symbol == "sci_acos" {
                insts.push(MirInst::Unary {
                    dst: dd,
                    op: MirUnaryOp::FNeg,
                    src: q,
                });
            } else {
                insts.push(MirInst::Copy { dst: dd, src: q });
            }
        }
        "sci_log10" | "sci_log2" => {
            let u = args[0];
            let du = get_df(u, locals, insts);
            let ln_b = alloc(locals, MirTy::F64);
            let denom = alloc(locals, MirTy::F64);
            insts.push(MirInst::ConstFloat {
                dst: ln_b,
                val: if symbol == "sci_log10" {
                    std::f64::consts::LN_10
                } else {
                    std::f64::consts::LN_2
                },
            });
            insts.push(MirInst::Binary {
                dst: denom,
                op: MirBinOp::FMul,
                lhs: u,
                rhs: ln_b,
            });
            insts.push(MirInst::Binary {
                dst: dd,
                op: MirBinOp::FDiv,
                lhs: du,
                rhs: denom,
            });
        }
        "sci_hypot" => {
            let dx = get_df(args[0], locals, insts);
            let dy = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_hypot".into(),
                args: vec![args[0], dx, args[1], dy],
                ret_ty: MirTy::F64,
            });
        }
        "sci_atan2" => {
            let dy = get_df(args[0], locals, insts);
            let dx = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_atan2".into(),
                args: vec![args[0], dy, args[1], dx],
                ret_ty: MirTy::F64,
            });
        }
        "sci_cbrt" => {
            let dx = get_df(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_cbrt".into(),
                args: vec![args[0], dx],
                ret_ty: MirTy::F64,
            });
        }
        "sci_clamp_f64" => {
            let dx = get_df(args[0], locals, insts);
            let dlo = get_df(args[1], locals, insts);
            let dhi = get_df(args[2], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_clamp_f64".into(),
                args: vec![args[0], dx, args[1], dlo, args[2], dhi],
                ret_ty: MirTy::F64,
            });
        }
        "sci_min_f64" => {
            let da = get_df(args[0], locals, insts);
            let db = get_df(args[1], locals, insts);
            emit_binary_jvp(MirBinOp::FMin, args[0], da, args[1], db, dd, true, locals, insts)?;
        }
        "sci_max_f64" => {
            let da = get_df(args[0], locals, insts);
            let db = get_df(args[1], locals, insts);
            emit_binary_jvp(MirBinOp::FMax, args[0], da, args[1], db, dd, true, locals, insts)?;
        }
        "sci_pow" => {
            let du = get_df(args[0], locals, insts);
            let dv = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_pow_deriv".into(),
                args: vec![args[0], du, args[1], dv],
                ret_ty: MirTy::F64,
            });
        }
        "sci_sin" | "sci_cos" | "sci_tan" | "sci_exp" | "sci_ln" | "sci_sqrt" | "sci_abs" => {
            let op = match symbol {
                "sci_sin" => MirUnaryOp::Sin,
                "sci_cos" => MirUnaryOp::Cos,
                "sci_tan" => MirUnaryOp::Tan,
                "sci_exp" => MirUnaryOp::Exp,
                "sci_ln" => MirUnaryOp::Ln,
                "sci_sqrt" => MirUnaryOp::Sqrt,
                _ => MirUnaryOp::Abs,
            };
            let du = get_df(args[0], locals, insts);
            emit_unary_jvp(op, args[0], du, primal_out.unwrap(), dd, true, locals, insts)?;
        }

        // ---- Vector arithmetic, reductions, slicing, gather ----
        "sci_vec_linspace" => {
            let dstart = get_df(args[0], locals, insts);
            let dstop = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_linspace".into(),
                args: vec![dstart, dstop, args[2]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_get" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_get".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::F64,
            });
        }
        "sci_vec_add" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_add".into(),
                args: vec![da, db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_sub" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_sub".into(),
                args: vec![da, db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_mul" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_mul".into(),
                args: vec![args[0], da, args[1], db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_div" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_div".into(),
                args: vec![args[0], da, args[1], db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_scale" => {
            let dv = get_dp(args[0], locals, insts);
            let ds = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_scale".into(),
                args: vec![args[0], dv, args[1], ds],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_add_scalar" => {
            let dv = get_dp(args[0], locals, insts);
            let ds = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_add_scalar".into(),
                args: vec![args[0], dv, ds],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_pow_scalar" => {
            let dv = get_dp(args[0], locals, insts);
            let dp = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_pow_scalar".into(),
                args: vec![args[0], dv, args[1], dp],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_map_unary" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_map_unary".into(),
                args: vec![args[0], dv, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_dot" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_dot".into(),
                args: vec![args[0], da, args[1], db],
                ret_ty: MirTy::F64,
            });
        }
        "sci_vec_norm" => {
            let da = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_norm".into(),
                args: vec![args[0], da],
                ret_ty: MirTy::F64,
            });
        }
        "sci_vec_cross" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_cross".into(),
                args: vec![args[0], da, args[1], db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_outer" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_outer".into(),
                args: vec![args[0], da, args[1], db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_sum" => {
            let da = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_sum".into(),
                args: vec![da],
                ret_ty: MirTy::F64,
            });
        }
        "sci_vec_min" => {
            let da = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_min".into(),
                args: vec![args[0], da],
                ret_ty: MirTy::F64,
            });
        }
        "sci_vec_max" => {
            let da = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_max".into(),
                args: vec![args[0], da],
                ret_ty: MirTy::F64,
            });
        }
        "sci_vec_slice" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_slice".into(),
                args: vec![dv, args[1], args[2], args[3], args[4], args[5]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_gather" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_gather".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_mask_get" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_mask_get".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_vec_concat" => {
            let dvecs = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_vec_concat".into(),
                args: vec![args[0], dvecs],
                ret_ty: MirTy::Ptr,
            });
        }

        // ---- Matrix arithmetic, linalg, slicing, gather ----
        "sci_mat_get" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_get".into(),
                args: vec![dm, args[1], args[2]],
                ret_ty: MirTy::F64,
            });
        }
        "sci_mat_add" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_add".into(),
                args: vec![da, db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_sub" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_sub".into(),
                args: vec![da, db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_mul_elem" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_mul_elem".into(),
                args: vec![args[0], da, args[1], db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_div_elem" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_div_elem".into(),
                args: vec![args[0], da, args[1], db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_scale" => {
            let dm = get_dp(args[0], locals, insts);
            let ds = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_scale".into(),
                args: vec![args[0], dm, args[1], ds],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_add_scalar" => {
            let dm = get_dp(args[0], locals, insts);
            let ds = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_add_scalar".into(),
                args: vec![args[0], dm, ds],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_pow_scalar" => {
            let dm = get_dp(args[0], locals, insts);
            let dp = get_df(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_pow_scalar".into(),
                args: vec![args[0], dm, args[1], dp],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_map_unary" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_map_unary".into(),
                args: vec![args[0], dm, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_sum" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_sum".into(),
                args: vec![dm],
                ret_ty: MirTy::F64,
            });
        }
        "sci_mat_min" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_min".into(),
                args: vec![args[0], dm],
                ret_ty: MirTy::F64,
            });
        }
        "sci_mat_max" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_max".into(),
                args: vec![args[0], dm],
                ret_ty: MirTy::F64,
            });
        }
        "sci_mat_norm" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_norm".into(),
                args: vec![args[0], dm],
                ret_ty: MirTy::F64,
            });
        }
        "sci_mat_transpose" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_transpose".into(),
                args: vec![dm],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_mul_vec" => {
            let dm = get_dp(args[0], locals, insts);
            let dv = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_mul_vec".into(),
                args: vec![args[0], dm, args[1], dv],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_mul_mat" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_mul_mat".into(),
                args: vec![args[0], da, args[1], db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_solve" => {
            let da = get_dp(args[0], locals, insts);
            let db = get_dp(args[1], locals, insts);
            let x = primal_out.unwrap();
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_solve".into(),
                args: vec![args[0], da, args[1], db, x],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_trace" => {
            let da = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_trace".into(),
                args: vec![da],
                ret_ty: MirTy::F64,
            });
        }
        "sci_mat_det" => {
            let da = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_det".into(),
                args: vec![args[0], da],
                ret_ty: MirTy::F64,
            });
        }
        "sci_mat_inv" => {
            let da = get_dp(args[0], locals, insts);
            let a_inv = primal_out.unwrap();
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_inv".into(),
                args: vec![a_inv, da],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_diag_from_vec" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_diag_from_vec".into(),
                args: vec![dv],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_diag_to_vec" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_diag_to_vec".into(),
                args: vec![dm],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_block_diag" => {
            let db = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_block_diag".into(),
                args: vec![args[0], db],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_vstack" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_vstack".into(),
                args: vec![args[0], dm],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_hstack" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_hstack".into(),
                args: vec![args[0], dm],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_row" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_row".into(),
                args: vec![dm, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_col" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_col".into(),
                args: vec![dm, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_submat_range" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_submat_range".into(),
                args: vec![
                    dm, args[1], args[2], args[3], args[4], args[5], args[6], args[7], args[8],
                    args[9], args[10],
                ],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_row_range" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_row_range".into(),
                args: vec![dm, args[1], args[2], args[3], args[4], args[5], args[6]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_col_range" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_col_range".into(),
                args: vec![dm, args[1], args[2], args[3], args[4], args[5], args[6]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_gather" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_gather".into(),
                args: vec![dm, args[1], args[2]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_gather_row" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_gather_row".into(),
                args: vec![dm, args[1], args[2]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_mat_gather_col" => {
            let dm = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_mat_gather_col".into(),
                args: vec![dm, args[1], args[2]],
                ret_ty: MirTy::Ptr,
            });
        }

        // ---- Object vector & tuple reads ----
        "sci_obj_vec_get" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_obj_vec_get".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_obj_vec_slice" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_obj_vec_slice".into(),
                args: vec![dv, args[1], args[2], args[3], args[4], args[5]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_obj_vec_gather" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_obj_vec_gather".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_obj_vec_mask_get" => {
            let dv = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_obj_vec_mask_get".into(),
                args: vec![dv, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_obj_vec_concat" => {
            let dvecs = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_obj_vec_concat".into(),
                args: vec![args[0], dvecs],
                ret_ty: MirTy::Ptr,
            });
        }
        "sci_tuple_get_f64" => {
            let dt = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_tuple_get_f64".into(),
                args: vec![dt, args[1]],
                ret_ty: MirTy::F64,
            });
        }
        "sci_tuple_get_ptr" => {
            let dt = get_dp(args[0], locals, insts);
            insts.push(MirInst::RuntimeCall {
                dst: Some(dd),
                symbol: "sci_ad_tuple_get_ptr".into(),
                args: vec![dt, args[1]],
                ret_ty: MirTy::Ptr,
            });
        }

        _ => {
            if ret_ty == MirTy::F64 || ret_ty == MirTy::Ptr {
                return Err(format!(
                    "runtime function `{symbol}` has no analytical derivative"
                ));
            }
        }
    }

    Ok(())
}

// ============================================================================
// Multi-Parameter Gradient Wrappers (`ad.grad` & `ad.value_and_grad`)
// ============================================================================

/// Synthesizes `f__grad(x: Ptr, extra...) -> Ptr`:
/// evaluates `f__jvp(x, e_i, extra...)` for each basis vector `e_i` (`i = 0..len(x)`).
fn build_grad_wrapper(
    jvp_name: &str,
    grad_name: &str,
    extra_param_tys: &[MirTy],
) -> MirFunction {
    let mut locals = Vec::new();
    let mut alloc = |ty: MirTy| -> LocalId {
        let id = LocalId(locals.len() as u32);
        locals.push(ty);
        id
    };

    let x = alloc(MirTy::Ptr);
    let mut params = vec![(x, MirTy::Ptr)];
    let mut extra_params = Vec::with_capacity(extra_param_tys.len());
    for &ty in extra_param_tys {
        let pid = alloc(ty);
        params.push((pid, ty));
        extra_params.push(pid);
    }
    let n = alloc(MirTy::I64);
    let grad = alloc(MirTy::Ptr);
    let i = alloc(MirTy::I64);
    let one_i = alloc(MirTy::I64);
    let one_f = alloc(MirTy::F64);
    let cond = alloc(MirTy::Bool);
    let dx = alloc(MirTy::Ptr);
    let df = alloc(MirTy::F64);
    let next_i = alloc(MirTy::I64);

    let mut jvp_args = Vec::with_capacity(2 + extra_params.len());
    jvp_args.push(x);
    jvp_args.push(dx);
    jvp_args.extend_from_slice(&extra_params);

    let bb0 = MirBlock {
        id: BlockId(0),
        insts: vec![
            MirInst::VecLen { dst: n, vec: x },
            MirInst::RuntimeCall {
                dst: Some(grad),
                symbol: "sci_vec_new".into(),
                args: vec![n],
                ret_ty: MirTy::Ptr,
            },
            MirInst::ConstInt { dst: i, val: 0 },
            MirInst::ConstInt { dst: one_i, val: 1 },
            MirInst::ConstFloat {
                dst: one_f,
                val: 1.0,
            },
        ],
        term: MirTerm::Jump(BlockId(1)),
    };

    let bb1 = MirBlock {
        id: BlockId(1),
        insts: vec![MirInst::Binary {
            dst: cond,
            op: MirBinOp::ILt,
            lhs: i,
            rhs: n,
        }],
        term: MirTerm::Branch {
            cond,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        },
    };

    let bb2 = MirBlock {
        id: BlockId(2),
        insts: vec![
            MirInst::RuntimeCall {
                dst: Some(dx),
                symbol: "sci_vec_new".into(),
                args: vec![n],
                ret_ty: MirTy::Ptr,
            },
            MirInst::VecSet {
                vec: dx,
                idx: i,
                val: one_f,
            },
            MirInst::Call {
                dst: Some(df),
                callee: jvp_name.to_string(),
                args: jvp_args,
            },
            MirInst::VecSet {
                vec: grad,
                idx: i,
                val: df,
            },
            MirInst::Binary {
                dst: next_i,
                op: MirBinOp::IAdd,
                lhs: i,
                rhs: one_i,
            },
            MirInst::Copy {
                dst: i,
                src: next_i,
            },
        ],
        term: MirTerm::Jump(BlockId(1)),
    };

    let bb3 = MirBlock {
        id: BlockId(3),
        insts: vec![],
        term: MirTerm::Return(Some(grad)),
    };

    MirFunction {
        name: grad_name.to_string(),
        params,
        ret_ty: MirTy::Ptr,
        locals,
        blocks: vec![bb0, bb1, bb2, bb3],
        is_exported: false,
        is_test: false,
    }
}

/// Synthesizes `eval__problem_vag(x: Ptr) -> Ptr (Eval)`:
/// evaluates `eval__jvp_pair(x, e_i)` for each basis vector `e_i`, collects all `n`
/// `(primal, d_eval)` pairs, and assembles a populated `Eval` with `fun`, `grad: Some(...)`,
/// `ineq`, `ineq_jac: Some(...)`, `eq`, and `eq_jac: Some(...)`.
fn build_problem_vag_wrapper(jvp_pair_name: &str, out_name: &str) -> MirFunction {
    let mut locals = Vec::new();
    let mut alloc = |ty: MirTy| -> LocalId {
        let id = LocalId(locals.len() as u32);
        locals.push(ty);
        id
    };

    let x = alloc(MirTy::Ptr);
    let n = alloc(MirTy::I64);
    let one_i = alloc(MirTy::I64);
    let is_rc = alloc(MirTy::Bool);
    let pairs = alloc(MirTy::Ptr);
    let i = alloc(MirTy::I64);
    let one_f = alloc(MirTy::F64);
    let cond = alloc(MirTy::Bool);
    let dx = alloc(MirTy::Ptr);
    let pair = alloc(MirTy::Ptr);
    let next_i = alloc(MirTy::I64);
    let out = alloc(MirTy::Ptr);

    let bb0 = MirBlock {
        id: BlockId(0),
        insts: vec![
            MirInst::VecLen { dst: n, vec: x },
            MirInst::ConstInt { dst: one_i, val: 1 },
            MirInst::ConstBool {
                dst: is_rc,
                val: true,
            },
            MirInst::RuntimeCall {
                dst: Some(pairs),
                symbol: "sci_obj_vec_new".into(),
                args: vec![n, is_rc],
                ret_ty: MirTy::Ptr,
            },
            MirInst::ConstInt { dst: i, val: 0 },
            MirInst::ConstFloat {
                dst: one_f,
                val: 1.0,
            },
        ],
        term: MirTerm::Jump(BlockId(1)),
    };

    let bb1 = MirBlock {
        id: BlockId(1),
        insts: vec![MirInst::Binary {
            dst: cond,
            op: MirBinOp::ILt,
            lhs: i,
            rhs: n,
        }],
        term: MirTerm::Branch {
            cond,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        },
    };

    let bb2 = MirBlock {
        id: BlockId(2),
        insts: vec![
            MirInst::RuntimeCall {
                dst: Some(dx),
                symbol: "sci_vec_new".into(),
                args: vec![n],
                ret_ty: MirTy::Ptr,
            },
            MirInst::VecSet {
                vec: dx,
                idx: i,
                val: one_f,
            },
            MirInst::Call {
                dst: Some(pair),
                callee: jvp_pair_name.to_string(),
                args: vec![x, dx],
            },
            MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_obj_vec_set".into(),
                args: vec![pairs, i, pair],
                ret_ty: MirTy::Void,
            },
            MirInst::Binary {
                dst: next_i,
                op: MirBinOp::IAdd,
                lhs: i,
                rhs: one_i,
            },
            MirInst::Copy {
                dst: i,
                src: next_i,
            },
        ],
        term: MirTerm::Jump(BlockId(1)),
    };

    let bb3 = MirBlock {
        id: BlockId(3),
        insts: vec![MirInst::RuntimeCall {
            dst: Some(out),
            symbol: "sci_opt_build_eval_with_grad".into(),
            args: vec![pairs],
            ret_ty: MirTy::Ptr,
        }],
        term: MirTerm::Return(Some(out)),
    };

    MirFunction {
        name: out_name.to_string(),
        params: vec![(x, MirTy::Ptr)],
        ret_ty: MirTy::Ptr,
        locals,
        blocks: vec![bb0, bb1, bb2, bb3],
        is_exported: false,
        is_test: false,
    }
}

/// Synthesizes `f__value_and_grad(x: Ptr, extra...) -> Ptr ((float, Vec<float>))`:
/// evaluates `f__jvp_pair(x, e_i, extra...)` for each basis vector `e_i`, returning `(f(x), grad)`.
fn build_value_and_grad_wrapper(
    orig_fn: &str,
    jvp_pair_name: &str,
    out_name: &str,
    extra_param_tys: &[MirTy],
) -> MirFunction {
    let mut locals = Vec::new();
    let mut alloc = |ty: MirTy| -> LocalId {
        let id = LocalId(locals.len() as u32);
        locals.push(ty);
        id
    };

    let x = alloc(MirTy::Ptr);
    let mut params = vec![(x, MirTy::Ptr)];
    let mut extra_params = Vec::with_capacity(extra_param_tys.len());
    for &ty in extra_param_tys {
        let pid = alloc(ty);
        params.push((pid, ty));
        extra_params.push(pid);
    }
    let n = alloc(MirTy::I64);
    let grad = alloc(MirTy::Ptr);
    let val = alloc(MirTy::F64);
    let i = alloc(MirTy::I64);
    let zero_i = alloc(MirTy::I64);
    let one_i = alloc(MirTy::I64);
    let two_i = alloc(MirTy::I64);
    let one_f = alloc(MirTy::F64);
    let is_empty = alloc(MirTy::Bool);
    let cond = alloc(MirTy::Bool);
    let dx = alloc(MirTy::Ptr);
    let pair = alloc(MirTy::Ptr);
    let df = alloc(MirTy::F64);
    let next_i = alloc(MirTy::I64);
    let out = alloc(MirTy::Ptr);

    let mut orig_args = Vec::with_capacity(1 + extra_params.len());
    orig_args.push(x);
    orig_args.extend_from_slice(&extra_params);

    let mut jvp_args = Vec::with_capacity(2 + extra_params.len());
    jvp_args.push(x);
    jvp_args.push(dx);
    jvp_args.extend_from_slice(&extra_params);

    let bb0 = MirBlock {
        id: BlockId(0),
        insts: vec![
            MirInst::VecLen { dst: n, vec: x },
            MirInst::RuntimeCall {
                dst: Some(grad),
                symbol: "sci_vec_new".into(),
                args: vec![n],
                ret_ty: MirTy::Ptr,
            },
            MirInst::ConstInt {
                dst: zero_i,
                val: 0,
            },
            MirInst::ConstInt { dst: one_i, val: 1 },
            MirInst::ConstInt { dst: two_i, val: 2 },
            MirInst::ConstFloat {
                dst: one_f,
                val: 1.0,
            },
            MirInst::ConstFloat { dst: val, val: 0.0 },
            MirInst::ConstInt { dst: i, val: 0 },
            MirInst::Binary {
                dst: is_empty,
                op: MirBinOp::IEq,
                lhs: n,
                rhs: zero_i,
            },
        ],
        term: MirTerm::Branch {
            cond: is_empty,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        },
    };

    // bb1: n == 0 fallback -> evaluate primal `f(x, extra...)` directly
    let bb1 = MirBlock {
        id: BlockId(1),
        insts: vec![MirInst::Call {
            dst: Some(val),
            callee: orig_fn.to_string(),
            args: orig_args,
        }],
        term: MirTerm::Jump(BlockId(4)),
    };

    // bb2: loop header
    let bb2 = MirBlock {
        id: BlockId(2),
        insts: vec![MirInst::Binary {
            dst: cond,
            op: MirBinOp::ILt,
            lhs: i,
            rhs: n,
        }],
        term: MirTerm::Branch {
            cond,
            then_bb: BlockId(3),
            else_bb: BlockId(4),
        },
    };

    // bb3: loop body
    let bb3 = MirBlock {
        id: BlockId(3),
        insts: vec![
            MirInst::RuntimeCall {
                dst: Some(dx),
                symbol: "sci_vec_new".into(),
                args: vec![n],
                ret_ty: MirTy::Ptr,
            },
            MirInst::VecSet {
                vec: dx,
                idx: i,
                val: one_f,
            },
            MirInst::Call {
                dst: Some(pair),
                callee: jvp_pair_name.to_string(),
                args: jvp_args,
            },
            MirInst::TupleGetScalar {
                dst: val,
                tup: pair,
                idx: 0,
                ty: MirTy::F64,
            },
            MirInst::TupleGetScalar {
                dst: df,
                tup: pair,
                idx: 1,
                ty: MirTy::F64,
            },
            MirInst::VecSet {
                vec: grad,
                idx: i,
                val: df,
            },
            MirInst::Binary {
                dst: next_i,
                op: MirBinOp::IAdd,
                lhs: i,
                rhs: one_i,
            },
            MirInst::Copy {
                dst: i,
                src: next_i,
            },
        ],
        term: MirTerm::Jump(BlockId(2)),
    };

    // bb4: pack `(val, grad)` into a 2-slot SciTuple
    let bb4 = MirBlock {
        id: BlockId(4),
        insts: vec![
            MirInst::RuntimeCall {
                dst: Some(out),
                symbol: "sci_tuple_new".into(),
                args: vec![two_i],
                ret_ty: MirTy::Ptr,
            },
            MirInst::TupleSetScalar {
                tup: out,
                idx: 0,
                val,
                ty: MirTy::F64,
            },
            MirInst::RuntimeCall {
                dst: None,
                symbol: "sci_tuple_set_ptr".into(),
                args: vec![out, one_i, grad],
                ret_ty: MirTy::Void,
            },
        ],
        term: MirTerm::Return(Some(out)),
    };

    MirFunction {
        name: out_name.to_string(),
        params,
        ret_ty: MirTy::Ptr,
        locals,
        blocks: vec![bb0, bb1, bb2, bb3, bb4],
        is_exported: false,
        is_test: false,
    }
}
