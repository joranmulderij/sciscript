use sciscript_mir::{
    lower_program, lower_program_checked, synthesize_forward_ad_checked, BlockId, LocalId, MirBinOp,
    MirBlock, MirFunction, MirInst, MirModule, MirTerm, MirTy, MirUnaryOp,
};
use sciscript_parser::parse;
use sciscript_span::FileId;
use sciscript_ty::check;

fn lower_src(src: &str) -> MirModule {
    let (prog, p_diags) = parse(FileId(0), src);
    assert!(!p_diags.has_errors(), "parse errors: {:?}", p_diags.items());
    let (checked, t_diags) = check(&prog);
    assert!(!t_diags.has_errors(), "type errors: {:?}", t_diags.items());
    lower_program(&prog, &checked)
}

#[test]
fn lowers_for_loop_break_continue_with_distinct_step_and_exit_blocks() {
    let mir = lower_src(
        r#"
fn sum_filtered() -> int {
    var total = 0
    for i in 0..=10 {
        if i == 3 { continue }
        if i == 7 { break }
        total += i
    }
    total
}
"#,
    );
    let f = mir.functions.iter().find(|f| f.name == "sum_filtered").unwrap();
    let branch_count = f
        .blocks
        .iter()
        .filter(|b| matches!(b.term, MirTerm::Branch { .. }))
        .count();
    assert!(branch_count >= 3, "expected loop + 2 if branches, got {branch_count}");
    let jump_targets: Vec<BlockId> = f
        .blocks
        .iter()
        .filter_map(|b| match b.term {
            MirTerm::Jump(t) => Some(t),
            _ => None,
        })
        .collect();
    assert!(jump_targets.len() >= 4, "expected jumps for loop head/step/exit");
}

#[test]
fn lowers_match_struct_mutation_tuples_and_scalar_math() {
    let mir = lower_src(
        r#"
struct Point { x: float, n: int }

fn work(k: int) -> float {
    var p = Point { x: 1.0, n: 2 }
    p.x += 4.0
    let (a, flag) = (p.n, true)
    let m = match k {
        0 => 1.0,
        v if v > 5 => floor(tanh(p.x) + atan(1.0) + log10(100.0) + log2(8.0) + ceil(1.2) + round(2.6)),
        _ => (a as float),
    }
    if flag { m } else { 0.0 }
}
"#,
    );
    let f = mir.functions.iter().find(|f| f.name == "work").unwrap();
    let all_syms: Vec<&str> = f
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    for expected in [
        "sci_tuple_new",
        "sci_tuple_set_f64",
        "sci_tuple_set_i64",
        "sci_tuple_set_bool",
        "sci_tuple_get_bool",
        "sci_tanh",
        "sci_atan",
        "sci_log10",
        "sci_log2",
        "sci_floor",
        "sci_ceil",
        "sci_round",
    ] {
        assert!(
            all_syms.contains(&expected),
            "expected MIR call to `{expected}`, got {all_syms:?}"
        );
    }
}

#[test]
fn synthesizes_forward_ad_for_unary_binary_pow_and_rt_math() {
    let mir = lower_src(
        r#"
fn combo(x: float) -> float {
    tan(x) + abs(x) + 2.0^x + tanh(x) + atan(x) + log10(x) + log2(x) + sinh(x) + cosh(x)
}

fn d_combo(x: float) -> float {
    ad.deriv(combo, x)
}
"#,
    );
    let jvp = mir
        .functions
        .iter()
        .find(|f| f.name == "combo__jvp")
        .expect("should synthesize combo__jvp");
    assert_eq!(jvp.params.len(), 2, "JVP must take (x, dx)");
    let syms: Vec<&str> = jvp
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    assert!(syms.contains(&"sci_ad_pow_deriv"));
    assert!(syms.contains(&"sci_ad_abs_deriv"));
}

#[test]
fn lowers_pipe_operator_and_broadcast_compound_assign() {
    let mir = lower_src(
        r#"
fn add_two(a: float, b: float) -> float = a + b

fn demo() -> float {
    var v = [1.0, 2.0]
    v .+= 3.0
    v .*= 2.0
    let y = 5.0 |> add_two(4.0)
    sum(v) + y
}
"#,
    );
    let f = mir.functions.iter().find(|f| f.name == "demo").unwrap();
    let has_add_two = f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(i, MirInst::Call { callee, args, .. } if callee == "add_two" && args.len() == 2)
        })
    });
    assert!(has_add_two, "expected piped call to add_two with 2 args");
    let syms: Vec<&str> = f
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    assert!(syms.contains(&"sci_vec_add_scalar"));
    assert!(syms.contains(&"sci_vec_scale"));
}

#[test]
fn lowers_user_extern_fn_bool_match_and_matrix_index_assign() {
    let mir = lower_src(
        r#"
@link_name("sci_abs")
extern "C" fn raw_abs(x: float) -> float

fn update(flag: bool) -> float {
    var M = [1.0, 2.0; 3.0, 4.0]
    M[0, 1] = raw_abs(-9.0)
    var v = [1.0, 2.0]
    v[1] = 5.0
    let pick = match flag {
        true if M[0, 1] > 0.0 => M[0, 1],
        false => v[1],
        _ => 0.0,
    }
    pick
}
"#,
    );
    let f = mir.functions.iter().find(|f| f.name == "update").unwrap();
    let syms: Vec<&str> = f
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    assert!(syms.contains(&"sci_abs"));
    assert!(syms.contains(&"sci_mat_set"));
    assert!(syms.contains(&"sci_vec_set"));
}

#[test]
fn rc_pass_borrows_non_rebound_params_retains_rebound_params_and_lowers_copy_deepcopy() {
    let mir = lower_src(
        r#"
fn in_place(mut u: Vec<float, ?>, n: int) {
    for i in 0..n {
        u[i] = 1.0
    }
}

fn rebind(mut u: Vec<float, ?>) -> Vec<float, ?> {
    u = [1.0, 2.0]
    u
}

fn dup(a: Vec<float, ?>, x: int) -> (Vec<float, ?>, Vec<float, ?>, int) {
    let b = copy(a)
    let c = deepcopy(a)
    let y = copy(x)
    (b, c, y)
}
"#,
    );

    // 1. `in_place` never rebinds `u`: zero Retain and zero Release instructions in the entire function!
    let in_place = mir.functions.iter().find(|f| f.name == "in_place").unwrap();
    let rc_ops: usize = in_place
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| matches!(i, MirInst::Retain { .. } | MirInst::Release { .. }))
        .count();
    assert_eq!(
        rc_ops, 0,
        "borrowed parameter in tight loop must have zero RC traffic"
    );

    // 2. `rebind` rebinds `u`: must emit Retain on entry so overwriting `u` does not free caller's vec.
    let rebind = mir.functions.iter().find(|f| f.name == "rebind").unwrap();
    let entry_retains = rebind.blocks[0]
        .insts
        .iter()
        .filter(|i| matches!(i, MirInst::Retain { .. }))
        .count();
    assert!(entry_retains >= 1, "rebound RC param must be retained on entry");

    // 3. `dup` calls `sci_copy` and `sci_deepcopy` on `Vec` (and NOT on scalar `int`).
    let dup = mir.functions.iter().find(|f| f.name == "dup").unwrap();
    let syms: Vec<&str> = dup
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(syms.iter().filter(|&&s| s == "sci_copy").count(), 1);
    assert_eq!(syms.iter().filter(|&&s| s == "sci_deepcopy").count(), 1);
}

#[test]
fn print_and_interp_never_fall_back_to_f64_for_non_float_types() {
    let mir = lower_src(
        r#"
struct Pair {
    a: int
    b: bool
}

fn id(x: int) -> int = x

fn main() {
    let p = Pair { a: 1, b: true }
    let t = (2, "ok")
    let u = ()
    print(p)
    print(t)
    print(u)
    print(id)
    let _ = "${p}|${t}|${u}|${id}"
}
"#,
    );
    let main_fn = mir.functions.iter().find(|f| f.name == "main").unwrap();
    let syms: Vec<&str> = main_fn
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        !syms.contains(&"sci_print_f64") && !syms.contains(&"sci_str_from_f64"),
        "non-float types must never fall back to f64 print/str helpers, got: {syms:?}"
    );
    assert!(syms.contains(&"sci_print_i64"));
    assert!(syms.contains(&"sci_print_bool"));
    assert!(syms.contains(&"sci_print_sci_str"));
    assert!(syms.contains(&"sci_str_from_i64"));
    assert!(syms.contains(&"sci_str_from_bool"));
}

#[test]
fn mir_ad_checked_rejects_unlowerable_and_non_differentiable_ir() {
    // 1. `ad.grad` type-checks in `ty`, but MIR must emit an error diagnostic instead of silently dropping it.
    let src = r#"
fn g(v: Vec<float, 2>) -> float = dot(v, v)
fn main() {
    let _ = ad.grad(g, [1.0, 2.0])
}
"#;
    let (prog, p_diags) = sciscript_parser::parse(sciscript_span::FileId(0), src);
    assert!(!p_diags.has_errors());
    let (checked, t_diags) = sciscript_ty::check(&prog);
    assert!(!t_diags.has_errors());
    let (_mir, mir_diags) = lower_program_checked(&prog, &checked);
    assert!(
        mir_diags.has_errors(),
        "expected MIR diagnostic for unsupported `ad.grad`"
    );

    // 2. `synthesize_forward_ad_checked` rejects wrong arity / non-F64 signature
    let bad_arity = MirFunction {
        name: "bad_arity".into(),
        params: vec![(LocalId(0), MirTy::F64), (LocalId(1), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![MirTy::F64, MirTy::F64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![],
            term: MirTerm::Return(Some(LocalId(0))),
        }],
        is_exported: false,
        is_test: false,
    };
    assert!(synthesize_forward_ad_checked(&bad_arity, "bad_arity__jvp").is_err());

    let bad_ret = MirFunction {
        name: "bad_ret".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::I64,
        locals: vec![MirTy::F64, MirTy::I64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![MirInst::ConstInt {
                dst: LocalId(1),
                val: 1,
            }],
            term: MirTerm::Return(Some(LocalId(1))),
        }],
        is_exported: false,
        is_test: false,
    };
    assert!(synthesize_forward_ad_checked(&bad_ret, "bad_ret__jvp").is_err());

    // 3. Rejects active unknown RuntimeCall (`sci_floor`)
    let active_floor = MirFunction {
        name: "active_floor".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![MirTy::F64, MirTy::F64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![MirInst::RuntimeCall {
                dst: Some(LocalId(1)),
                symbol: "sci_floor".into(),
                args: vec![LocalId(0)],
                ret_ty: MirTy::F64,
            }],
            term: MirTerm::Return(Some(LocalId(1))),
        }],
        is_exported: false,
        is_test: false,
    };
    let err = synthesize_forward_ad_checked(&active_floor, "active_floor__jvp")
        .expect_err("active sci_floor must be rejected");
    assert!(err.contains("sci_floor"), "unexpected error: {err}");

    // 4. Rejects active helper MirInst::Call
    let active_call = MirFunction {
        name: "active_call".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![MirTy::F64, MirTy::F64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![MirInst::Call {
                dst: Some(LocalId(1)),
                callee: "helper".into(),
                args: vec![LocalId(0)],
            }],
            term: MirTerm::Return(Some(LocalId(1))),
        }],
        is_exported: false,
        is_test: false,
    };
    let err = synthesize_forward_ad_checked(&active_call, "active_call__jvp")
        .expect_err("active helper call must be rejected");
    assert!(err.contains("helper"), "unexpected error: {err}");

    // 5. Rejects active F2I conversion
    let active_f2i = MirFunction {
        name: "active_f2i".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![MirTy::F64, MirTy::I64, MirTy::F64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::Unary {
                    dst: LocalId(1),
                    op: MirUnaryOp::F2I,
                    src: LocalId(0),
                },
                MirInst::Unary {
                    dst: LocalId(2),
                    op: MirUnaryOp::I2F,
                    src: LocalId(1),
                },
            ],
            term: MirTerm::Return(Some(LocalId(2))),
        }],
        is_exported: false,
        is_test: false,
    };
    assert!(synthesize_forward_ad_checked(&active_f2i, "active_f2i__jvp").is_err());

    // 6. Allows inactive `sci_floor` (on a constant) multiplied by active `x`
    let inactive_floor = MirFunction {
        name: "inactive_floor".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![MirTy::F64, MirTy::F64, MirTy::F64, MirTy::F64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::ConstFloat {
                    dst: LocalId(1),
                    val: 3.7,
                },
                MirInst::RuntimeCall {
                    dst: Some(LocalId(2)),
                    symbol: "sci_floor".into(),
                    args: vec![LocalId(1)],
                    ret_ty: MirTy::F64,
                },
                MirInst::Binary {
                    dst: LocalId(3),
                    op: MirBinOp::FMul,
                    lhs: LocalId(0),
                    rhs: LocalId(2),
                },
            ],
            term: MirTerm::Return(Some(LocalId(3))),
        }],
        is_exported: false,
        is_test: false,
    };
    assert!(synthesize_forward_ad_checked(&inactive_floor, "inactive_floor__jvp").is_ok());
}
