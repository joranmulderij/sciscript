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
        "sci_tanh",
        "sci_atan",
        "sci_log10",
        "sci_log2",
        "sci_round",
    ] {
        assert!(
            all_syms.contains(&expected),
            "expected MIR call to `{expected}`, got {all_syms:?}"
        );
    }
    // Scalar tuple/struct field accesses, floor, and ceil are lowered inline
    for forbidden in [
        "sci_floor",
        "sci_ceil",
        "sci_tuple_set_f64",
        "sci_tuple_get_f64",
        "sci_tuple_set_i64",
        "sci_tuple_get_i64",
        "sci_tuple_set_bool",
        "sci_tuple_get_bool",
    ] {
        assert!(
            !all_syms.contains(&forbidden),
            "op `{forbidden}` should be inlined in MIR, got {all_syms:?}"
        );
    }
    let has_inline_floor = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, MirInst::Unary { op: MirUnaryOp::Floor, .. }))
    });
    let has_inline_ceil = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, MirInst::Unary { op: MirUnaryOp::Ceil, .. }))
    });
    assert!(has_inline_floor && has_inline_ceil);
    let has_inline_set = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, MirInst::TupleSetScalar { ty: MirTy::F64, .. }))
    });
    let has_inline_bool_get = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, MirInst::TupleGetScalar { ty: MirTy::Bool, .. }))
    });
    assert!(has_inline_set && has_inline_bool_get);
}

#[test]
fn synthesizes_forward_ad_for_unary_binary_pow_and_rt_math() {
    let mir = lower_src(
        r#"
use std.ad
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
    assert!(
        !syms.contains(&"sci_ad_abs_deriv"),
        "abs derivative should be inlined via MirInst::Select, got {syms:?}"
    );
    let has_select = jvp
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, MirInst::Select { .. })));
    assert!(has_select, "abs derivative JVP must emit MirInst::Select");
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
    assert!(
        !syms.contains(&"sci_vec_add_scalar") && !syms.contains(&"sci_vec_scale"),
        "compound vector broadcast assigns should lower to inline MIR loops, got {syms:?}"
    );
    let has_vec_get = f
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, MirInst::VecGet { .. })));
    let has_vec_set = f
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, MirInst::VecSet { .. })));
    assert!(has_vec_get && has_vec_set);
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
    assert!(
        !syms.contains(&"sci_mat_set") && !syms.contains(&"sci_vec_set"),
        "matrix/vector index writes should lower to inline MIR instructions"
    );
    let has_mat_set = f
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, MirInst::MatSet { .. })));
    let has_vec_set = f
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, MirInst::VecSet { .. })));
    assert!(has_mat_set && has_vec_set);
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
    // 1. `ad.grad` lowers cleanly and synthesizes both `g__jvp` and `g__grad`
    let src = r#"
use std.ad
fn g(v: Vec<float, 2>) -> float = dot(v, v)
fn main() {
    let _ = ad.grad(g, [1.0, 2.0])
}
"#;
    let (prog, p_diags) = sciscript_parser::parse(sciscript_span::FileId(0), src);
    assert!(!p_diags.has_errors());
    let (checked, t_diags) = sciscript_ty::check(&prog);
    assert!(!t_diags.has_errors());
    let (mir, mir_diags) = lower_program_checked(&prog, &checked);
    assert!(
        !mir_diags.has_errors(),
        "expected `ad.grad` to lower cleanly, got diagnostics: {mir_diags:?}"
    );
    assert!(mir.functions.iter().any(|f| f.name == "g__vjvp"));
    assert!(mir.functions.iter().any(|f| f.name == "g__grad"));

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

#[test]
fn phase1_inlines_vec_mat_struct_and_enum_ops_and_supports_inactive_ad_reads() {
    let mir = lower_src(
        r#"
use std.ad
struct Cfg {
    pub k: float
    pub n: int
    pub active: bool
}

enum Kind {
    Zero
    Scale(factor: float)
}

fn kernel(mut v: Vec<float, ?>, mut M: Mat<float, ?, ?>, mut cfg: Cfg, k: Kind) -> float {
    let n = v.len()
    v[0] = v[1] + M[0, 1]
    M[1, 0] = cfg.k * (cfg.n as float)
    cfg.k = v[0]
    let f = match k {
        Kind.Zero => 0.0,
        Kind.Scale(factor) => factor,
    }
    if cfg.active { f + (n as float) } else { 0.0 }
}

fn poly_with_table(x: float) -> float {
    let coeffs = [2.0, 3.0]
    let M = [1.0, 4.0; 5.0, 6.0]
    let cfg = Cfg { k: 7.0, n: 1, active: true }
    coeffs[0] * x * x + M[1, 0] * x + cfg.k
}

fn d_poly(x: float) -> float = ad.deriv(poly_with_table, x)
"#,
    );

    let f = mir.functions.iter().find(|f| f.name == "kernel").unwrap();
    let rt_syms: Vec<&str> = f
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        rt_syms.is_empty(),
        "kernel should have zero runtime calls with Phase 1 inlining, got {rt_syms:?}"
    );
    let all_insts: Vec<&MirInst> = f.blocks.iter().flat_map(|b| b.insts.iter()).collect();
    assert!(all_insts.iter().any(|i| matches!(i, MirInst::VecLen { .. })));
    assert!(all_insts.iter().any(|i| matches!(i, MirInst::VecGet { .. })));
    assert!(all_insts.iter().any(|i| matches!(i, MirInst::VecSet { .. })));
    assert!(all_insts.iter().any(|i| matches!(i, MirInst::MatGet { .. })));
    assert!(all_insts.iter().any(|i| matches!(i, MirInst::MatSet { .. })));
    assert!(all_insts.iter().any(|i| matches!(i, MirInst::TupleGetScalar { .. })));
    assert!(all_insts.iter().any(|i| matches!(i, MirInst::TupleSetScalar { .. })));

    // AD synthesis succeeded for `poly_with_table` with inactive inline Vec/Mat/Struct reads
    assert!(
        mir.functions.iter().any(|f| f.name == "poly_with_table__jvp"),
        "expected poly_with_table__jvp to be synthesized"
    );

    // Active VecGet in synthesize_forward_ad_checked is rejected cleanly
    let active_vec_get = MirFunction {
        name: "bad_vec_ad".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![MirTy::F64, MirTy::Ptr, MirTy::I64, MirTy::F64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::Unary {
                    dst: LocalId(2),
                    op: MirUnaryOp::F2I,
                    src: LocalId(0),
                },
                MirInst::VecGet {
                    dst: LocalId(3),
                    vec: LocalId(1),
                    idx: LocalId(2),
                },
            ],
            term: MirTerm::Return(Some(LocalId(3))),
        }],
        is_exported: false,
        is_test: false,
    };
    assert!(synthesize_forward_ad_checked(&active_vec_get, "bad_vec_ad__jvp").is_err());
}

#[test]
fn phase2_fuses_compound_vec_and_mat_broadcasts_into_single_allocation_loops() {
    let mir = lower_src(
        r#"
fn trig_identity(xs: Vec<float, ?>) -> Vec<float, ?> {
    (sin.(xs) .^ 2) .+ (cos.(xs) .^ 2)
}

fn mat_blend(A: Mat<float, ?, ?>, B: Mat<float, ?, ?>) -> Mat<float, ?, ?> {
    (sin.(A) .^ 2) .+ 2.0 * B .- 1.0
}

fn affine_units(A: Mat<float, ?, ?>, v: Vec<float, ?>, b: Vec<float[m], ?>) -> Vec<float, ?> {
    ((A * v) [m] .+ b) in [cm]
}
"#,
    );

    // 1. `(sin.(xs) .^ 2) .+ (cos.(xs) .^ 2)`:
    //    - Exactly ONE `sci_vec_new` allocation (instead of 5)
    //    - ZERO runtime vector broadcast math calls
    //    - Exactly ONE `VecGet` per iteration (leaf `xs` cached!)
    //    - Exactly ONE `VecSet`
    let f1 = mir.functions.iter().find(|f| f.name == "trig_identity").unwrap();
    let f1_insts: Vec<&MirInst> = f1.blocks.iter().flat_map(|b| b.insts.iter()).collect();
    let vec_new_count = f1_insts
        .iter()
        .filter(|i| matches!(i, MirInst::RuntimeCall { symbol, .. } if symbol == "sci_vec_new"))
        .count();
    assert_eq!(vec_new_count, 1, "fused vec broadcast must allocate exactly 1 vector");
    let vec_get_count = f1_insts
        .iter()
        .filter(|i| matches!(i, MirInst::VecGet { .. }))
        .count();
    assert_eq!(vec_get_count, 1, "repeated leaf `xs` must be loaded only once per iteration");
    let vec_set_count = f1_insts
        .iter()
        .filter(|i| matches!(i, MirInst::VecSet { .. }))
        .count();
    assert_eq!(vec_set_count, 1);
    for inst in &f1_insts {
        if let MirInst::RuntimeCall { symbol, .. } = inst {
            assert!(
                symbol == "sci_vec_new",
                "unexpected runtime call `{symbol}` in fused vec broadcast"
            );
        }
    }

    // 2. `(sin.(A) .^ 2) .+ 2.0 * B .- 1.0`:
    //    - Exactly ONE `sci_mat_new` allocation
    //    - Row & column `CheckEq` shape checks emitted before loop
    //    - ZERO `sci_mat_add` / `sci_mat_scale` / `sci_mat_map_unary` / `sci_mat_pow_scalar` calls
    let f2 = mir.functions.iter().find(|f| f.name == "mat_blend").unwrap();
    let f2_insts: Vec<&MirInst> = f2.blocks.iter().flat_map(|b| b.insts.iter()).collect();
    let mat_new_count = f2_insts
        .iter()
        .filter(|i| matches!(i, MirInst::RuntimeCall { symbol, .. } if symbol == "sci_mat_new"))
        .count();
    assert_eq!(mat_new_count, 1, "fused mat broadcast must allocate exactly 1 matrix");
    assert!(f2_insts.iter().any(|i| matches!(i, MirInst::CheckEq { kind: 1, .. })));
    assert!(f2_insts.iter().any(|i| matches!(i, MirInst::CheckEq { kind: 2, .. })));
    assert_eq!(
        f2_insts.iter().filter(|i| matches!(i, MirInst::MatGet { .. })).count(),
        2
    );
    assert_eq!(
        f2_insts.iter().filter(|i| matches!(i, MirInst::MatSet { .. })).count(),
        1
    );
    for inst in &f2_insts {
        if let MirInst::RuntimeCall { symbol, .. } = inst {
            assert!(
                symbol == "sci_mat_new",
                "unexpected runtime call `{symbol}` in fused mat broadcast"
            );
        }
    }

    // 3. `((A * v) [m] .+ b) in [cm]`:
    //    - Keeps `sci_mat_mul_vec` as non-elementwise leaf
    //    - Fuses `.+ b` and `in [cm]` into ONE `sci_vec_new` loop (zero `sci_vec_add`/`sci_vec_scale`)
    let f3 = mir.functions.iter().find(|f| f.name == "affine_units").unwrap();
    let f3_syms: Vec<&str> = f3
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(f3_syms, vec!["sci_mat_mul_vec", "sci_vec_new"]);
}

#[test]
fn inlines_scalars_const_pow_assert_tuple_ptr_obj_vec_shape_reductions_and_broadcast_cmp() {
    let mir = lower_src(
        r#"
struct Boxed {
    xs: Vec<float, ?>,
    names: Vec<str, ?>,
}

fn scalar_ops(x: float, y: float, a: int, b: int) -> float {
    assert x >= -1000.0, "range"
    let f = floor(x) + ceil(y) + sign(x)
    let m = min(x, y) + max(x, y) + clamp(x, -10.0, 10.0)
    let k = min(a, b) + max(a, b) + clamp(a, 0, 10)
    let p = x^2 + x^3 + x^4 + x^5 + y^(-1) + y^(-2) + sqrt(abs(y)) + y^0.5
    f + m + p + k
}

fn container_ops(b: Boxed, m: Mat<float, ?, ?>) -> int {
    let xs = b.xs
    let names = b.names
    let (r, c) = m.shape()
    let first = names[0]
    r + c + xs.len() + names.len() + first.len()
}

fn fused_reduce_and_cmp(a: Vec<float, ?>, b: Vec<float, ?>, m: Mat<float, ?, ?>) -> float {
    let s1 = sum((a - b) .^ 2)
    let s2 = min(a .+ 1.0) + max(m * 2.0)
    let mask = (a * 2.0 .+ 1.0) .> 0.0
    let c = cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    s1 + s2 + sum(a[mask]) + c[2]
}
"#,
    );

    // 1. Scalar ops: zero runtime calls for floor/ceil/sign/min/max/clamp/assert/const-pow
    let f1 = mir.functions.iter().find(|f| f.name == "scalar_ops").unwrap();
    let f1_insts: Vec<&MirInst> = f1.blocks.iter().flat_map(|b| b.insts.iter()).collect();
    let f1_syms: Vec<&str> = f1_insts
        .iter()
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } | MirInst::RuntimeCallWithStr { symbol, .. } => {
                Some(symbol.as_str())
            }
            _ => None,
        })
        .collect();
    for forbidden in [
        "sci_floor",
        "sci_ceil",
        "sci_sign",
        "sci_min_i64",
        "sci_max_i64",
        "sci_min_f64",
        "sci_max_f64",
        "sci_clamp_i64",
        "sci_clamp_f64",
        "sci_assert",
    ] {
        assert!(!f1_syms.contains(&forbidden), "unexpected `{forbidden}` in {f1_syms:?}");
    }
    assert!(
        !f1_insts
            .iter()
            .any(|i| matches!(i, MirInst::Binary { op: MirBinOp::FPow, .. })),
        "all constant small powers must expand without MirBinOp::FPow"
    );
    assert!(f1_insts.iter().any(|i| matches!(i, MirInst::Unary { op: MirUnaryOp::Floor, .. })));
    assert!(f1_insts.iter().any(|i| matches!(i, MirInst::Unary { op: MirUnaryOp::Ceil, .. })));
    assert!(f1_insts.iter().any(|i| matches!(i, MirInst::Binary { op: MirBinOp::IMin, .. })));
    assert!(f1_insts.iter().any(|i| matches!(i, MirInst::Binary { op: MirBinOp::FMax, .. })));
    assert!(f1_insts.iter().any(|i| matches!(i, MirInst::Select { .. })));

    // 2. Container ops: TupleGetPtr, ObjVecLen, ObjVecGet, MatRows+MatCols (zero sci_mat_shape / sci_tuple_get_ptr / sci_obj_vec_len / sci_obj_vec_get)
    let f2 = mir.functions.iter().find(|f| f.name == "container_ops").unwrap();
    let f2_insts: Vec<&MirInst> = f2.blocks.iter().flat_map(|b| b.insts.iter()).collect();
    let f2_syms: Vec<&str> = f2_insts
        .iter()
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    for forbidden in [
        "sci_tuple_get_ptr",
        "sci_obj_vec_len",
        "sci_obj_vec_get",
        "sci_mat_shape",
        "sci_tuple_new",
    ] {
        assert!(!f2_syms.contains(&forbidden), "unexpected `{forbidden}` in {f2_syms:?}");
    }
    assert!(f2_insts.iter().any(|i| matches!(i, MirInst::TupleGetPtr { .. })));
    assert!(f2_insts.iter().any(|i| matches!(i, MirInst::ObjVecLen { .. })));
    assert!(f2_insts.iter().any(|i| matches!(i, MirInst::ObjVecGet { is_rc: true, .. })));
    assert!(f2_insts.iter().any(|i| matches!(i, MirInst::MatRows { .. })));
    assert!(f2_insts.iter().any(|i| matches!(i, MirInst::MatCols { .. })));

    // 3. Fused reductions + broadcast cmp + inline cross:
    //    - ZERO sci_vec_sum / sci_vec_min / sci_mat_max / sci_vec_cmp* / sci_mat_new
    //    - ZERO MirBinOp::FPow for `(a - b) .^ 2`
    let f3 = mir.functions.iter().find(|f| f.name == "fused_reduce_and_cmp").unwrap();
    let f3_insts: Vec<&MirInst> = f3.blocks.iter().flat_map(|b| b.insts.iter()).collect();
    let f3_syms: Vec<&str> = f3_insts
        .iter()
        .filter_map(|i| match i {
            MirInst::RuntimeCall { symbol, .. } => Some(symbol.as_str()),
            _ => None,
        })
        .collect();
    for forbidden in [
        "sci_vec_sum",
        "sci_vec_min",
        "sci_vec_max",
        "sci_mat_sum",
        "sci_mat_min",
        "sci_mat_max",
        "sci_vec_cmp",
        "sci_vec_cmp_scalar",
        "sci_mat_new",
    ] {
        assert!(!f3_syms.contains(&forbidden), "unexpected `{forbidden}` in {f3_syms:?}");
    }
    assert!(
        !f3_insts
            .iter()
            .any(|i| matches!(i, MirInst::Binary { op: MirBinOp::FPow, .. })),
        "`.^ 2` inside fused reduction must expand without MirBinOp::FPow"
    );
}

#[test]
fn vectorized_ad_synthesizes_single_pass_loop_free_wrappers_and_vjvp_helpers() {
    let mir = lower_src(
        r#"
use std.ad

struct Eval {
    pub fun: float
    pub grad: Option<Vec<float, ?>> = None
    pub ineq: Vec<float, ?> = []
    pub ineq_jac: Option<Vec<Vec<float, ?>, ?>> = None
    pub eq: Vec<float, ?> = []
    pub eq_jac: Option<Vec<Vec<float, ?>, ?>> = None
}

fn helper(a: float, b: float) -> float {
    sin(a) * b + a * b
}

fn scalar_fn(x: Vec<float, ?>) -> float {
    helper(x[0], x[1]) + x[2]^2
}

fn coupled_eval(x: Vec<float, ?>) -> Eval {
    let v = helper(x[0], x[1])
    Eval { fun: v, ineq: [x[0] - 1.0] }
}

fn main() -> float {
    let g = ad.grad(scalar_fn, [1.0, 2.0, 3.0])
    let (_, vg) = ad.value_and_grad(scalar_fn, [1.0, 2.0, 3.0])
    let _eval_fn = ad.value_and_grad(coupled_eval)
    g[0] + vg[1]
}
"#,
    );

    // 1. `scalar_fn__grad` is a single-block, loop-free wrapper calling `sci_vad_basis_vec` + `scalar_fn__vjvp` once
    let grad_fn = mir.functions.iter().find(|f| f.name == "scalar_fn__grad").unwrap();
    assert_eq!(grad_fn.blocks.len(), 1, "vectorized grad wrapper must be loop-free (1 block)");
    assert!(grad_fn.blocks[0].insts.iter().any(|i| matches!(
        i,
        MirInst::RuntimeCall { symbol, .. } if symbol == "sci_vad_basis_vec"
    )));
    assert!(grad_fn.blocks[0].insts.iter().any(|i| matches!(
        i,
        MirInst::Call { callee, .. } if callee == "scalar_fn__vjvp"
    )));

    // 2. `scalar_fn__value_and_grad` is a single-block wrapper calling `scalar_fn__vjvp_pair` once
    let vag_fn = mir
        .functions
        .iter()
        .find(|f| f.name == "scalar_fn__value_and_grad")
        .unwrap();
    assert_eq!(vag_fn.blocks.len(), 1, "vectorized value_and_grad wrapper must be loop-free");
    assert!(vag_fn.blocks[0].insts.iter().any(|i| matches!(
        i,
        MirInst::Call { callee, .. } if callee == "scalar_fn__vjvp_pair"
    )));

    // 3. `coupled_eval__problem_vag` is a single-block wrapper calling `coupled_eval__vjvp_pair` + `sci_opt_build_eval_from_vjvp`
    let pvag_fn = mir
        .functions
        .iter()
        .find(|f| f.name == "coupled_eval__problem_vag")
        .unwrap();
    assert_eq!(pvag_fn.blocks.len(), 1, "vectorized problem vag wrapper must be loop-free");
    assert!(pvag_fn.blocks[0].insts.iter().any(|i| matches!(
        i,
        MirInst::Call { callee, .. } if callee == "coupled_eval__vjvp_pair"
    )));
    assert!(pvag_fn.blocks[0].insts.iter().any(|i| matches!(
        i,
        MirInst::RuntimeCall { symbol, .. } if symbol == "sci_opt_build_eval_from_vjvp"
    )));

    // 4. Interprocedural helper was synthesized as `helper__vjvp_pair` with trailing `k: I64`
    let helper_vjvp = mir
        .functions
        .iter()
        .find(|f| f.name == "helper__vjvp_pair")
        .expect("interprocedural helper must be synthesized in vectorized mode");
    assert_eq!(helper_vjvp.params.last().unwrap().1, MirTy::I64);
    assert!(
        !mir.functions.iter().any(|f| f.name == "helper__jvp_pair"),
        "scalar helper__jvp_pair should not be emitted when only vectorized AD is requested"
    );
}
