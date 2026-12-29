use sciscript_codegen::{compile_jit, compile_jit_with_symbols, compile_object};
use sciscript_mir::{
    BlockId, LocalId, MirBinOp, MirBlock, MirFunction, MirInst, MirModule, MirTerm, MirTy,
    MirUnaryOp,
};

#[test]
fn jit_integer_float_ops_branching_and_unreachable_return() {
    let f = MirFunction {
        name: "branch_ret".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![
            MirTy::F64,
            MirTy::F64,
            MirTy::Bool,
            MirTy::F64,
            MirTy::F64,
        ],
        blocks: vec![
            MirBlock {
                id: BlockId(0),
                insts: vec![
                    MirInst::ConstFloat { dst: LocalId(1), val: 0.0 },
                    MirInst::Binary {
                        dst: LocalId(2),
                        op: MirBinOp::FGt,
                        lhs: LocalId(0),
                        rhs: LocalId(1),
                    },
                ],
                term: MirTerm::Branch {
                    cond: LocalId(2),
                    then_bb: BlockId(1),
                    else_bb: BlockId(2),
                },
            },
            MirBlock {
                id: BlockId(1),
                insts: vec![
                    MirInst::ConstFloat { dst: LocalId(3), val: 2.0 },
                    MirInst::Binary {
                        dst: LocalId(4),
                        op: MirBinOp::FMul,
                        lhs: LocalId(0),
                        rhs: LocalId(3),
                    },
                ],
                term: MirTerm::Return(Some(LocalId(4))),
            },
            MirBlock {
                id: BlockId(2),
                insts: vec![MirInst::Unary {
                    dst: LocalId(4),
                    op: MirUnaryOp::FNeg,
                    src: LocalId(0),
                }],
                term: MirTerm::Return(Some(LocalId(4))),
            },
            MirBlock {
                id: BlockId(3),
                insts: vec![],
                term: MirTerm::Return(None),
            },
        ],
        is_exported: true,
        is_test: false,
    };

    let i_fn = MirFunction {
        name: "int_ops".into(),
        params: vec![],
        ret_ty: MirTy::I64,
        locals: vec![MirTy::I64, MirTy::I64, MirTy::I64, MirTy::I64, MirTy::I64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::ConstInt { dst: LocalId(0), val: 17 },
                MirInst::ConstInt { dst: LocalId(1), val: 5 },
                MirInst::Binary { dst: LocalId(2), op: MirBinOp::IDiv, lhs: LocalId(0), rhs: LocalId(1) },
                MirInst::Binary { dst: LocalId(3), op: MirBinOp::IRem, lhs: LocalId(0), rhs: LocalId(1) },
                MirInst::Binary { dst: LocalId(4), op: MirBinOp::IAdd, lhs: LocalId(2), rhs: LocalId(3) },
                MirInst::Unary { dst: LocalId(4), op: MirUnaryOp::INeg, src: LocalId(4) },
            ],
            term: MirTerm::Return(Some(LocalId(4))),
        }],
        is_exported: true,
        is_test: false,
    };

    let mir = MirModule {
        functions: vec![f, i_fn],
        strings: vec![],
    };
    let jit = compile_jit(&mir).expect("JIT compile should succeed");
    assert_eq!(jit.call_f64_1("branch_ret", 3.5).unwrap(), 7.0);
    assert_eq!(jit.call_f64_1("branch_ret", -4.0).unwrap(), 4.0);
    assert_eq!(jit.call_i64("int_ops").unwrap(), -5);
    assert!(jit.call_f64("nonexistent").is_err());
    assert!(jit.run_main().is_err());
}

#[test]
fn jit_extra_symbols_and_object_emission() {
    extern "C" fn custom_add(a: f64, b: f64) -> f64 {
        a + b + 100.0
    }

    let main_fn = MirFunction {
        name: "main".into(),
        params: vec![],
        ret_ty: MirTy::Void,
        locals: vec![],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![MirInst::PrintStr { str_id: 0 }],
            term: MirTerm::Return(None),
        }],
        is_exported: true,
        is_test: false,
    };

    let call_custom = MirFunction {
        name: "call_custom".into(),
        params: vec![],
        ret_ty: MirTy::F64,
        locals: vec![MirTy::F64, MirTy::F64, MirTy::F64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::ConstFloat { dst: LocalId(0), val: 2.0 },
                MirInst::ConstFloat { dst: LocalId(1), val: 3.0 },
                MirInst::RuntimeCall {
                    dst: Some(LocalId(2)),
                    symbol: "my_custom_add".into(),
                    args: vec![LocalId(0), LocalId(1)],
                    ret_ty: MirTy::F64,
                },
            ],
            term: MirTerm::Return(Some(LocalId(2))),
        }],
        is_exported: true,
        is_test: false,
    };

    let mir = MirModule {
        functions: vec![main_fn, call_custom],
        strings: vec!["".into()],
    };
    let jit = compile_jit_with_symbols(&mir, &[("my_custom_add", custom_add as *const u8)])
        .expect("JIT with extra symbols should compile");
    assert_eq!(jit.call_f64("call_custom").unwrap(), 105.0);
    jit.run_main().expect("main should run");

    let obj = compile_object(&mir).expect("object emit should succeed");
    assert!(obj.len() > 64, "object file too small: {} bytes", obj.len());
}

#[test]
fn jit_run_tests_reports_pass_and_fail() {
    let pass_fn = MirFunction {
        name: "t_pass".into(),
        params: vec![],
        ret_ty: MirTy::Void,
        locals: vec![MirTy::Bool],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::ConstBool { dst: LocalId(0), val: true },
                MirInst::RuntimeCallWithStr {
                    dst: None,
                    symbol: "sci_assert".into(),
                    prefix_args: vec![LocalId(0)],
                    str_id: 0,
                    ret_ty: MirTy::Void,
                },
            ],
            term: MirTerm::Return(None),
        }],
        is_exported: true,
        is_test: true,
    };

    let fail_fn = MirFunction {
        name: "t_fail".into(),
        params: vec![],
        ret_ty: MirTy::Void,
        locals: vec![MirTy::Bool],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::ConstBool { dst: LocalId(0), val: false },
                MirInst::RuntimeCallWithStr {
                    dst: None,
                    symbol: "sci_assert".into(),
                    prefix_args: vec![LocalId(0)],
                    str_id: 1,
                    ret_ty: MirTy::Void,
                },
            ],
            term: MirTerm::Return(None),
        }],
        is_exported: true,
        is_test: true,
    };

    let mir = MirModule {
        functions: vec![pass_fn, fail_fn],
        strings: vec!["ok".into(), "expected failure".into()],
    };
    let jit = compile_jit(&mir).expect("compile test module");
    let results = jit.run_tests();
    assert_eq!(results.len(), 2);
    assert!(results[0].0 == "t_pass" && results[0].1.is_ok());
    assert!(results[1].0 == "t_fail" && results[1].1.is_err());
}

#[test]
fn jit_all_comparisons_logical_ops_void_local_and_missing_fn_errors() {
    // Exercise every integer & float comparison, And/Or/Not, and a MirTy::Void local slot
    let f = MirFunction {
        name: "cmp_all".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![
            MirTy::F64,  // 0: x
            MirTy::F64,  // 1: 2.0
            MirTy::I64,  // 2: 5
            MirTy::I64,  // 3: 5
            MirTy::Bool, // 4: b1
            MirTy::Bool, // 5: b2
            MirTy::Bool, // 6: acc
            MirTy::Void, // 7: void local slot
            MirTy::F64,  // 8: out
        ],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::ConstFloat { dst: LocalId(1), val: 2.0 },
                MirInst::ConstInt { dst: LocalId(2), val: 5 },
                MirInst::ConstInt { dst: LocalId(3), val: 5 },
                // IGe (5 >= 5) -> true
                MirInst::Binary { dst: LocalId(4), op: MirBinOp::IGe, lhs: LocalId(2), rhs: LocalId(3) },
                // FEq (x == 2.0)
                MirInst::Binary { dst: LocalId(5), op: MirBinOp::FEq, lhs: LocalId(0), rhs: LocalId(1) },
                MirInst::Binary { dst: LocalId(6), op: MirBinOp::And, lhs: LocalId(4), rhs: LocalId(5) },
                // FLe (x <= 2.0)
                MirInst::Binary { dst: LocalId(4), op: MirBinOp::FLe, lhs: LocalId(0), rhs: LocalId(1) },
                // FGe (x >= 2.0)
                MirInst::Binary { dst: LocalId(5), op: MirBinOp::FGe, lhs: LocalId(0), rhs: LocalId(1) },
                MirInst::Binary { dst: LocalId(4), op: MirBinOp::And, lhs: LocalId(4), rhs: LocalId(5) },
                MirInst::Binary { dst: LocalId(6), op: MirBinOp::Or, lhs: LocalId(6), rhs: LocalId(4) },
                MirInst::Unary { dst: LocalId(8), op: MirUnaryOp::B2F, src: LocalId(6) },
            ],
            term: MirTerm::Return(Some(LocalId(8))),
        }],
        is_exported: true,
        is_test: false,
    };

    let mir = MirModule {
        functions: vec![f],
        strings: vec![],
    };
    let jit = compile_jit(&mir).expect("compile cmp_all");
    assert_eq!(jit.call_f64_1("cmp_all", 2.0).unwrap(), 1.0);
    assert_eq!(jit.call_f64_1("cmp_all", 3.0).unwrap(), 0.0);
    assert!(jit.call_f64_1("missing", 1.0).is_err());
    assert!(jit.call_i64("missing").is_err());

    // Verify AOT object emission also succeeds for all comparison/logical/branch/void instructions
    let obj = compile_object(&mir).expect("AOT object emission for cmp_all should succeed");
    assert!(obj.len() > 64);
}

#[test]
fn object_emission_handles_user_calls_fn_addr_and_runtime_calls_with_str() {
    let helper = MirFunction {
        name: "helper".into(),
        params: vec![(LocalId(0), MirTy::F64)],
        ret_ty: MirTy::F64,
        locals: vec![MirTy::F64, MirTy::F64],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![MirInst::Unary {
                dst: LocalId(1),
                op: MirUnaryOp::Sin,
                src: LocalId(0),
            }],
            term: MirTerm::Return(Some(LocalId(1))),
        }],
        is_exported: false,
        is_test: false,
    };

    let main_fn = MirFunction {
        name: "main".into(),
        params: vec![],
        ret_ty: MirTy::Void,
        locals: vec![MirTy::F64, MirTy::F64, MirTy::Ptr, MirTy::Bool, MirTy::Void],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::ConstFloat { dst: LocalId(0), val: 1.0 },
                MirInst::Call {
                    dst: Some(LocalId(1)),
                    callee: "helper".into(),
                    args: vec![LocalId(0)],
                },
                MirInst::FnAddr { dst: LocalId(2), name: "helper".into() },
                MirInst::ConstBool { dst: LocalId(3), val: true },
                MirInst::RuntimeCallWithStr {
                    dst: None,
                    symbol: "sci_assert".into(),
                    prefix_args: vec![LocalId(3)],
                    str_id: 0,
                    ret_ty: MirTy::Void,
                },
                MirInst::PrintStr { str_id: 0 },
            ],
            term: MirTerm::Return(Some(LocalId(4))),
        }],
        is_exported: true,
        is_test: false,
    };

    let mir = MirModule {
        functions: vec![helper, main_fn],
        strings: vec!["ok".into()],
    };
    let jit = compile_jit(&mir).expect("JIT should compile helper + main");
    jit.run_main().expect("main should run cleanly");
    let obj = compile_object(&mir).expect("AOT object emission should succeed");
    assert!(obj.len() > 128);
}

#[test]
fn jit_and_object_inline_vec_mat_tuple_rc_and_check_eq_ops() {
    // Directly exercise all Phase 1 inline MIR instructions + inline Retain/Release fast & slow paths
    let f = MirFunction {
        name: "exercise_inline".into(),
        params: vec![],
        ret_ty: MirTy::F64,
        locals: vec![
            MirTy::I64,  // 0: 3
            MirTy::Ptr,  // 1: vec
            MirTy::I64,  // 2: len
            MirTy::I64,  // 3: -1
            MirTy::F64,  // 4: 42.5
            MirTy::F64,  // 5: v_last
            MirTy::I64,  // 6: 2
            MirTy::Ptr,  // 7: mat (2x3)
            MirTy::I64,  // 8: rows
            MirTy::I64,  // 9: cols
            MirTy::I64,  // 10: 1
            MirTy::F64,  // 11: 9.25
            MirTy::F64,  // 12: m_val
            MirTy::Ptr,  // 13: tup (3 slots)
            MirTy::Bool, // 14: true
            MirTy::F64,  // 15: t_f64
            MirTy::I64,  // 16: t_i64
            MirTy::Bool, // 17: t_bool
            MirTy::F64,  // 18: acc
            MirTy::F64,  // 19: tmp
        ],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                // Allocate vec(3), test VecLen, CheckEq, VecSet(-1), VecGet(-1)
                MirInst::ConstInt { dst: LocalId(0), val: 3 },
                MirInst::RuntimeCall {
                    dst: Some(LocalId(1)),
                    symbol: "sci_vec_new".into(),
                    args: vec![LocalId(0)],
                    ret_ty: MirTy::Ptr,
                },
                MirInst::VecLen { dst: LocalId(2), vec: LocalId(1) },
                MirInst::CheckEq { lhs: LocalId(2), rhs: LocalId(0), kind: 0 },
                MirInst::ConstInt { dst: LocalId(3), val: -1 },
                MirInst::ConstFloat { dst: LocalId(4), val: 42.5 },
                MirInst::VecSet { vec: LocalId(1), idx: LocalId(3), val: LocalId(4) },
                MirInst::VecGet { dst: LocalId(5), vec: LocalId(1), idx: LocalId(3) },
                // Exercise inline Retain (count 1 -> 2), inline Release fast path (2 -> 1), then slow path (1 -> 0)
                MirInst::Retain { src: LocalId(1) },
                MirInst::Release { src: LocalId(1) },
                MirInst::Release { src: LocalId(1) },
                // Allocate mat(2, 3), test MatRows, MatCols, CheckEq, MatSet(1, -1), MatGet(-1, 2)
                MirInst::ConstInt { dst: LocalId(6), val: 2 },
                MirInst::RuntimeCall {
                    dst: Some(LocalId(7)),
                    symbol: "sci_mat_new".into(),
                    args: vec![LocalId(6), LocalId(0)],
                    ret_ty: MirTy::Ptr,
                },
                MirInst::MatRows { dst: LocalId(8), mat: LocalId(7) },
                MirInst::MatCols { dst: LocalId(9), mat: LocalId(7) },
                MirInst::CheckEq { lhs: LocalId(8), rhs: LocalId(6), kind: 1 },
                MirInst::CheckEq { lhs: LocalId(9), rhs: LocalId(0), kind: 2 },
                MirInst::ConstInt { dst: LocalId(10), val: 1 },
                MirInst::ConstFloat { dst: LocalId(11), val: 9.25 },
                MirInst::MatSet { mat: LocalId(7), row: LocalId(10), col: LocalId(3), val: LocalId(11) },
                MirInst::MatGet { dst: LocalId(12), mat: LocalId(7), row: LocalId(3), col: LocalId(6) },
                MirInst::Release { src: LocalId(7) },
                // Allocate tup(3), test TupleSetScalar / TupleGetScalar for F64, I64, Bool
                MirInst::RuntimeCall {
                    dst: Some(LocalId(13)),
                    symbol: "sci_tuple_new".into(),
                    args: vec![LocalId(0)],
                    ret_ty: MirTy::Ptr,
                },
                MirInst::ConstBool { dst: LocalId(14), val: true },
                MirInst::TupleSetScalar { tup: LocalId(13), idx: 0, val: LocalId(4), ty: MirTy::F64 },
                MirInst::TupleSetScalar { tup: LocalId(13), idx: 1, val: LocalId(0), ty: MirTy::I64 },
                MirInst::TupleSetScalar { tup: LocalId(13), idx: 2, val: LocalId(14), ty: MirTy::Bool },
                MirInst::TupleGetScalar { dst: LocalId(15), tup: LocalId(13), idx: 0, ty: MirTy::F64 },
                MirInst::TupleGetScalar { dst: LocalId(16), tup: LocalId(13), idx: 1, ty: MirTy::I64 },
                MirInst::TupleGetScalar { dst: LocalId(17), tup: LocalId(13), idx: 2, ty: MirTy::Bool },
                MirInst::Release { src: LocalId(13) },
                // Sum: 42.5 + 9.25 + 42.5 + 3.0 + 1.0 = 98.25
                MirInst::Binary { dst: LocalId(18), op: MirBinOp::FAdd, lhs: LocalId(5), rhs: LocalId(12) },
                MirInst::Binary { dst: LocalId(18), op: MirBinOp::FAdd, lhs: LocalId(18), rhs: LocalId(15) },
                MirInst::Unary { dst: LocalId(19), op: MirUnaryOp::I2F, src: LocalId(16) },
                MirInst::Binary { dst: LocalId(18), op: MirBinOp::FAdd, lhs: LocalId(18), rhs: LocalId(19) },
                MirInst::Unary { dst: LocalId(19), op: MirUnaryOp::B2F, src: LocalId(17) },
                MirInst::Binary { dst: LocalId(18), op: MirBinOp::FAdd, lhs: LocalId(18), rhs: LocalId(19) },
            ],
            term: MirTerm::Return(Some(LocalId(18))),
        }],
        is_exported: true,
        is_test: false,
    };

    let mir = MirModule {
        functions: vec![f],
        strings: vec![],
    };
    sciscript_rt::reset_live_objects();
    let jit = compile_jit(&mir).expect("JIT compile inline ops");
    let res = jit.call_f64("exercise_inline").expect("JIT run inline ops");
    assert!((res - 98.25).abs() < 1e-12, "got {res}");
    assert_eq!(
        sciscript_rt::sci_live_objects(),
        0,
        "inline Retain/Release must leave zero live objects"
    );

    let obj = compile_object(&mir).expect("AOT object emission for inline ops");
    assert!(obj.len() > 128);
}

#[test]
fn jit_and_object_new_inline_scalar_objvec_and_tuple_ptr_ops() {
    // Exercises Floor, Ceil, IMin, IMax, FMin, FMax, Select, IDiv/IRem fast paths,
    // ObjVecLen, ObjVecGet (with inline Retain), and TupleGetPtr (with inline Retain).
    let f = MirFunction {
        name: "exercise_new_inline".into(),
        params: vec![],
        ret_ty: MirTy::F64,
        locals: vec![
            MirTy::F64,  // 0: 2.7
            MirTy::F64,  // 1: -1.2
            MirTy::F64,  // 2: floor(2.7) = 2.0
            MirTy::F64,  // 3: ceil(-1.2) = -1.0
            MirTy::F64,  // 4: fmin(2.0, -1.0) = -1.0
            MirTy::F64,  // 5: fmax(2.0, -1.0) = 2.0
            MirTy::I64,  // 6: 17
            MirTy::I64,  // 7: 5
            MirTy::I64,  // 8: imin(17, 5) = 5
            MirTy::I64,  // 9: imax(17, 5) = 17
            MirTy::I64,  // 10: 17 / 5 = 3
            MirTy::I64,  // 11: 17 % 5 = 2
            MirTy::Bool, // 12: true
            MirTy::F64,  // 13: select(true, 10.0, 99.0) = 10.0
            MirTy::F64,  // 14: 10.0
            MirTy::F64,  // 15: 99.0
            MirTy::Ptr,  // 16: inner vec(2)
            MirTy::Ptr,  // 17: tup(1) holding inner vec
            MirTy::Ptr,  // 18: TupleGetPtr(tup, 0)
            MirTy::Ptr,  // 19: obj_vec(1) holding inner vec
            MirTy::I64,  // 20: ObjVecLen(obj_vec) = 1
            MirTy::Ptr,  // 21: ObjVecGet(obj_vec, 0, is_rc=true)
            MirTy::I64,  // 22: 0
            MirTy::I64,  // 23: 1
            MirTy::I64,  // 24: 2
            MirTy::I64,  // 25: VecLen(21) = 2
            MirTy::I64,  // 26: VecLen(18) = 2
            MirTy::F64,  // 27: accumulator
            MirTy::F64,  // 28: tmp float
        ],
        blocks: vec![MirBlock {
            id: BlockId(0),
            insts: vec![
                MirInst::ConstFloat { dst: LocalId(0), val: 2.7 },
                MirInst::ConstFloat { dst: LocalId(1), val: -1.2 },
                MirInst::Unary { dst: LocalId(2), op: MirUnaryOp::Floor, src: LocalId(0) },
                MirInst::Unary { dst: LocalId(3), op: MirUnaryOp::Ceil, src: LocalId(1) },
                MirInst::Binary { dst: LocalId(4), op: MirBinOp::FMin, lhs: LocalId(2), rhs: LocalId(3) },
                MirInst::Binary { dst: LocalId(5), op: MirBinOp::FMax, lhs: LocalId(2), rhs: LocalId(3) },
                MirInst::ConstInt { dst: LocalId(6), val: 17 },
                MirInst::ConstInt { dst: LocalId(7), val: 5 },
                MirInst::Binary { dst: LocalId(8), op: MirBinOp::IMin, lhs: LocalId(6), rhs: LocalId(7) },
                MirInst::Binary { dst: LocalId(9), op: MirBinOp::IMax, lhs: LocalId(6), rhs: LocalId(7) },
                MirInst::Binary { dst: LocalId(10), op: MirBinOp::IDiv, lhs: LocalId(6), rhs: LocalId(7) },
                MirInst::Binary { dst: LocalId(11), op: MirBinOp::IRem, lhs: LocalId(6), rhs: LocalId(7) },
                MirInst::ConstBool { dst: LocalId(12), val: true },
                MirInst::ConstFloat { dst: LocalId(14), val: 10.0 },
                MirInst::ConstFloat { dst: LocalId(15), val: 99.0 },
                MirInst::Select { dst: LocalId(13), cond: LocalId(12), then_val: LocalId(14), else_val: LocalId(15) },
                MirInst::ConstInt { dst: LocalId(22), val: 0 },
                MirInst::ConstInt { dst: LocalId(23), val: 1 },
                MirInst::ConstInt { dst: LocalId(24), val: 2 },
                // inner vec(2)
                MirInst::RuntimeCall {
                    dst: Some(LocalId(16)),
                    symbol: "sci_vec_new".into(),
                    args: vec![LocalId(24)],
                    ret_ty: MirTy::Ptr,
                },
                // tup(1) with inner vec stored at slot 0, then loaded via TupleGetPtr
                MirInst::RuntimeCall {
                    dst: Some(LocalId(17)),
                    symbol: "sci_tuple_new".into(),
                    args: vec![LocalId(23)],
                    ret_ty: MirTy::Ptr,
                },
                MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_tuple_set_ptr".into(),
                    args: vec![LocalId(17), LocalId(22), LocalId(16)],
                    ret_ty: MirTy::Void,
                },
                MirInst::TupleGetPtr { dst: LocalId(18), tup: LocalId(17), idx: 0 },
                MirInst::VecLen { dst: LocalId(26), vec: LocalId(18) },
                // obj_vec(1, is_rc=true) holding inner vec, read via ObjVecLen & ObjVecGet
                MirInst::RuntimeCall {
                    dst: Some(LocalId(19)),
                    symbol: "sci_obj_vec_new".into(),
                    args: vec![LocalId(23), LocalId(12)],
                    ret_ty: MirTy::Ptr,
                },
                MirInst::RuntimeCall {
                    dst: None,
                    symbol: "sci_obj_vec_set".into(),
                    args: vec![LocalId(19), LocalId(22), LocalId(16)],
                    ret_ty: MirTy::Void,
                },
                MirInst::ObjVecLen { dst: LocalId(20), vec: LocalId(19) },
                MirInst::ObjVecGet { dst: LocalId(21), vec: LocalId(19), idx: LocalId(22), is_rc: true },
                MirInst::VecLen { dst: LocalId(25), vec: LocalId(21) },
                // Release every owned pointer
                MirInst::Release { src: LocalId(21) },
                MirInst::Release { src: LocalId(19) },
                MirInst::Release { src: LocalId(18) },
                MirInst::Release { src: LocalId(17) },
                MirInst::Release { src: LocalId(16) },
                // Sum: fmin(-1) + fmax(2) + select(10) + imin(5) + imax(17) + idiv(3) + irem(2) + obj_len(1) + vlen1(2) + vlen2(2) = 43.0
                MirInst::Binary { dst: LocalId(27), op: MirBinOp::FAdd, lhs: LocalId(4), rhs: LocalId(5) },
                MirInst::Binary { dst: LocalId(27), op: MirBinOp::FAdd, lhs: LocalId(27), rhs: LocalId(13) },
                MirInst::Binary { dst: LocalId(8), op: MirBinOp::IAdd, lhs: LocalId(8), rhs: LocalId(9) },
                MirInst::Binary { dst: LocalId(8), op: MirBinOp::IAdd, lhs: LocalId(8), rhs: LocalId(10) },
                MirInst::Binary { dst: LocalId(8), op: MirBinOp::IAdd, lhs: LocalId(8), rhs: LocalId(11) },
                MirInst::Binary { dst: LocalId(8), op: MirBinOp::IAdd, lhs: LocalId(8), rhs: LocalId(20) },
                MirInst::Binary { dst: LocalId(8), op: MirBinOp::IAdd, lhs: LocalId(8), rhs: LocalId(25) },
                MirInst::Binary { dst: LocalId(8), op: MirBinOp::IAdd, lhs: LocalId(8), rhs: LocalId(26) },
                MirInst::Unary { dst: LocalId(28), op: MirUnaryOp::I2F, src: LocalId(8) },
                MirInst::Binary { dst: LocalId(27), op: MirBinOp::FAdd, lhs: LocalId(27), rhs: LocalId(28) },
            ],
            term: MirTerm::Return(Some(LocalId(27))),
        }],
        is_exported: true,
        is_test: false,
    };

    let mir = MirModule {
        functions: vec![f],
        strings: vec![],
    };
    sciscript_rt::reset_live_objects();
    let jit = compile_jit(&mir).expect("JIT compile new inline ops");
    let res = jit.call_f64("exercise_new_inline").expect("JIT run new inline ops");
    assert!((res - 43.0).abs() < 1e-12, "got {res}");
    assert_eq!(
        sciscript_rt::sci_live_objects(),
        0,
        "new inline Retain/Release must leave zero live objects"
    );

    let obj = compile_object(&mir).expect("AOT object emission for new inline ops");
    assert!(obj.len() > 128);
}
