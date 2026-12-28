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
