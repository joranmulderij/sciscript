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
