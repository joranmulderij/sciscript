use sciscript_mir::{lower_program, BlockId, MirInst, MirModule, MirTerm};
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
        "sci_vec_set",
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
