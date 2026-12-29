use sciscript_ast::PackageSource;
use sciscript_parser::parse;
use sciscript_span::FileId;
use sciscript_ty::builtins::{
    all_modules, builtin_type_key, format_hover, global_builtins, is_known_module, lookup_builtin,
    lookup_const, lookup_type_member_by_name, module_members, resolve_callable_sig,
    resolve_method_sig, type_members, MemberKind, TypeMemberDef,
};
use sciscript_ty::{check_with_packages, CheckedProgram, ShapeDim, Ty};
use sciscript_units::Dimension;

fn checked_with_packages(src: &str, pkg_sources: &[(&[&str], &str)]) -> CheckedProgram {
    let pkgs: Vec<PackageSource> = pkg_sources
        .iter()
        .enumerate()
        .map(|(i, (path, psrc))| {
            let (program, diags) = parse(FileId((i + 1) as u32), psrc);
            assert!(!diags.has_errors(), "pkg parse errors: {:?}", diags.items());
            let doc = psrc
                .lines()
                .take_while(|l| {
                    let t = l.trim();
                    t.starts_with("//") && !t.starts_with("///")
                })
                .map(|l| l.trim().trim_start_matches("//").trim())
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            PackageSource {
                path: path.iter().map(|s| (*s).to_string()).collect(),
                name: path.last().unwrap().to_string(),
                doc: if doc.is_empty() { None } else { Some(doc) },
                source_path: None,
                program,
            }
        })
        .collect();
    let (prog, pdiags) = parse(FileId(0), src);
    assert!(!pdiags.has_errors(), "parse errors: {:?}", pdiags.items());
    let (checked, tdiags) = check_with_packages(&prog, &pkgs);
    assert!(!tdiags.has_errors(), "type errors: {:?}", tdiags.items());
    checked
}

#[test]
fn primitive_type_keys_members_and_member_formatting() {
    assert_eq!(builtin_type_key(&Ty::Vec(Box::new(Ty::float_dimless()), ShapeDim::Dynamic)), Some("Vec"));
    assert_eq!(builtin_type_key(&Ty::Str), Some("Str"));
    assert_eq!(builtin_type_key(&Ty::Bytes), Some("Bytes"));
    assert_eq!(
        builtin_type_key(&Ty::Mat(Box::new(Ty::float_dimless()), ShapeDim::Const(2), ShapeDim::Const(2))),
        Some("Mat")
    );
    assert_eq!(builtin_type_key(&Ty::Complex(Dimension::DIMENSIONLESS)), Some("Complex"));
    assert_eq!(builtin_type_key(&Ty::Struct("Beam".into())), Some("Beam"));
    assert_eq!(builtin_type_key(&Ty::Enum("Mode".into())), Some("Mode"));
    assert_eq!(builtin_type_key(&Ty::Handle("Figure".into())), Some("Figure"));
    assert_eq!(builtin_type_key(&Ty::Handle("mod:plot".into())), None);
    assert_eq!(builtin_type_key(&Ty::Int), None);

    // Format detail and signature across all MemberKind variants
    let void_m = TypeMemberDef {
        type_name: "Buf",
        name: "clear",
        params: &[],
        ret: "()",
        doc: "Clears buffer.",
        kind: MemberKind::Method,
    };
    assert_eq!(void_m.format_detail(), "fn()");
    assert_eq!(void_m.format_signature(), "fn Buf.clear()");

    let field = lookup_type_member_by_name("Mat", "T").unwrap();
    assert_eq!(field.format_detail(), "Mat<T, C, R>");
    assert_eq!(field.format_signature(), "(field) Mat.T: Mat<T, C, R>");

    let cdef = TypeMemberDef {
        type_name: "Math",
        name: "EPS",
        params: &[],
        ret: "float",
        doc: "Machine epsilon.",
        kind: MemberKind::Constant,
    };
    assert_eq!(cdef.format_detail(), "float");
    assert_eq!(cdef.format_signature(), "const Math.EPS: float");

    let mdef = TypeMemberDef {
        type_name: "std",
        name: "ode",
        params: &[],
        ret: "std.ode",
        doc: "ODE solvers.",
        kind: MemberKind::Module,
    };
    assert_eq!(mdef.format_detail(), "module std.ode");
    assert_eq!(mdef.format_signature(), "module std.ode");

    assert!(lookup_builtin("sin").is_some());
    assert!(lookup_const("PI").is_some());
    assert!(global_builtins().any(|b| b.name == "linspace"));
    assert!(!global_builtins().any(|b| b.name == "ad.deriv"));
}

#[test]
fn type_members_for_structs_impls_complex_mat_bytes_and_modules() {
    let pkg_src = r#"
pub extern type Handle {
    pub raw: float,
}
pub const SCALE: float = 2.0
pub fn make() -> Handle { make() }
impl Handle {
    pub fn reset(self) {}
}
"#;
    let src = r#"
use mypkg
struct Body {
    /// Position in meters
    x: float[m],
    v: float[m/s],
}
impl Body {
    /// Kinetic energy helper
    fn speed(self) -> float[m/s] { self.v }
}
fn main() {
    let b = Body { x: 1.0 [m], v: 2.0 [m/s] }
    let _ = b.speed()
}
"#;
    let checked = checked_with_packages(src, &[(&["mypkg"], pkg_src)]);

    // Struct fields + impl methods
    let body_members = type_members(&Ty::Struct("Body".into()), &checked);
    let bnames: Vec<&str> = body_members.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(bnames, vec!["x", "v", "speed"]);
    assert_eq!(body_members[0].kind, MemberKind::Field);
    assert!(body_members[0].doc.as_deref().unwrap().contains("Position"));
    assert_eq!(body_members[2].kind, MemberKind::Method);

    // Complex preserves physical unit on .re and .im
    let cm = type_members(&Ty::Complex(Dimension::LENGTH), &checked);
    assert_eq!(cm.len(), 2);
    assert_eq!(cm[0].name, "re");
    assert_eq!(cm[0].detail, "float[m]");
    assert_eq!(cm[1].name, "im");
    assert_eq!(cm[1].detail, "float[m]");

    // Mat, Bytes, Str, Vec, and non-member primitive Int
    let mat_m = type_members(
        &Ty::Mat(Box::new(Ty::float_dimless()), ShapeDim::Const(2), ShapeDim::Const(2)),
        &checked,
    );
    assert!(mat_m.iter().any(|m| m.name == "T") && mat_m.iter().any(|m| m.name == "shape"));
    assert_eq!(type_members(&Ty::Bytes, &checked)[0].name, "len");
    assert!(type_members(&Ty::Int, &checked).is_empty());

    // Handle("mod:mypkg") delegates to module_members (functions + consts)
    let mod_m = type_members(&Ty::Handle("mod:mypkg".into()), &checked);
    assert!(mod_m.iter().any(|m| m.name == "make" && m.kind == MemberKind::Function));
    assert!(mod_m.iter().any(|m| m.name == "SCALE" && m.kind == MemberKind::Constant));

    // Compiler-intrinsic `ad` module members and all_modules / is_known_module
    let ad_m = module_members("ad", &checked);
    assert!(ad_m.iter().any(|m| m.name == "deriv") && ad_m.iter().any(|m| m.name == "grad"));
    assert!(is_known_module("ad", &checked));
    assert!(is_known_module("mypkg", &checked));
    assert!(!is_known_module("nonexistent", &checked));
    let all = all_modules(&checked);
    assert!(all.iter().any(|m| m.name == "ad") && all.iter().any(|m| m.name == "mypkg"));
}

#[test]
fn resolve_sigs_and_hover_formatting_with_and_without_docs() {
    let nodoc_pkg = r#"
pub extern type Device {
    pub id: int,
}
pub const MAX_ID: int = 100
pub fn open(id: int) -> Device { open(id) }
impl Device {
    pub fn close(self) {}
}
"#;
    let checked = checked_with_packages("use dev\nfn main() {}\n", &[(&["dev"], nodoc_pkg)]);

    // resolve_callable_sig for core builtin, package fn, and unknown
    let sin_sig = resolve_callable_sig("sin", &checked).unwrap();
    assert!(sin_sig.label.contains("fn sin(x: float) -> float"));
    let open_sig = resolve_callable_sig("dev.open", &checked).unwrap();
    assert!(open_sig.label.contains("fn dev.open(id: int) -> Device"));
    assert!(resolve_callable_sig("dev.missing", &checked).is_none());

    // resolve_method_sig for package method and primitive intrinsic method
    let close_sig = resolve_method_sig(&Ty::Handle("Device".into()), "close", &checked).unwrap();
    assert!(close_sig.label.contains("Device.close"));
    let len_sig = resolve_method_sig(&Ty::Bytes, "len", &checked).unwrap();
    assert!(len_sig.label.contains("fn Bytes.len() -> int"));

    // format_hover across every branch:
    // 1. Core module `mod:ad`
    let h_ad = format_hover("mod:ad", &checked);
    assert!(h_ad.contains("module std.ad") && h_ad.contains("`deriv`"));
    // 2. Undocumented package module, fn, const, method, extern field
    let h_dev = format_hover("mod:dev", &checked);
    assert!(h_dev.contains("module dev") && h_dev.contains("`open`"));
    assert_eq!(format_hover("mod:ghost", &checked), "```sciscript\nmodule ghost\n```");
    assert_eq!(format_hover("dev.open", &checked), "```sciscript\nfn dev.open(id: int) -> Device\n```");
    assert_eq!(format_hover("dev.MAX_ID", &checked), "```sciscript\nconst dev.MAX_ID: int\n```");
    assert_eq!(format_hover("Device.close", &checked), "```sciscript\nfn Device.close()\n```");
    assert_eq!(format_hover("Device.id", &checked), "```sciscript\n(field) Device.id: int\n```");
    // 3. Primitive intrinsic type member (`Mat.T`) and unknown fallback
    let h_mat_t = format_hover("Mat.T", &checked);
    assert!(h_mat_t.contains("(field) Mat.T: Mat<T, C, R>") && h_mat_t.contains("transpose"));
    assert_eq!(format_hover("unknown_fn", &checked), "```sciscript\nfn unknown_fn(...)\n```");
}
