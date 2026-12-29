use sciscript_driver::{check_source, load_package_file, parse_package_source, run_source};

#[test]
fn parse_package_source_extracts_doc_and_rejects_invalid_syntax() {
    let pkg = parse_package_source(
        &["my", "pkg"],
        "// First doc line\n// Second doc line\npub const K: float = 1.0\n",
    )
    .expect("valid package");
    assert_eq!(pkg.path, vec!["my", "pkg"]);
    assert_eq!(pkg.name, "pkg");
    assert_eq!(pkg.doc.as_deref(), Some("First doc line\nSecond doc line"));

    let err = parse_package_source(&["bad"], "fn ( { }").unwrap_err();
    assert!(err.contains("failed to parse package `bad`"));
}

#[test]
fn load_package_file_reads_disk_and_errors_when_missing() {
    let missing = std::env::temp_dir().join("sciscript_nonexistent_pkg_12345.sci");
    let _ = std::fs::remove_file(&missing);
    assert!(load_package_file(&["missing"], &missing).is_err());

    let file = std::env::temp_dir().join(format!("sciscript_pkg_test_{}.sci", std::process::id()));
    std::fs::write(&file, "// Disk pkg\npub fn double(x: float) -> float = x * 2.0\n").unwrap();
    let pkg = load_package_file(&["diskpkg"], &file).expect("should load disk package");
    let _ = std::fs::remove_file(&file);
    assert_eq!(pkg.name, "diskpkg");
    assert_eq!(pkg.doc.as_deref(), Some("Disk pkg"));
}

#[test]
fn auto_discovers_sibling_nested_mod_and_single_item_packages_without_pkg_flag() {
    let dir = std::env::temp_dir().join(format!(
        "sciscript_autodiscover_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("sub/nested")).unwrap();
    std::fs::create_dir_all(dir.join("modpkg")).unwrap();

    // 1. Sibling `mathutil.sci`
    std::fs::write(
        dir.join("mathutil.sci"),
        "// Math utility package\npub const SCALE: float = 3.0\npub fn triple(x: float) -> float = x * SCALE\n",
    )
    .unwrap();

    // 2. Package-directory layout `sub/nested/nested.sci`
    std::fs::write(
        dir.join("sub/nested/nested.sci"),
        "// Nested package\npub fn add_one(x: float) -> float = x + 1.0\n",
    )
    .unwrap();

    // 3. `modpkg/mod.sci` layout
    std::fs::write(
        dir.join("modpkg/mod.sci"),
        "// Mod-style package\npub fn half(x: float) -> float = x * 0.5\n",
    )
    .unwrap();

    let main_file = dir.join("main.sci");
    let main_src = r#"
use mathutil.triple
use sub.nested
use modpkg

fn main() {
    let a = triple(4.0)
    let b = nested.add_one(a)
    let c = modpkg.half(b)
    assert abs(c - 6.5) < 1e-12
}
"#;
    std::fs::write(&main_file, main_src).unwrap();

    let res = check_source(&main_file.display().to_string(), main_src);
    assert!(
        !res.diags.has_errors(),
        "unexpected errors:\n{}",
        res.diags.render_all(&res.sources)
    );
    run_source(&main_file.display().to_string(), main_src)
        .expect("auto-discovered packages should execute cleanly via JIT");

    // Broken sibling package produces a clear E0215 diagnostic on `use`
    std::fs::write(dir.join("broken.sci"), "pub fn ( {\n").unwrap();
    let bad_file = dir.join("use_broken.sci");
    let bad_src = "use broken\nfn main() {}\n";
    let bad_res = check_source(&bad_file.display().to_string(), bad_src);
    assert!(bad_res.diags.has_errors());
    assert!(bad_res.diags.render_all(&bad_res.sources).contains("E0215"));

    // Strict selective import on custom package: `use mathutil.{SCALE}` does NOT bind `mathutil`
    let strict_err_file = dir.join("strict_err.sci");
    let strict_err_src = "use mathutil.{SCALE}\nfn main() { let x = mathutil.triple(SCALE) }\n";
    let strict_err = check_source(&strict_err_file.display().to_string(), strict_err_src);
    assert!(
        strict_err.diags.has_errors(),
        "expected error when calling `mathutil.triple` with only `use mathutil.{{SCALE}}`"
    );
    assert!(strict_err.diags.render_all(&strict_err.sources).contains("E0202"));

    // Explicit `use mathutil.{self, SCALE}` and single-item alias `use mathutil.triple as mul3` both work in JIT
    let strict_ok_file = dir.join("strict_ok.sci");
    let strict_ok_src = r#"
use mathutil.{self, SCALE}
use mathutil.triple as mul3

fn main() {
    assert abs(mathutil.triple(2.0) - 6.0) < 1e-12
    assert abs(mul3(SCALE) - 9.0) < 1e-12
}
"#;
    run_source(&strict_ok_file.display().to_string(), strict_ok_src)
        .expect("strict `{self, ...}` and aliased single-item imports should execute cleanly");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_file_package_structs_defaults_and_dynamic_matrix_ops() {
    let dir = std::env::temp_dir().join(format!(
        "sciscript_pkg_structs_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("sub")).unwrap();

    std::fs::write(
        dir.join("sub/matutil.sci"),
        r#"
pub fn diag_mat(n: int) -> Mat<float, ?, ?> {
    var m = zeros(n, n)
    for i in 0..n {
        m[i, i] = (i + 1) as float
    }
    m
}
"#,
    )
    .unwrap();

    std::fs::write(
        dir.join("model.sci"),
        r#"
use sub.matutil

pub struct Boxed {
    pub x: float
    pub scale: float = 10.0
}

impl Boxed {
    pub fn scaled(self) -> float {
        self.x * self.scale
    }

    pub fn solve_diag(self, n: int) -> Vec<float, ?> {
        let m = matutil.diag_mat(n)
        let rhs = self.scaled() * ones(n)
        m.T \ rhs
    }
}
"#,
    )
    .unwrap();

    let main_file = dir.join("main.sci");
    let main_src = r#"
use model.{Boxed}

fn main() {
    let b = Boxed { x: 1.5 }
    assert abs(b.scaled() - 15.0) < 1e-12
    let sol = b.solve_diag(3)
    assert abs(sol[0] - 15.0) < 1e-12
    assert abs(sol[1] - 7.5) < 1e-12
    assert abs(sol[2] - 5.0) < 1e-12
}
"#;
    std::fs::write(&main_file, main_src).unwrap();

    let res = check_source(&main_file.display().to_string(), main_src);
    assert!(
        !res.diags.has_errors(),
        "unexpected errors:\n{}",
        res.diags.render_all(&res.sources)
    );
    run_source(&main_file.display().to_string(), main_src)
        .expect("multi-file structs, defaults, and matrix ops should execute cleanly");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn enums_variants_match_and_impl_work_across_modules() {
    let dir = std::env::temp_dir().join(format!(
        "sciscript_pkg_enums_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    std::fs::write(
        dir.join("shapes.sci"),
        r#"
pub enum Shape {
    Point
    Circle(r: float)
    Rect(w: float, h: float)
}

impl Shape {
    pub fn area(self) -> float {
        match self {
            Shape.Point => 0.0
            Shape.Circle(r) => PI * r * r
            Shape.Rect(w, h) => w * h
        }
    }

    pub fn dims(self) -> Vec<float, ?> {
        match self {
            Point => []
            Circle(r) => [r]
            Rect(w, h) => [w, h]
        }
    }
}
"#,
    )
    .unwrap();

    let main_file = dir.join("main.sci");
    let main_src = r#"
use shapes
use shapes.{Shape}

fn main() {
    let p = Shape.Point
    let c = Shape.Circle(r: 2.0)
    let r = shapes.Shape.Rect(3.0, 4.0)
    let all = [p, c, r]

    assert abs(all[0].area() - 0.0) < 1e-12
    assert abs(all[1].area() - 4.0 * PI) < 1e-12
    assert abs(all[2].area() - 12.0) < 1e-12
    assert all[0].dims().len() == 0
    assert all[1].dims().len() == 1
    assert all[2].dims().len() == 2

    let label = match all[2] {
        Shape.Point => "pt"
        Shape.Circle(_) => "circ"
        Shape.Rect(w, h) if w < h => "tall"
        Shape.Rect(_, _) => "wide"
    }
    assert label == "tall"
}
"#;
    std::fs::write(&main_file, main_src).unwrap();

    let res = check_source(&main_file.display().to_string(), main_src);
    assert!(
        !res.diags.has_errors(),
        "unexpected errors:\n{}",
        res.diags.render_all(&res.sources)
    );
    run_source(&main_file.display().to_string(), main_src)
        .expect("cross-module enums, variants, impls, and match should execute cleanly");

    let _ = std::fs::remove_dir_all(&dir);
}
