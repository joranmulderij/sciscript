//! End-to-end integration tests compiling SciScript source to native machine code
//! via Cranelift JIT and standalone AOT native binaries.

use sciscript_driver::{build_native_executable, check_source, compile_to_jit, run_source};
use std::process::Command;

#[test]
fn jit_units_and_conversions() {
    let src = r#"
fn compute_speed_kmh() -> float {
    let d1 = 2.5 [km]
    let d2 = 500.0 [m]
    let t  = 5.0 [min]
    let speed = (d1 + d2) / t     // 3000 m / 300 s = 10 m/s = 36 km/h
    speed in [km/h]
}

fn boiling_kelvin() -> float {
    let t = 100.0 [degC]
    t in [K]
}
"#;
    let jit = compile_to_jit("units.sci", src).expect("should compile");
    let kmh = jit.call_f64("compute_speed_kmh").unwrap();
    assert!((kmh - 36.0).abs() < 1e-10, "expected 36.0, got {kmh}");

    let k = jit.call_f64("boiling_kelvin").unwrap();
    assert!((k - 373.15).abs() < 1e-10, "expected 373.15, got {k}");
}

#[test]
fn jit_truss_linear_solve_and_energy() {
    let src = r#"
fn strain_energy() -> float[J] {
    let K = [
         200.0, -100.0,    0.0;
        -100.0,  200.0, -100.0;
           0.0, -100.0,  100.0
    ] [N/m]
    let f = [0.0, 50.0, 100.0] [N]
    let u = K \ f                 // [1.5, 3.0, 4.0] [m]
    0.5 * dot(f, u)               // 0.5 * (0 + 150 + 400) = 275.0 [J]
}
"#;
    let jit = compile_to_jit("truss.sci", src).expect("should compile");
    let e = jit.call_f64("strain_energy").unwrap();
    assert!((e - 275.0).abs() < 1e-10, "expected 275.0 J, got {e}");
}

#[test]
fn jit_forward_mode_autodiff_exact() {
    let src = r#"
fn f(x: float) -> float {
    x^3 * sin(x) + exp(-0.5 * x)
}

fn df_at(x: float) -> float {
    ad.deriv(f, x)
}
"#;
    let jit = compile_to_jit("ad.sci", src).expect("should compile");
    for x in [0.0, 0.7, 1.5, 2.3, -1.2] {
        let got = jit.call_f64_1("df_at", x).unwrap();
        let exact = 3.0 * x * x * x.sin() + x.powi(3) * x.cos() - 0.5 * (-0.5 * x).exp();
        assert!(
            (got - exact).abs() < 1e-11,
            "at x={x}: got {got}, exact {exact}"
        );
    }
}

#[test]
fn jit_autodiff_preserves_units() {
    let src = r#"
fn trajectory(t: float[s]) -> float[m] {
    let v0 = 20.0 [m/s]
    let g  = 9.81 [m/s^2]
    v0 * t - 0.5 * g * t^2
}

fn velocity_at_1_5() -> float[m/s] {
    ad.deriv(trajectory, 1.5 [s])
}
"#;
    let jit = compile_to_jit("kinematics.sci", src).expect("should compile");
    let v = jit.call_f64("velocity_at_1_5").unwrap();
    let expected = 20.0 - 9.81 * 1.5;
    assert!((v - expected).abs() < 1e-11, "got {v}, expected {expected}");
}

#[test]
fn jit_ode_harmonic_oscillator_and_svg_plot() {
    let svg_path = std::env::temp_dir().join("sciscript_test_oscillator.svg");
    let _ = std::fs::remove_file(&svg_path);
    let svg_str = svg_path.display().to_string().replace('\\', "/");

    let src = format!(
        r#"
use std.ode
use std.plot

fn osc_rhs(t: float[s], y: Vec<float, 2>) -> Vec<float, 2> {{
    let mass      = 2.0
    let stiffness = 50.0
    let damping   = 0.8
    let x = y[0]
    let v = y[1]
    [v, -(stiffness * x + damping * v) / mass]
}}

fn run_osc() -> float {{
    let y0 = [0.25, 0.0]
    let sol: OdeSolution = ode.solve(osc_rhs, y0: y0, t_span: (0.0 [s], 4.0 [s]))?

    let xs = sol.y[0]
    let fig = plot.figure(title: "Damped Harmonic Oscillator")
    fig.line(sol.t in [s], xs * 100.0, label: "x(t) [cm]")
    fig.xlabel("Time [s]")
    fig.ylabel("Displacement [cm]")
    fig.save("{svg_str}")

    // Return final position in meters
    xs[-1]
}}
"#
    );

    let jit = compile_to_jit("osc.sci", &src).expect("should compile");
    let x_end = jit.call_f64("run_osc").unwrap();

    // Closed-form analytic solution for m=2, k=50, c=0.8, x0=0.25, v0=0 at t=4.0:
    // wn = sqrt(50/2) = 5.0, zeta = c / (2*sqrt(k*m)) = 0.8 / 20 = 0.04
    // wd = wn * sqrt(1 - zeta^2)
    let wn = 5.0_f64;
    let zeta = 0.04_f64;
    let wd = wn * (1.0 - zeta * zeta).sqrt();
    let t = 4.0_f64;
    let exact = 0.25
        * (-zeta * wn * t).exp()
        * ((wd * t).cos() + (zeta / (1.0 - zeta * zeta).sqrt()) * (wd * t).sin());

    assert!(
        (x_end - exact).abs() < 1e-5,
        "RK45 x(4.0)={x_end}, exact={exact}"
    );

    let svg = std::fs::read_to_string(&svg_path).expect("SVG plot should be written");
    assert!(svg.contains("<svg"));
    assert!(svg.contains("</svg>"));
    assert!(svg.contains("Damped Harmonic Oscillator"));
    assert!(svg.contains("<polyline") || svg.contains("<path"));
    let _ = std::fs::remove_file(&svg_path);
}

#[test]
fn jit_loops_broadcasting_and_set_builder() {
    let src = r#"
fn compute() -> float {
    // Sum of squares 0..10 = 285
    let sq = [i^2 | i in 0..10]
    let s1 = sum(sq)

    // Broadcasted sin^2 + cos^2 == 1.0 over 50 points -> sum == 50.0
    let xs = linspace(0.0, 3.14159, 50)
    let ones = (sin.(xs) .^ 2) .+ (cos.(xs) .^ 2)
    let s2 = sum(ones)

    // While loop factorial(5) = 120
    var acc = 1
    var k = 1
    while k <= 5 {
        acc *= k
        k += 1
    }

    (s1 as float) + s2 + (acc as float)
}
"#;
    let jit = compile_to_jit("loops.sci", src).expect("should compile");
    let res = jit.call_f64("compute").unwrap();
    assert!((res - (285.0 + 50.0 + 120.0)).abs() < 1e-9, "got {res}");
}

#[test]
fn static_errors_rejected_before_codegen() {
    // 1. Unit mismatch
    let r1 = check_source("bad_unit.sci", "fn main() { let x = 1.0 [m] + 2.0 [s] }");
    assert!(r1.diags.has_errors());
    assert_eq!(r1.diags.items()[0].code, Some("E0201"));

    // 2. Shape mismatch
    let r2 = check_source(
        "bad_shape.sci",
        "fn main() { let A = [1.0, 2.0; 3.0, 4.0]\n let x = [1.0, 2.0, 3.0]\n let y = A * x }",
    );
    assert!(r2.diags.has_errors());
    assert_eq!(r2.diags.items()[0].code, Some("E0304"));

    // 3. Immutable assignment
    let r3 = check_source("bad_mut.sci", "fn main() { let x = 5\n x = 6 }");
    assert!(r3.diags.has_errors());
    assert_eq!(r3.diags.items()[0].code, Some("E0206"));
}

#[test]
fn jit_at_test_runner_passes() {
    let src = r#"
fn square(x: float) -> float = x^2

@test
fn test_derivative_of_square() {
    let d = ad.deriv(square, 3.0)
    assert abs(d - 6.0) < 1e-12, "d/dx(x^2) at 3 should be 6"
}
"#;
    let jit = compile_to_jit("tests.sci", src).expect("should compile");
    let res = jit.run_tests();
    assert_eq!(res.len(), 1);
    assert!(res[0].1.is_ok(), "{:?}", res[0].1);
}

#[test]
fn jit_main_executes_cleanly() {
    let src = r#"
fn main() {
    let v = 100.0 [km] / 2.0 [h]
    print("Speed = ${v in [km/h]:.1f} km/h")
}
"#;
    run_source("hello.sci", src).expect("main should run cleanly");
}

#[test]
fn aot_builds_and_runs_standalone_native_binary() {
    let rt_lib = ensure_fresh_rt_lib();

    let src = r#"
fn poly(x: float) -> float = x^2 + 3.0 * x + 1.0

fn main() {
    let d = ad.deriv(poly, 4.0)
    print("deriv=${d:.1f}")
}
"#;
    let out_bin = std::env::temp_dir().join("sciscript_aot_test_bin");
    let _ = std::fs::remove_file(&out_bin);

    build_native_executable("aot.sci", src, &out_bin, &rt_lib)
        .expect("AOT native build should succeed");

    let output = Command::new(&out_bin)
        .output()
        .expect("compiled native binary should execute");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(stdout.trim(), "deriv=11.0");
    let _ = std::fs::remove_file(&out_bin);
}

#[test]
fn jit_single_quoted_strings_and_interpolation() {
    let src = r#"
fn main() {
    let s1 = 'hello \'world\''
    let s2 = r'raw\nstring'
    let x = 3.5
    let s3 = 'x = ${x:.1f} and "quotes"'
    assert s1 == "hello 'world'"
    assert s2 == "raw\\nstring"
    print(s3)
}
"#;
    run_source("single_quotes.sci", src).expect("single-quoted strings should JIT cleanly");
}

fn assert_valid_png_file(path: &std::path::Path, expected_w: u32, expected_h: u32) {
    let bytes = std::fs::read(path).expect("PNG plot file should exist");
    assert!(bytes.len() > 100, "PNG file unexpectedly small: {} bytes", bytes.len());
    assert_eq!(
        &bytes[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "file `{}` is not a PNG (starts with {:?})",
        path.display(),
        String::from_utf8_lossy(&bytes[..bytes.len().min(32)])
    );
    assert_eq!(&bytes[12..16], b"IHDR");
    let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    assert_eq!((w, h), (expected_w, expected_h));
    assert!(bytes.windows(4).any(|w| w == b"IDAT"));
    assert!(bytes.windows(4).any(|w| w == b"IEND"));
}

#[test]
fn jit_plot_svg_and_png_export() {
    let svg_path = std::env::temp_dir().join("sciscript_e2e_jit_plot.svg");
    let png_path = std::env::temp_dir().join("sciscript_e2e_jit_plot.png");
    let _ = std::fs::remove_file(&svg_path);
    let _ = std::fs::remove_file(&png_path);
    let svg_str = svg_path.display().to_string().replace('\\', "/");
    let png_str = png_path.display().to_string().replace('\\', "/");

    let src = format!(
        r#"
use std.plot

fn main() {{
    let x = linspace(0.0, 6.28318, 64)
    let y = sin.(x)
    let fig = plot.figure(title: "Sine Wave")
    fig.line(x, y, label: "sin(x)")
    fig.scatter([0.0, 1.5708, 3.1416], [0.0, 1.0, 0.0], label: "peaks")
    fig.xlabel("x [rad]")
    fig.ylabel("amplitude")
    fig.save("{svg_str}")
    fig.save("{png_str}")
}}
"#
    );

    run_source("plot_e2e.sci", &src).expect("JIT plot script should execute cleanly");

    let svg = std::fs::read_to_string(&svg_path).expect("SVG plot should be written");
    assert!(svg.contains("<svg"));
    assert!(svg.contains("</svg>"));
    assert!(svg.contains("Sine Wave"));
    assert!(svg.contains("<polyline") || svg.contains("<path"));

    assert_valid_png_file(&png_path, 800, 500);

    let _ = std::fs::remove_file(&svg_path);
    let _ = std::fs::remove_file(&png_path);
}

#[test]
fn jit_plot_custom_size_via_method_and_constructor() {
    let png_method = std::env::temp_dir().join("sciscript_e2e_size_method.png");
    let svg_method = std::env::temp_dir().join("sciscript_e2e_size_method.svg");
    let png_ctor = std::env::temp_dir().join("sciscript_e2e_size_ctor.png");
    let svg_ctor = std::env::temp_dir().join("sciscript_e2e_size_ctor.svg");
    for p in [&png_method, &svg_method, &png_ctor, &svg_ctor] {
        let _ = std::fs::remove_file(p);
    }

    let src = format!(
        r#"
use std.plot

fn main() {{
    let x = linspace(0.0, 6.28, 32)
    let y = sin.(x)

    let fig1 = plot.figure(title: "Method Size")
    fig1.size(1200, 720)
    fig1.line(x, y, label: "sin(x)")
    fig1.save("{png1}")
    fig1.save("{svg1}")

    let fig2 = plot.figure(title: "Ctor Size", width: 640, height: 360)
    fig2.line(x, y, label: "sin(x)")
    fig2.save("{png2}")
    fig2.save("{svg2}")
}}
"#,
        png1 = png_method.display().to_string().replace('\\', "/"),
        svg1 = svg_method.display().to_string().replace('\\', "/"),
        png2 = png_ctor.display().to_string().replace('\\', "/"),
        svg2 = svg_ctor.display().to_string().replace('\\', "/"),
    );

    run_source("plot_size.sci", &src).expect("custom-sized plot script should execute cleanly");

    assert_valid_png_file(&png_method, 1200, 720);
    let svg1 = std::fs::read_to_string(&svg_method).unwrap();
    assert!(svg1.contains(r#"width="1200" height="720""#), "got {svg1}");

    assert_valid_png_file(&png_ctor, 640, 360);
    let svg2 = std::fs::read_to_string(&svg_ctor).unwrap();
    assert!(svg2.contains(r#"width="640" height="360""#), "got {svg2}");

    // Static type checks reject non-int sizes or wrong arity
    let bad_ty = check_source(
        "bad_size_ty.sci",
        "use std.plot\nfn main() { let fig = plot.figure()\n fig.size(800.0, 600) }",
    );
    assert!(bad_ty.diags.has_errors());
    let bad_arity = check_source(
        "bad_size_arity.sci",
        "use std.plot\nfn main() { let fig = plot.figure()\n fig.size(800) }",
    );
    assert!(bad_arity.diags.has_errors());

    for p in [&png_method, &svg_method, &png_ctor, &svg_ctor] {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn aot_plot_svg_and_png_export() {
    let rt_lib = ensure_fresh_rt_lib();

    let svg_path = std::env::temp_dir().join("sciscript_e2e_aot_plot.svg");
    let png_path = std::env::temp_dir().join("sciscript_e2e_aot_plot.png");
    let out_bin = std::env::temp_dir().join("sciscript_aot_plot_bin");
    let _ = std::fs::remove_file(&svg_path);
    let _ = std::fs::remove_file(&png_path);
    let _ = std::fs::remove_file(&out_bin);
    let svg_str = svg_path.display().to_string().replace('\\', "/");
    let png_str = png_path.display().to_string().replace('\\', "/");

    let src = format!(
        r#"
use std.plot

fn main() {{
    let x = linspace(0.0, 6.28318, 64)
    let y = cos.(x)
    let fig = plot.figure(title: "AOT Cosine")
    fig.size(width: 960, height: 540)
    fig.line(x, y, label: "cos(x)")
    fig.xlabel("x")
    fig.ylabel("cos(x)")
    fig.save("{svg_str}")
    fig.save("{png_str}")
}}
"#
    );

    build_native_executable("aot_plot.sci", &src, &out_bin, &rt_lib)
        .expect("AOT native plot build should succeed");

    let output = Command::new(&out_bin)
        .output()
        .expect("compiled AOT plot binary should execute");
    assert!(
        output.status.success(),
        "AOT plot binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let svg = std::fs::read_to_string(&svg_path).expect("AOT SVG plot should be written");
    assert!(svg.contains("<svg"));
    assert!(svg.contains("</svg>"));
    assert!(svg.contains("AOT Cosine"));
    assert!(svg.contains(r#"width="960" height="540""#));

    assert_valid_png_file(&png_path, 960, 540);

    let _ = std::fs::remove_file(&out_bin);
    let _ = std::fs::remove_file(&svg_path);
    let _ = std::fs::remove_file(&png_path);
}

#[test]
fn aot_plot_show_invokes_sciscript_viewer_with_figure_json() {
    // Typecheck rejects non-bool, unknown named, or extra arguments passed to `fig.show(...)`
    for (name, src) in [
        (
            "bad_show_type.sci",
            "use std.plot\nfn main() { let fig = plot.figure()\n fig.show(123) }",
        ),
        (
            "bad_show_name.sci",
            "use std.plot\nfn main() { let fig = plot.figure()\n fig.show(blocking: false) }",
        ),
        (
            "bad_show_arity.sci",
            "use std.plot\nfn main() { let fig = plot.figure()\n fig.show(true, false) }",
        ),
    ] {
        let bad = check_source(name, src);
        assert!(bad.diags.has_errors(), "expected type error for {name}");
    }

    // Valid calls: default, positional bool, and named `block:` arg
    for (name, src) in [
        (
            "ok_show_default.sci",
            "use std.plot\nfn main() { let fig = plot.figure()\n fig.show() }",
        ),
        (
            "ok_show_pos.sci",
            "use std.plot\nfn main() { let fig = plot.figure()\n fig.show(false) }",
        ),
        (
            "ok_show_named.sci",
            "use std.plot\nfn main() { let fig = plot.figure()\n fig.show(block: false) }",
        ),
    ] {
        let ok = check_source(name, src);
        assert!(
            !ok.diags.has_errors(),
            "unexpected type error for {name}: {:?}",
            ok.diags
        );
    }

    let rt_lib = ensure_fresh_rt_lib();

    let out_bin = std::env::temp_dir().join("sciscript_aot_show_bin");
    let _ = std::fs::remove_file(&out_bin);

    let src = r#"
use std.plot

fn main() {
    let x = linspace(0.0, 6.28, 16)
    let y = sin.(x)
    let fig = plot.figure(title: "Interactive Demo", width: 900, height: 550)
    fig.line(x, y, label: "sin(x)")
    fig.xlabel("Time [s]")
    fig.ylabel("Amplitude")
    fig.show()
}
"#;

    build_native_executable("aot_show.sci", src, &out_bin, &rt_lib)
        .expect("AOT native build with fig.show() should succeed");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mock_bin = std::env::temp_dir().join("sciscript_e2e_mock_viewer.sh");
        let dump = std::env::temp_dir().join("sciscript_e2e_mock_viewer.json");
        let arg_file = std::env::temp_dir().join("sciscript_e2e_mock_viewer.arg");
        let _ = std::fs::remove_file(&dump);
        let _ = std::fs::remove_file(&arg_file);

        std::fs::write(
            &mock_bin,
            format!(
                "#!/bin/sh\nprintf '%s' \"$1\" > \"{}\"\nhead -n 1 > \"{}\"\n",
                arg_file.display(),
                dump.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&mock_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let output = Command::new(&out_bin)
            .env("SCISCRIPT_BIN", &mock_bin)
            .output()
            .expect("compiled AOT show binary should execute");
        assert!(
            output.status.success(),
            "AOT show binary failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        assert_eq!(std::fs::read_to_string(&arg_file).unwrap(), "__plot-viewer");
        let json_str = std::fs::read_to_string(&dump).unwrap();
        assert!(json_str.contains("\"title\":\"Interactive Demo\""));
        assert!(json_str.contains("\"width\":900"));
        assert!(json_str.contains("\"height\":550"));
        assert!(json_str.contains("\"label\":\"sin(x)\""));

        let _ = std::fs::remove_file(&mock_bin);
        let _ = std::fs::remove_file(&dump);
        let _ = std::fs::remove_file(&arg_file);
    }

    let _ = std::fs::remove_file(&out_bin);
}

// ============================================================================
// Comprehensive AOT Test Suite
// ============================================================================

fn workspace_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Always rebuild `libsciscript_stdlib.a` once per test binary invocation so tests
/// never silently link against a stale archive from an earlier build.
fn ensure_fresh_rt_lib() -> std::path::PathBuf {
    static BUILD_ONCE: std::sync::Once = std::sync::Once::new();
    let root = workspace_root();
    BUILD_ONCE.call_once(|| {
        let st = Command::new("cargo")
            .args(["build", "--offline", "-p", "sciscript-stdlib"])
            .current_dir(&root)
            .status()
            .expect("cargo build sciscript-stdlib");
        assert!(st.success(), "failed to build fresh sciscript-stdlib staticlib");
    });
    root.join("target/debug/libsciscript_stdlib.a")
}

fn compile_and_run_aot(
    test_name: &str,
    src: &str,
    cwd: Option<&std::path::Path>,
    envs: &[(&str, &std::path::Path)],
) -> std::process::Output {
    let rt_lib = ensure_fresh_rt_lib();
    let out_bin = std::env::temp_dir().join(format!("sciscript_aot_{test_name}_{}", std::process::id()));
    let _ = std::fs::remove_file(&out_bin);

    build_native_executable(&format!("{test_name}.sci"), src, &out_bin, &rt_lib)
        .unwrap_or_else(|e| panic!("AOT build failed for `{test_name}`: {e}"));

    let mut cmd = Command::new(&out_bin);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("AOT execution failed for `{test_name}`: {e}"));

    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT binary `{test_name}` exited with {}\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn assert_valid_pdf_file(path: &std::path::Path) {
    let bytes = std::fs::read(path).expect("PDF file should exist");
    assert!(bytes.starts_with(b"%PDF-"), "expected PDF magic header in {}", path.display());
    assert!(
        bytes.windows(5).any(|w| w == b"%%EOF"),
        "expected PDF %%EOF trailer in {}",
        path.display()
    );
}

#[test]
fn aot_example_autodiff_newton() {
    let path = workspace_root().join("examples/autodiff_newton.sci");
    let src = std::fs::read_to_string(&path).expect("read autodiff_newton.sci");
    let out = compile_and_run_aot("example_autodiff_newton", &src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.trim().is_empty(), "expected output from autodiff_newton.sci");
}

#[test]
fn aot_example_signal_fft_stats() {
    let path = workspace_root().join("examples/signal_fft_stats.sci");
    let src = std::fs::read_to_string(&path).expect("read signal_fft_stats.sci");
    let out = compile_and_run_aot("example_signal_fft_stats", &src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.trim().is_empty(), "expected output from signal_fft_stats.sci");
}

#[test]
fn aot_example_truss_solve() {
    let path = workspace_root().join("examples/truss_solve.sci");
    let src = std::fs::read_to_string(&path).expect("read truss_solve.sci");
    let out = compile_and_run_aot("example_truss_solve", &src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.trim().is_empty(), "expected output from truss_solve.sci");
}

#[cfg(unix)]
#[test]
fn aot_example_harmonic_oscillator() {
    use std::os::unix::fs::PermissionsExt;

    let work_dir = std::env::temp_dir().join(format!("sciscript_aot_harm_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).unwrap();

    let mock_viewer = work_dir.join("mock_viewer.sh");
    let dump = work_dir.join("viewer.json");
    std::fs::write(
        &mock_viewer,
        format!("#!/bin/sh\nhead -n 1 > \"{}\"\n", dump.display()),
    )
    .unwrap();
    std::fs::set_permissions(&mock_viewer, std::fs::Permissions::from_mode(0o755)).unwrap();

    let path = workspace_root().join("examples/harmonic_oscillator.sci");
    let src = std::fs::read_to_string(&path).expect("read harmonic_oscillator.sci");
    let out = compile_and_run_aot(
        "example_harmonic_oscillator",
        &src,
        Some(&work_dir),
        &[("SCISCRIPT_BIN", &mock_viewer)],
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("adaptive RK45 steps"), "unexpected stdout: {stdout}");

    if src
        .lines()
        .any(|l| !l.trim_start().starts_with("//") && l.contains("fig.save(\"oscillator.svg\")"))
    {
        let svg = std::fs::read_to_string(work_dir.join("oscillator.svg"))
            .expect("oscillator.svg should be generated");
        assert!(svg.contains("<svg") && svg.contains("Damped Harmonic Oscillator"));
    }

    let json = std::fs::read_to_string(&dump).expect("viewer payload should be written");
    assert!(json.contains("\"title\":\"Damped Harmonic Oscillator\""));

    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn aot_units_and_conversions() {
    let src = r#"
fn main() {
    let d1 = 2.5 [km]
    let d2 = 500.0 [m]
    let t  = 5.0 [min]
    let speed = (d1 + d2) / t
    let kmh = speed in [km/h]
    let k = (100.0 [degC]) in [K]
    print("${kmh:.1f},${k:.2f}")
}
"#;
    let out = compile_and_run_aot("units", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "36.0,373.15");
}

#[test]
fn aot_truss_linear_solve_and_energy() {
    let src = r#"
fn main() {
    let K = [
         200.0, -100.0,    0.0;
        -100.0,  200.0, -100.0;
           0.0, -100.0,  100.0
    ] [N/m]
    let f = [0.0, 50.0, 100.0] [N]
    let u = K \ f
    let e = 0.5 * dot(f, u)
    print("${e:.1f}")
}
"#;
    let out = compile_and_run_aot("truss_energy", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "275.0");
}

#[test]
fn aot_forward_mode_autodiff_and_units() {
    let src = r#"
fn trajectory(t: float[s]) -> float[m] {
    let v0 = 20.0 [m/s]
    let g  = 9.81 [m/s^2]
    v0 * t - 0.5 * g * t^2
}

fn main() {
    let v = ad.deriv(trajectory, 1.5 [s])
    print("${v:.3f}")
}
"#;
    let out = compile_and_run_aot("autodiff_units", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "5.285");
}

#[test]
fn aot_loops_broadcasting_and_set_builder() {
    let src = r#"
fn main() {
    let sq = [i^2 | i in 0..10]
    let s1 = sum(sq)
    let xs = linspace(0.0, 3.14159, 50)
    let ones = (sin.(xs) .^ 2) .+ (cos.(xs) .^ 2)
    let s2 = sum(ones)
    var acc = 1
    var k = 1
    while k <= 5 {
        acc = acc * k
        k += 1
    }
    print("${s1},${s1:.0f},${s2:.1f},${acc},${sq[3]}")
}
"#;
    let out = compile_and_run_aot("loops_bcast_set", src, None, &[]);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "285,285,50.0,120,9"
    );
}

#[test]
fn aot_single_quoted_strings_and_interpolation() {
    let src = r#"
fn main() {
    let name = 'SciScript'
    let s1 = 'hello \'world\''
    let s2 = r'raw\nstring'
    let val = 3.14159
    let n = 42
    let flag = true
    assert s1 == "hello 'world'"
    assert s1 != "something else"
    assert s2 == "raw\\nstring"
    let combined = 'name=${name}, n=${n}, n_f=${n:.1f}, val=${val:.2f}, flag=${flag}, q=${s1}'
    assert combined == "name=SciScript, n=42, n_f=42.0, val=3.14, flag=true, q=hello 'world'"
    print(combined)
}
"#;
    let out = compile_and_run_aot("strings", src, None, &[]);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "name=SciScript, n=42, n_f=42.0, val=3.14, flag=true, q=hello 'world'"
    );
}

#[test]
fn jit_string_and_int_interpolation_and_equality() {
    let src = r#"
fn main() {
    let name = "SciScript"
    let sq = [i^2 | i in 0..10]
    let s1 = sum(sq)
    let msg = "${name}: sum=${s1}, fmt=${s1:.1f}, elem=${sq[4]}, ok=${true}"
    assert msg == "SciScript: sum=285, fmt=285.0, elem=16, ok=true"
    assert msg != "wrong"
    print(msg)
}
"#;
    run_source("jit_interp.sci", src).expect("JIT string/int interpolation should succeed");
}

#[test]
fn aot_signal_fft_stats_and_waveforms() {
    let src = r#"
use std.signal
use std.stats

fn main() {
    let t = linspace(0.0 [s], 1.0 [s], 128)
    let wave = sin.(2.0 * PI * 8.0 [Hz] * t) .+ 0.5 * cos.(2.0 * PI * 20.0 [Hz] * t)
    let m = stats.mean(wave)
    let s = stats.std(wave)
    let spec = signal.fft_mag(wave)
    print("${spec.len()},${m:.1f},${max(spec):.1f},${s:.2f}")
}
"#;
    let out = compile_and_run_aot("signal_stats", src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stdout = stdout.trim();
    assert!(stdout.starts_with("65,"), "unexpected stdout: {stdout}");
    let parts: Vec<&str> = stdout.split(',').collect();
    assert_eq!(parts.len(), 4, "unexpected stdout: {stdout}");
    let std_val: f64 = parts[3].parse().expect("std should be float");
    assert!(std_val > 0.0, "expected positive std, got {std_val}");
}

#[test]
fn aot_plot_all_formats_svg_png_pdf_html() {
    let dir = std::env::temp_dir().join(format!("sciscript_aot_formats_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let svg_p = dir.join("out.svg");
    let png_p = dir.join("out.png");
    let pdf_p = dir.join("out.pdf");
    let html_p = dir.join("out.html");

    let src = format!(
        r#"
use std.plot

fn main() {{
    let x = linspace(0.0, 6.28318, 40)
    let y = sin.(x)
    let fig = plot.figure(title: "All Formats", width: 640, height: 480)
    fig.line(x, y, label: "sin(x)")
    fig.scatter([0.0, 3.14], [0.0, 0.0], label: "zeros")
    fig.xlabel("x")
    fig.ylabel("y")
    fig.save("{}")
    fig.save("{}")
    fig.save("{}")
    fig.save("{}")
}}
"#,
        svg_p.display().to_string().replace('\\', "/"),
        png_p.display().to_string().replace('\\', "/"),
        pdf_p.display().to_string().replace('\\', "/"),
        html_p.display().to_string().replace('\\', "/"),
    );

    compile_and_run_aot("all_formats", &src, None, &[]);

    let svg = std::fs::read_to_string(&svg_p).expect("svg should exist");
    assert!(svg.contains("<svg") && svg.contains("All Formats"));
    assert_valid_png_file(&png_p, 640, 480);
    assert_valid_pdf_file(&pdf_p);
    let html = std::fs::read_to_string(&html_p).expect("html should exist");
    assert!(html.starts_with("<!DOCTYPE html>") && html.contains("<svg"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn aot_plot_show_nonblocking_waits_for_all_viewers() {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("sciscript_aot_wait_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mock_bin = dir.join("slow_viewer.sh");
    let count_file = dir.join("closed.log");
    std::fs::write(
        &mock_bin,
        format!(
            "#!/bin/sh\nline=$(head -n 1)\nsleep 0.35\nprintf '%s\\n' \"$line\" >> \"{}\"\n",
            count_file.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&mock_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    let src = r#"
use std.plot

fn main() {
    let f1 = plot.figure(title: "Plot One")
    let f2 = plot.figure(title: "Plot Two")
    f1.show(false)
    f2.show(block: false)
    print("launched")
}
"#;

    let start = std::time::Instant::now();
    let out = compile_and_run_aot(
        "nonblocking_wait_all",
        src,
        Some(&dir),
        &[("SCISCRIPT_BIN", &mock_bin)],
    );
    let elapsed = start.elapsed();
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "launched");
    // Must have waited for the background viewers to exit before returning
    assert!(
        elapsed >= std::time::Duration::from_millis(300),
        "AOT binary exited before waiting for open plots ({elapsed:?})"
    );
    let log = std::fs::read_to_string(&count_file).expect("both viewers should have logged");
    assert!(log.contains("\"title\":\"Plot One\""));
    assert!(log.contains("\"title\":\"Plot Two\""));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn aot_plot_show_blocking_variants() {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("sciscript_aot_block_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mock_bin = dir.join("block_viewer.sh");
    let log_file = dir.join("block.log");
    std::fs::write(
        &mock_bin,
        format!("#!/bin/sh\nhead -n 1 >> \"{}\"\n", log_file.display()),
    )
    .unwrap();
    std::fs::set_permissions(&mock_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    let src = r#"
use std.plot

fn main() {
    let f = plot.figure(title: "Blocking")
    f.show()
    f.show(true)
    f.show(block: true)
}
"#;
    compile_and_run_aot(
        "blocking_variants",
        src,
        Some(&dir),
        &[("SCISCRIPT_BIN", &mock_bin)],
    );

    let log = std::fs::read_to_string(&log_file).unwrap();
    assert_eq!(log.lines().count(), 3, "expected 3 blocking viewer calls");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn custom_sciscript_package_works_in_jit_and_aot_without_compiler_changes() {
    use sciscript_driver::{
        build_native_executable_with_packages, check_source_with_packages,
        parse_package_source, run_source_with_packages, stdlib_packages,
    };

    // Define a brand-new third-party package purely in SciScript linking via `extern "C" fn`
    let custom_pkg_src = r#"
// Custom statistics & RNG helper package defined purely in SciScript.

/// Opaque custom sampler handle backed by a C ABI RNG pointer.
pub extern type Sampler

@link_name("sci_rng_new")
extern "C" fn abi_make_sampler(seed: int) -> Sampler

@link_name("sci_rng_normal_vec")
extern "C" fn abi_draw(s: Sampler, mean: float, std: float, n: int) -> Vec<float, ?>

@link_name("sci_stats_mean")
extern "C" fn abi_avg<dim D>(x: Vec<float[D], ?>) -> float[D]

/// Default scale factor exported by `mysampler`.
pub const DEFAULT_SCALE: float = 2.5

/// Creates a new `Sampler` with an optional seed.
pub fn create(seed: int = 7) -> Sampler {
    abi_make_sampler(seed)
}

/// Computes scaled average preserving SI physical units!
pub fn scaled_mean<dim D>(x: Vec<float[D], ?>, factor: float = 1.0) -> float[D] {
    abi_avg(x) * factor
}

impl Sampler {
    /// Draws `n` Gaussian samples with optional mean and std.
    pub fn sample(self, n: int, mean: float = 10.0, std: float = 0.0) -> Vec<float, ?> {
        abi_draw(self, mean, std, n)
    }
}
"#;
    let custom_pkg = parse_package_source(&["mysampler"], custom_pkg_src)
        .expect("custom package should parse cleanly");

    let mut pkgs = stdlib_packages().to_vec();
    pkgs.push(custom_pkg);

    // 1. Verify type errors in calls to the custom package are caught generically
    let bad = check_source_with_packages(
        "bad_custom.sci",
        r#"
use mysampler
fn main() {
    let s = mysampler.create(seed: "not_an_int")
}
"#,
        &pkgs,
    );
    assert!(bad.diags.has_errors(), "expected type error on wrong arg type");

    let bad_unimported = check_source_with_packages(
        "unimported_custom.sci",
        r#"
fn main() {
    let s = mysampler.create()
}
"#,
        &pkgs,
    );
    assert!(
        bad_unimported.diags.has_errors(),
        "non-std custom package should require `use mysampler`"
    );

    // 2. Verify full JIT execution using named args, default args, `impl` methods, units, and constants
    let user_src = r#"
use mysampler

fn main() {
    let s: Sampler = mysampler.create()
    let samples = s.sample(8, mean: 12.0, std: 0.0)
    let m = mysampler.scaled_mean(samples, factor: mysampler.DEFAULT_SCALE)
    let d_m = mysampler.scaled_mean([2.0, 4.0, 6.0] [m], factor: 3.0)
    let d_cm = d_m in [cm]
    print("${m:.1f},${d_cm:.0f}")
}
"#;
    run_source_with_packages("custom_jit.sci", user_src, &pkgs)
        .expect("custom package should run cleanly via JIT");

    // 3. Verify full AOT native compilation and execution!
    let rt_lib = ensure_fresh_rt_lib();
    let out_bin = std::env::temp_dir().join(format!("sciscript_aot_custom_pkg_{}", std::process::id()));
    let _ = std::fs::remove_file(&out_bin);
    build_native_executable_with_packages("custom_aot.sci", user_src, &out_bin, &rt_lib, &pkgs)
        .expect("custom package should compile to standalone AOT binary");

    let output = Command::new(&out_bin).output().expect("execute custom AOT binary");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "custom AOT binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "30.0,1200");
}
