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
use std.ad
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
use std.ad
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
    let sol: ode.OdeSolution = ode.solve(osc_rhs, y0: y0, t_span: (0.0 [s], 4.0 [s]))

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
    let sq = [for i in 0..10 { i^2 }]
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
use std.ad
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
use std.ad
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
use std.ad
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
    let sq = [for i in 0..10 { i^2 }]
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
    let sq = [for i in 0..10 { i^2 }]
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
    let s: mysampler.Sampler = mysampler.create()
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

#[test]
fn jit_and_aot_for_loops_break_continue_early_return_and_recursion() {
    let src = r#"
fn fib(n: int) -> int {
    if n <= 1 {
        return n
    } else {
        return fib(n - 1) + fib(n - 2)
    }
}

fn loop_work() -> int {
    var sum_for = 0
    // 0 + 1 + 2 + (skip 3) + 4 + 5 + (break at 6) = 12
    for i in 0..=10 {
        if i == 3 { continue }
        if i == 6 { break }
        sum_for += i
    }

    // Exclusive range 0..5 -> 0+1+2+3+4 = 10
    var sum_excl = 0
    for k in 0..5 {
        sum_excl += k
    }

    // While loop with continue and break: odd numbers < 10 -> 1+3+5+7+9 = 25
    var w = 0
    var sum_odd = 0
    while w < 20 {
        w += 1
        if w > 10 { break }
        if w % 2 == 0 { continue }
        sum_odd += w
    }

    sum_for * 1000 + sum_excl * 100 + sum_odd + fib(8)
}

fn main() {
    print("${loop_work()}")
}
"#;
    // 12*1000 + 10*100 + 25 + 21 = 13046
    let jit = compile_to_jit("ctrl_flow.sci", src).expect("should compile");
    assert_eq!(jit.call_i64("loop_work").unwrap(), 13046);

    let out = compile_and_run_aot("ctrl_flow", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "13046");
}

#[test]
fn jit_and_aot_structs_impl_methods_tuples_and_match() {
    let src = r#"
struct Particle {
    x: float,
    steps: int,
    active: bool,
}

impl Particle {
    fn advance(self, dx: float) -> float {
        self.x + dx
    }
}

fn classify(code: int, tag: str) -> int {
    let by_code = match code {
        0 => 10,
        v if v > 10 => v * 2,
        _ => 1,
    }
    let by_tag = match tag {
        "ok" => 5,
        "warn" => 2,
        _ => 0,
    }
    by_code + by_tag
}

fn run_all() -> float {
    var p = Particle { x: 2.5, steps: 3, active: true }
    p.x += 1.5
    p.steps += 2
    let moved = p.advance(6.0) // 4.0 + 6.0 = 10.0

    let tup = (p.steps, moved, p.active, "ok")
    let (n, pos, flag, tag) = tup
    let c1 = classify(0, tag)      // 10 + 5 = 15
    let c2 = classify(12, "warn")  // 24 + 2 = 26
    let c3 = classify(3, "other")  // 1 + 0 = 1
    let bonus = if flag { 100.0 } else { 0.0 }
    (n as float) + pos + ((c1 + c2 + c3) as float) + bonus
}

fn main() {
    print("${run_all():.1f}")
}
"#;
    // n=5, pos=10.0, c1+c2+c3=42, bonus=100 -> 157.0
    let jit = compile_to_jit("structs_match.sci", src).expect("should compile");
    assert!((jit.call_f64("run_all").unwrap() - 157.0).abs() < 1e-12);

    let out = compile_and_run_aot("structs_match", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "157.0");
}

#[test]
fn jit_and_aot_all_scalar_math_pipe_matrix_ops_and_strings() {
    let src = r#"
fn add_scaled(a: float, b: float) -> float = a + 2.0 * b

fn compute() -> float {
    let m1 = sin(0.5) + cos(0.5) + tan(0.5)
    let m2 = asin(0.5) + acos(0.5) + atan(1.0)
    let m3 = sinh(0.4) + cosh(0.4) + tanh(0.4)
    let m4 = exp(1.0) + ln(E) + log10(1000.0) + log2(16.0)
    let m5 = sqrt(9.0) + abs(-4.5) + floor(2.9) + ceil(2.1) + round(2.6)

    // Pipe operator & compound broadcast assignment
    let piped = 3.0 |> add_scaled(4.0) // 11.0
    var v = [1.0, 2.0, 3.0]
    v .+= 1.0 // [2, 3, 4]
    v .*= 2.0 // [4, 6, 8] -> sum = 18.0

    // Matrix transpose, mat-mat mul, mat-vec mul, indexing
    let A = [1.0, 2.0; 3.0, 4.0]
    let AT = A.T
    let P = A * AT
    let mv = P * [1.0, 0.0]
    // A = [[1,2],[3,4]], AT = [[1,3],[2,4]], P = [[5,11],[11,25]], mv = [5, 11]

    // String concat, len, escaped dollar interpolation
    let s = "hi" + "!"
    let escaped = "price=\${x} len=${s.len()}"
    assert escaped == "price=\${x} len=3"

    m1 + m2 + m3 + m4 + m5 + piped + sum(v) + mv[0] + mv[-1] + P[1, 1]
}

fn main() {
    print("${compute():.6f}")
}
"#;
    let expected = (0.5_f64.sin() + 0.5_f64.cos() + 0.5_f64.tan())
        + (0.5_f64.asin() + 0.5_f64.acos() + 1.0_f64.atan())
        + (0.4_f64.sinh() + 0.4_f64.cosh() + 0.4_f64.tanh())
        + (1.0_f64.exp() + 1.0 + 3.0 + 4.0)
        + (3.0 + 4.5 + 2.0 + 3.0 + 3.0)
        + 11.0
        + 18.0
        + 5.0
        + 11.0
        + 25.0;

    let jit = compile_to_jit("math_pipe_mat.sci", src).expect("should compile");
    let got = jit.call_f64("compute").unwrap();
    assert!((got - expected).abs() < 1e-10, "got {got}, expected {expected}");

    let out = compile_and_run_aot("math_pipe_mat", src, None, &[]);
    let aot_val: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
    assert!((aot_val - expected).abs() < 1e-5);
}

#[test]
fn jit_and_aot_forward_mode_autodiff_all_rules() {
    let src = r#"
use std.ad
fn f_tan(x: float) -> float = tan(x)
fn f_quot(x: float) -> float = (x^2 + 1.0) / (x + 2.0)
fn f_exp_pow(x: float) -> float = 2.0^x + x^x
fn f_neg_pow(x: float) -> float = x^3
fn f_abs(x: float) -> float = abs(x)
fn f_log_sqrt(x: float) -> float = ln(x) + log10(x) + log2(x) + sqrt(x)
fn f_hyp_inv(x: float) -> float = sinh(x) + cosh(x) + tanh(x) + atan(x) + asin(x) + acos(x)

fn d_tan(x: float) -> float = ad.deriv(f_tan, x)
fn d_quot(x: float) -> float = ad.deriv(f_quot, x)
fn d_exp_pow(x: float) -> float = ad.deriv(f_exp_pow, x)
fn d_neg_pow(x: float) -> float = ad.deriv(f_neg_pow, x)
fn d_abs(x: float) -> float = ad.deriv(f_abs, x)
fn d_log_sqrt(x: float) -> float = ad.deriv(f_log_sqrt, x)
fn d_hyp_inv(x: float) -> float = ad.deriv(f_hyp_inv, x)

fn main() {
    let r = d_exp_pow(2.0)
    print("${r:.6f}")
}
"#;
    let jit = compile_to_jit("ad_all.sci", src).expect("should compile");

    let x = 0.6_f64;
    // d/dx tan(x) = 1 / cos(x)^2
    assert!((jit.call_f64_1("d_tan", x).unwrap() - 1.0 / (x.cos() * x.cos())).abs() < 1e-11);
    // d/dx (x^2+1)/(x+2) = (2x(x+2) - (x^2+1)) / (x+2)^2
    let exact_quot = (2.0 * x * (x + 2.0) - (x * x + 1.0)) / (x + 2.0).powi(2);
    assert!((jit.call_f64_1("d_quot", x).unwrap() - exact_quot).abs() < 1e-11);
    // d/dx (2^x + x^x) at x=2.0 = 4*ln(2) + 4*(1 + ln(2))
    let exact_exp_pow = 4.0 * 2.0_f64.ln() + 4.0 * (1.0 + 2.0_f64.ln());
    assert!((jit.call_f64_1("d_exp_pow", 2.0).unwrap() - exact_exp_pow).abs() < 1e-11);
    // d/dx x^3 at x=-1.5 = 3*(-1.5)^2 = 6.75 (must NOT become NaN!)
    assert!((jit.call_f64_1("d_neg_pow", -1.5).unwrap() - 6.75).abs() < 1e-11);
    // d/dx abs(x)
    assert_eq!(jit.call_f64_1("d_abs", 3.0).unwrap(), 1.0);
    assert_eq!(jit.call_f64_1("d_abs", -3.0).unwrap(), -1.0);
    // d/dx (ln(x) + log10(x) + log2(x) + sqrt(x)) at x=4.0
    let exact_ls = 0.25 + 1.0 / (4.0 * 10.0_f64.ln()) + 1.0 / (4.0 * 2.0_f64.ln()) + 0.25;
    assert!((jit.call_f64_1("d_log_sqrt", 4.0).unwrap() - exact_ls).abs() < 1e-11);
    // d/dx (sinh + cosh + tanh + atan + asin + acos) at x=0.5 (asin' + acos' cancels!)
    let exact_hi = 0.5_f64.cosh()
        + 0.5_f64.sinh()
        + (1.0 - 0.5_f64.tanh().powi(2))
        + 1.0 / (1.0 + 0.25);
    assert!((jit.call_f64_1("d_hyp_inv", 0.5).unwrap() - exact_hi).abs() < 1e-11);

    let out = compile_and_run_aot("ad_all", src, None, &[]);
    let aot_val: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
    assert!((aot_val - exact_exp_pow).abs() < 1e-5);
}

#[test]
fn jit_and_aot_std_consts_and_std_rng() {
    let src = r#"
use std.consts
use std.rng
use std.stats

fn main() {
    let weight: float[N] = 10.0 [kg] * consts.G_0
    let r1 = rng.new(42)
    let r2 = rng.new(42)
    let s1 = r1.normal_vec(100, mean: 5.0, std: 1.0)
    let s2 = r2.normal_vec(100, mean: 5.0, std: 1.0)
    assert abs(s1[0] - s2[0]) < 1e-12
    assert abs(s1[-1] - s2[-1]) < 1e-12
    let m = stats.mean(s1)
    print("${weight in [N]:.2f},${s1.len()},${m:.1f}")
}
"#;
    run_source("consts_rng.sci", src).expect("JIT consts+rng should run");
    let out = compile_and_run_aot("consts_rng", src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.trim().starts_with("98.07,100,"), "got: {stdout}");
}

#[test]
fn jit_at_test_runner_reports_pass_and_fail() {
    let src = r#"
@test
fn passes() {
    assert 2 + 2 == 4, "math works"
}

@test
fn fails() {
    assert 2 + 2 == 5, "deliberate failure"
}
"#;
    let jit = compile_to_jit("pass_fail.sci", src).expect("should compile");
    let res = jit.run_tests();
    assert_eq!(res.len(), 2);
    assert_eq!(res[0].0, "passes");
    assert!(res[0].1.is_ok());
    assert_eq!(res[1].0, "fails");
    let err = res[1].1.as_ref().expect_err("failing @test must return Err");
    assert!(err.contains("deliberate failure"), "got error: {err}");
}

#[test]
fn jit_and_aot_index_assignment_vector_ops_and_compound_broadcast() {
    let src = r#"
fn compute() -> float {
    // Vector & matrix element mutation
    var v = [1.0, 2.0, 3.0]
    v[0] = 10.0
    v[-1] = 30.0
    var M = [1.0, 2.0; 3.0, 4.0]
    M[0, 1] = 20.0
    M[1, 0] = 30.0

    // Vector-vector & vector-scalar ops + unary negation
    let w = [2.0, 2.0, 2.0]
    let a = (v + w) - w             // [10, 2, 30]
    let b = (a .* w) ./ w           // [10, 2, 30]
    let c = ((b .+ 4.0) .- 4.0) / 2.0 // [5, 1, 15]
    let d = 2.0 * c                 // [10, 2, 30]
    let neg_d = -d                  // [-10, -2, -30]

    // Vector compound assignments (all variants)
    var acc = [4.0, 8.0, 12.0]
    acc .+= w        // [6, 10, 14]
    acc .-= 2.0      // [4, 8, 12]
    acc .*= w        // [8, 16, 24]
    acc ./= 2.0      // [4, 8, 12]
    acc /= 2.0       // [2, 4, 6]
    acc += [1.0, 1.0, 1.0] // [3, 5, 7]
    acc -= [1.0, 1.0, 1.0] // [2, 4, 6]
    acc ./= [2.0, 2.0, 2.0] // [1, 2, 3]
    acc .-= [1.0, 1.0, 1.0] // [0, 1, 2] -> sum = 3.0

    let z = zeros(3)
    sum(d) + sum(neg_d) + sum(acc) + M[0, 1] + M[1, 0] + min(v) + max(v) + norm([3.0, 4.0]) + sum(z)
}

fn main() {
    print("${compute():.1f}")
}
"#;
    // sum(d)+sum(neg_d)=0, sum(acc)=3, M[0,1]=20, M[1,0]=30, min(v)=2, max(v)=30, norm=5 -> 90.0
    let jit = compile_to_jit("vec_mat_mut.sci", src).expect("should compile");
    let got = jit.call_f64("compute").unwrap();
    assert!((got - 90.0).abs() < 1e-10, "expected 90.0, got {got}");

    let out = compile_and_run_aot("vec_mat_mut", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "90.0");
}

#[test]
fn jit_and_aot_vector_matrix_unit_scaling_and_affine_temps() {
    let src = r#"
fn compute() -> float {
    // Linear vector unit scaling: [1, 2] km -> [1000, 2000] m
    let dists = [1.0, 2.0] [km]
    let in_m = dists in [m]

    // Affine vector temperature conversion: [0, 100] degC -> [273.15, 373.15] K and back to degC
    let temps = [0.0, 100.0] [degC]
    let temps_k = temps in [K]
    let temps_c = temps in [degC]

    // Matrix unit scaling: [1, 0; 0, 2] kN/m -> [1000, 0; 0, 2000] N/m
    let K = [1.0, 0.0; 0.0, 2.0] [kN/m]
    let u = K \ [1000.0, 4000.0] [N] // [1.0, 2.0] m

    sum(in_m) + sum(temps_k) + sum(temps_c) + sum(u in [m])
}

fn main() {
    print("${compute():.2f}")
}
"#;
    // 3000.0 + 646.30 + 100.0 + 3.0 = 3749.30
    let jit = compile_to_jit("vec_mat_units.sci", src).expect("should compile");
    let got = jit.call_f64("compute").unwrap();
    assert!((got - 3749.30).abs() < 1e-9, "expected 3749.30, got {got}");

    let out = compile_and_run_aot("vec_mat_units", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "3749.30");
}

#[test]
fn jit_and_aot_bool_ops_casts_set_builder_match_and_user_extern_fn() {
    let src = r#"
@link_name("sci_abs")
extern "C" fn c_abs(x: float) -> float

fn eval_features() -> int {
    let t = true
    let f = false
    let ok = (t && !f) && (f || t) && (t == true) && (t != f)

    let m_bool = match ok {
        true => 10,
        false => 0,
    }
    let m_guard = match 0 {
        0 if ok => 5,
        _ => 1,
    }

    // Inclusive and filtered comprehensions
    let inc = [for i in 1..=4 { i * 2 }]            // [2, 4, 6, 8] -> sum 20
    let evens = [for i in 0..8 if i % 2 == 0 { i }] // [0, 2, 4, 6] -> sum 12

    // Float-to-int cast, unary int neg, user extern "C" fn
    let truncated = (3.9 as int)
    let neg_i = -(-4)
    let abs_v = (c_abs(-7.0) as int)

    m_bool + m_guard + sum(inc) + sum(evens) + truncated + neg_i + abs_v
}

fn main() {
    let empty = ""
    let sci = "${1234.5:.2e}"
    print(true, " ", 42, " ", 3.5, " ", [1.0, 2.0], " ", sci, empty)
    print("${eval_features()}")
}
"#;
    // 10 + 5 + 20 + 12 + 3 + 4 + 7 = 61
    let jit = compile_to_jit("misc_features.sci", src).expect("should compile");
    assert_eq!(jit.call_i64("eval_features").unwrap(), 61);

    let out = compile_and_run_aot("misc_features", src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("1.23e3"), "expected sci fmt in: {stdout}");
    assert_eq!(stdout.lines().last().unwrap().trim(), "61");
}

#[test]
fn jit_and_aot_broadcast_math_scalar_compound_assign_interp_and_ad_var_copy() {
    let src = r#"
use std.ad
fn poly_with_var(x: float) -> float {
    var y = -cos(x)
    y += x * 2.0
    y
}

fn compute() -> float {
    // Broadcasted math: tan., exp., ln., sqrt., abs., log10.
    let xs = [0.5, 1.0]
    let b1 = sum(tan.(xs)) + sum(exp.(xs)) + sum(ln.(xs))
    let b2 = sum(sqrt.([4.0, 9.0])) + sum(abs.([-2.0, 3.0])) + sum(log10.([10.0, 100.0]))

    // Scalar compound assign -=, /= on float and -= on int, plus TAU & integer abs
    var n = 20
    n -= 4
    n = (n / 2) as int // 8
    var f = 10.0
    f -= 2.0
    f /= 4 // 2.0
    let ia = abs(-5)
    let M = [1, 2; 3, 4]
    let m11 = M[1, 1]

    // AD through mutable var copy + FNeg + Cos
    let dv = ad.deriv(poly_with_var, 0.5)

    // String interpolation of Vec, default float, int scientific, bool
    let msg = "v=${[1.0, 2.0]} f=${f} n=${n:.1e} b=${true}"
    assert msg.len() > 10

    b1 + b2 + (n as float) + f + (ia as float) + (m11 as float) + dv + TAU
}

fn main() {
    print("${compute():.6f}")
}
"#;
    let expected = (0.5_f64.tan() + 1.0_f64.tan())
        + (0.5_f64.exp() + 1.0_f64.exp())
        + (0.5_f64.ln() + 1.0_f64.ln())
        + (2.0 + 3.0)
        + (2.0 + 3.0)
        + (1.0 + 2.0)
        + 8.0
        + 2.0
        + 5.0
        + 4.0
        + (0.5_f64.sin() + 2.0)
        + std::f64::consts::TAU;

    let jit = compile_to_jit("bcast_ad_var.sci", src).expect("should compile");
    let got = jit.call_f64("compute").unwrap();
    assert!((got - expected).abs() < 1e-10, "got {got}, expected {expected}");

    let out = compile_and_run_aot("bcast_ad_var", src, None, &[]);
    let aot_val: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
    assert!((aot_val - expected).abs() < 1e-5);
}

#[test]
fn jit_and_aot_reference_semantics_copy_deepcopy_mut_and_zero_leaks() {
    let src = r#"
struct Body {
    pos: Vec<float, 3>,
    mass: float,
}

struct Scene {
    body: Body,
    tag: str,
}

fn step_in_place(mut u: Mat<float, ?, ?>, alpha: float, dt: float) {
    let (ny, nx) = u.shape()
    for i in 1..(ny - 1) {
        for j in 1..(nx - 1) {
            u[i, j] += alpha * dt * (u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j])
        }
    }
}

fn mutate_vec(mut v: Vec<float, ?>) {
    v[0] = 42.0
}

fn rebind_local(mut v: Vec<float, ?>) {
    v = [999.0, 888.0]
}

fn identity(v: Vec<float, ?>) -> Vec<float, ?> {
    v
}

fn run_memory_model() -> float {
    // 1. Reference semantics on Vec: aliasing + in-place mut parameter
    var a = [1.0, 2.0, 3.0]
    var alias = a
    alias[1] = 20.0
    assert a[1] == 20.0
    mutate_vec(a)
    assert alias[0] == 42.0

    // 2. Rebinding a parameter is local and does not affect caller
    rebind_local(a)
    assert a[0] == 42.0

    // 3. Rebinding `a` does not affect a prior `let` binding
    let frozen_ref = a
    a = [7.0, 8.0, 9.0]
    assert frozen_ref[0] == 42.0
    assert a[0] == 7.0

    // 4. Explicit copy on Vec and Mat (plus docs/types.html example!)
    var grid = zeros(5, 5)
    grid[2, 2] = 10.0
    var grid_alias = grid
    var grid_snap = copy(grid)
    step_in_place(grid, 0.5, 0.1)
    assert abs(grid_alias[2, 2] - grid[2, 2]) < 1e-12
    assert abs(grid_snap[2, 2] - 10.0) < 1e-12
    assert grid[2, 2] < 10.0

    // 5. Shallow copy vs deep copy on nested structs with heap fields
    var b1 = Body { pos: [1.0, 2.0, 3.0], mass: 10.0 }
    var shallow = copy(b1)
    shallow.mass = 99.0
    assert b1.mass == 10.0          // top-level scalar field copied
    shallow.pos[0] = 50.0
    assert b1.pos[0] == 50.0        // nested Vec is SHARED in shallow copy!
    shallow.pos = [0.0, 0.0, 0.0]
    assert b1.pos[0] == 50.0        // rebinding field on shallow does not affect b1

    var s1 = Scene { body: b1, tag: "alpha" }
    var deep = deepcopy(s1)
    deep.body.pos[0] = -123.0
    deep.body.mass = 777.0
    assert s1.body.pos[0] == 50.0   // nested Vec is INDEPENDENT in deepcopy!
    assert s1.body.mass == 10.0
    assert deep.tag == "alpha"

    // 6. Returning borrowed param + scalar copy/deepcopy + loops with temporaries
    let ret_same = identity(a)
    assert ret_same[0] == 7.0
    assert copy(5) == 5
    assert deepcopy(3.25) == 3.25

    var acc = 0.0
    for i in 0..200 {
        var tmp = [1.0, 2.0, 3.0]
        tmp .+= (i as float)
        let msg = "iter=${i}"
        if msg.len() > 0 {
            acc += tmp[0]
        }
        // Early reassignment stress
        tmp = ones(3)
        acc += sum(tmp)
    }

    acc + b1.pos[0] + deep.body.pos[0]
}

fn main() {
    print("${run_memory_model():.2f}")
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("ref_semantics.sci", src).expect("should compile");
    let val = jit.call_f64("run_memory_model").unwrap();
    // acc = sum_{i=0..200} ((1 + i) + 3) = 200*4 + 199*200/2 = 800 + 19900 = 20700
    // + 50.0 + (-123.0) = 20627.0
    assert!((val - 20627.0).abs() < 1e-9, "got {val}");
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero leaked RC objects after JIT execution"
    );

    let out = compile_and_run_aot("ref_semantics", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "20627.00");
}

#[test]
fn jit_zero_leaks_with_ode_and_rng_auto_drop() {
    let src = r#"
use std.ode
use std.rng

fn decay(t: float[s], y: Vec<float, 1>) -> Vec<float, 1> {
    [-y[0]]
}

fn run_stdlib_rc() -> float {
    let sol = ode.solve(decay, [1.0], (0.0 [s], 1.0 [s]))
    let y0 = sol.y[0]
    let last = y0[-1]
    let gen = rng.new(seed: 7)
    let samples = gen.normal_vec(16)
    last + sum(samples) * 0.0
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("stdlib_rc.sci", src).expect("should compile");
    let got = jit.call_f64("run_stdlib_rc").unwrap();
    assert!((got - (-1.0_f64).exp()).abs() < 1e-4, "got {got}");
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero leaked RC objects after std.ode + std.rng execution"
    );
}

#[test]
fn extern_type_at_drop_runs_automatically_and_supports_explicit_free() {
    use std::sync::atomic::{AtomicI64, Ordering};

    static LIVE_NATIVE: AtomicI64 = AtomicI64::new(0);
    static TOTAL_DROPS: AtomicI64 = AtomicI64::new(0);

    extern "C" fn custom_res_new(id: i64) -> *mut i64 {
        LIVE_NATIVE.fetch_add(1, Ordering::SeqCst);
        Box::into_raw(Box::new(id))
    }
    extern "C" fn custom_res_id(p: *mut i64) -> i64 {
        if p.is_null() {
            0
        } else {
            unsafe { *p }
        }
    }
    extern "C" fn custom_res_free(p: *mut i64) {
        if !p.is_null() {
            LIVE_NATIVE.fetch_sub(1, Ordering::SeqCst);
            TOTAL_DROPS.fetch_add(1, Ordering::SeqCst);
            unsafe { drop(Box::from_raw(p)) };
        }
    }

    let src = r#"
@drop("custom_res_free")
pub extern type CustomRes {
    @get("custom_res_id")
    pub id: int,
}

extern "C" fn custom_res_new(id: int) -> CustomRes
extern "C" fn custom_res_free(r: CustomRes)

struct Holder {
    res: CustomRes,
}

fn make_res(id: int) -> CustomRes {
    custom_res_new(id)
}

fn run_drop_test() -> int {
    // 1. Auto-dropped without manual free
    let r1 = make_res(10)
    let r1_alias = r1
    let h = Holder { res: r1 }
    let v1 = r1_alias.id + h.res.id

    // 2. Explicitly freed AND auto-drop on exit must NOT double-free
    let r2 = custom_res_new(20)
    let v2 = r2.id
    custom_res_free(r2)

    // 3. Loop allocating 5 resources -> all 5 auto-dropped
    var acc = v1 + v2
    for i in 0..5 {
        let ri = custom_res_new(i)
        acc += ri.id
    }
    acc
}
"#;

    LIVE_NATIVE.store(0, Ordering::SeqCst);
    TOTAL_DROPS.store(0, Ordering::SeqCst);
    sciscript_stdlib::sciscript_rt::reset_live_objects();

    let (prog, parse_diags) = sciscript_parser::parse(sciscript_span::FileId(0), src);
    assert!(!parse_diags.has_errors());
    let (checked, ty_diags) = sciscript_ty::check(&prog);
    assert!(
        !ty_diags.has_errors(),
        "ty errors: {:?}",
        ty_diags.items()
    );
    let mir = sciscript_mir::lower_program(&prog, &checked);
    let extra: Vec<(&str, *const u8)> = vec![
        ("custom_res_new", custom_res_new as *const u8),
        ("custom_res_id", custom_res_id as *const u8),
        ("custom_res_free", custom_res_free as *const u8),
    ];
    let jit = sciscript_codegen::compile_jit_with_symbols(&mir, &extra).expect("JIT compile");
    let got = jit.call_i64("run_drop_test").unwrap();
    // 10 + 10 + 20 + (0+1+2+3+4) = 50
    assert_eq!(got, 50);
    assert_eq!(LIVE_NATIVE.load(Ordering::SeqCst), 0, "all native resources must be freed");
    assert_eq!(TOTAL_DROPS.load(Ordering::SeqCst), 7, "expected exactly 7 drops (no leak, no double-free)");
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero leaked RC wrappers"
    );
}

#[test]
fn jit_and_aot_complete_vector_matrix_ops_compound_index_slicing_and_zero_leaks() {
    let src = r#"
fn run_vec_mat() -> float {
    // 1. Compound index assignment on Vec and Mat
    var v = [10.0, 20.0, 30.0]
    v[0] += 5.0       // 15.0
    v[1] -= 4.0       // 16.0
    v[2] *= 2.0       // 60.0
    v[2] /= 3.0       // 20.0
    assert abs(v[0] - 15.0) < 1e-12
    assert abs(v[1] - 16.0) < 1e-12
    assert abs(v[2] - 20.0) < 1e-12

    // 2. Cross product, Vec equality, and slicing
    let c = cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert c == [0.0, 0.0, 1.0]
    assert c != [1.0, 0.0, 0.0]
    let sl1 = v[0..2]
    assert sl1 == [15.0, 16.0]
    let sl2 = v[1..=2]
    assert sl2 == [16.0, 20.0]
    let sl3 = v[1..]
    assert sl3 == [16.0, 20.0]
    let sl4 = v[..2]
    assert sl4 == [15.0, 16.0]
    let sl5 = v[..]
    assert sl5 == v

    // 3. Matrix arithmetic, reductions, unary neg, broadcast, transpose, .H, slicing, equality
    var A = [1.0, 2.0; 3.0, 4.0]
    let B = [10.0, 20.0; 30.0, 40.0]
    let C = A + B
    assert C == [11.0, 22.0; 33.0, 44.0]
    assert (C - B) == A
    assert (-A) == [-1.0, -2.0; -3.0, -4.0]
    assert (2.0 * A) == [2.0, 4.0; 6.0, 8.0]
    assert (B / 10.0) == A
    assert (A .* B) == [10.0, 40.0; 90.0, 160.0]
    assert (B ./ A) == [10.0, 10.0; 10.0, 10.0]
    assert (A .+ 1.0) == [2.0, 3.0; 4.0, 5.0]
    assert (A .^ 2.0) == [1.0, 4.0; 9.0, 16.0]
    assert A.T == [1.0, 3.0; 2.0, 4.0]
    assert A.H == A.T
    assert A[0, ..] == [1.0, 2.0]
    assert A[.., 1] == [2.0, 4.0]

    // Matrix reductions (sum/min/max/norm) — must NOT corrupt memory!
    assert abs(sum(A) - 10.0) < 1e-12
    assert abs(min(A) - 1.0) < 1e-12
    assert abs(max(A) - 4.0) < 1e-12
    assert abs(norm(A) - sqrt(30.0)) < 1e-12

    // Matrix compound index assignment & matrix compound assignment
    A[0, 1] += 8.0   // 10.0
    A[1, 0] *= 2.0   // 6.0
    assert abs(A[0, 1] - 10.0) < 1e-12
    assert abs(A[1, 0] - 6.0) < 1e-12
    A .+= 1.0
    A *= 2.0
    let mapped = sqrt.([4.0, 9.0; 16.0, 25.0])
    assert abs(sum(mapped) - 14.0) < 1e-12

    let s = "${A}"
    assert s.len() > 4
    sum(A) + sum(mapped) + sum(v)
}

fn main() {
    print("${run_vec_mat():.2f}")
}
"#;
    // A starts [1,2; 3,4] -> [1,10; 6,4] (sum 21) -> .+= 1 (sum 25) -> *= 2 (sum 50)
    // mapped sum = 14, v sum = 51 -> total = 115.0
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("vec_mat_complete.sci", src).expect("should compile");
    let got = jit.call_f64("run_vec_mat").unwrap();
    assert!((got - 115.0).abs() < 1e-9, "got {got}");
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero leaked objects after full vec/mat suite"
    );

    let out = compile_and_run_aot("vec_mat_complete", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "115.00");
}

#[test]
fn runtime_never_crashes_in_jit_and_aot_on_dynamic_errors() {
    // Every case below passes static typechecking (dynamic shapes / runtime indices / singular matrix / div-by-zero)
    // and MUST cleanly report an error without panicking, aborting, segfaulting, or leaking RC objects!
    let cases: &[(&str, &str, &str)] = &[
        (
            "oob_vec_read",
            "fn run() -> float { let i = 10\n let v: Vec<float, ?> = [1.0, 2.0]\n v[i] }",
            "out of bounds",
        ),
        (
            "oob_vec_neg_read",
            "fn run() -> float { let i = -5\n let v: Vec<float, ?> = [1.0, 2.0]\n v[i] }",
            "out of bounds",
        ),
        (
            "oob_vec_write",
            "fn run() -> float { let i = 99\n var v: Vec<float, ?> = [1.0, 2.0]\n v[i] = 3.0\n 0.0 }",
            "out of bounds",
        ),
        (
            "oob_mat_read",
            "fn run() -> float { let r = 5\n let M: Mat<float, ?, ?> = [1.0, 2.0; 3.0, 4.0]\n M[r, 0] }",
            "out of bounds",
        ),
        (
            "oob_mat_write",
            "fn run() -> float { let c = -4\n var M: Mat<float, ?, ?> = [1.0, 2.0; 3.0, 4.0]\n M[0, c] = 9.0\n 0.0 }",
            "out of bounds",
        ),
        (
            "vec_add_mismatch",
            "fn run() -> float { let n = 2\n let m = 3\n let z = zeros(n) + zeros(m)\n sum(z) }",
            "length mismatch",
        ),
        (
            "dot_mismatch",
            "fn run() -> float { let n = 2\n let m = 4\n dot(zeros(n), zeros(m)) }",
            "length mismatch",
        ),
        (
            "mat_mul_vec_mismatch",
            "fn run() -> float { let r = 2\n let c = 3\n let k = 5\n sum(zeros(r, c) * zeros(k)) }",
            "dimension mismatch",
        ),
        (
            "mat_mul_mat_mismatch",
            "fn run() -> float { let a = 2\n let b = 3\n let c = 4\n sum(zeros(a, b) * zeros(c, a)) }",
            "dimension mismatch",
        ),
        (
            "singular_solve",
            "fn run() -> float { let A = [1.0, 2.0; 2.0, 4.0]\n let x = A \\ [1.0, 2.0]\n sum(x) }",
            "linear solve failed",
        ),
        (
            "nonsquare_dynamic_solve",
            "fn run() -> float { let r = 2\n let c = 3\n let x = zeros(r, c) \\ zeros(r)\n sum(x) }",
            "square matrix",
        ),
        (
            "neg_vec_len",
            "fn run() -> float { let n = -5\n let v = zeros(n)\n sum(v) }",
            "negative",
        ),
        (
            "neg_mat_len",
            "fn run() -> float { let n = -2\n let M = zeros(n, 3)\n sum(M) }",
            "negative",
        ),
        (
            "int_rem_zero",
            "fn run() -> float { let a = 10\n let b = 0\n (a % b) as float }",
            "remainder by zero",
        ),
        (
            "oob_slice",
            "fn run() -> float { let hi = 50\n let v = [1.0, 2.0]\n sum(v[0..hi]) }",
            "slice bounds",
        ),
        (
            "ode_col_oob",
            "use std.ode\nfn rhs(t: float[s], y: Vec<float, 1>) -> Vec<float, 1> { [-y[0]] }\nfn run() -> float { let sol = ode.solve(rhs, [1.0], (0.0 [s], 0.1 [s]))\n let c = 9\n sum(sol.y[c]) }",
            "out of bounds",
        ),
    ];

    for &(name, src, expected) in cases {
        sciscript_stdlib::sciscript_rt::reset_live_objects();
        let jit = compile_to_jit(&format!("{name}.sci"), src)
            .unwrap_or_else(|e| panic!("case `{name}` failed to compile: {e}"));
        let err = jit
            .call_f64("run")
            .expect_err(&format!("case `{name}` should return runtime Err, not Ok"));
        assert!(
            err.contains(expected),
            "case `{name}`: expected error containing `{expected}`, got `{err}`"
        );
        assert_eq!(
            sciscript_stdlib::sciscript_rt::sci_live_objects(),
            0,
            "case `{name}` leaked RC objects after runtime error"
        );
    }

    // Verify standalone AOT binaries exit cleanly with exit code 1 (NO signal/crash!) and clear stderr
    let aot_cases = [
        (
            "aot_oob_safe",
            "fn main() { let i = 10\n let v: Vec<float, ?> = [1.0, 2.0]\n print(v[i]) }",
            "out of bounds",
        ),
        (
            "aot_remzero_safe",
            "fn main() { let a = 10\n let b = 0\n print(a % b) }",
            "remainder by zero",
        ),
    ];
    for (name, src, expected) in aot_cases {
        let dir = std::env::temp_dir().join(format!("sciscript_safe_{name}_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bin = dir.join(name);
        let rt_lib = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("target/debug/libsciscript_stdlib.a");
        build_native_executable(&format!("{name}.sci"), src, &bin, &rt_lib)
            .expect("AOT build should succeed");
        let output = std::process::Command::new(&bin).output().expect("run bin");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            output.status.code(),
            Some(1),
            "AOT `{name}` must exit cleanly with status 1 (not crash by signal), status={:?}",
            output.status
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("runtime error:") && stderr.contains(expected),
            "AOT `{name}` stderr should contain `runtime error:` and `{expected}`, got: {stderr}"
        );
    }
}

#[test]
fn jit_and_aot_string_and_object_arrays_add_slice_copy_deepcopy_and_zero_leaks() {
    let src = r#"
struct Item {
    label: str,
    vals: Vec<float, 2>,
}

fn run_str_arrays() -> int {
    // 1. String array literals, elementwise `+`, `.+`, scalar broadcast, equality, indexing, assignment
    var a = ['a', 'a']
    let b = ['b', 'b']
    let ab = a + b
    assert ab == ['ab', 'ab']
    assert ab != a
    assert (a .+ b) == ['ab', 'ab']
    assert (a .+ '!') == ['a!', 'a!']
    assert ('>' .+ b) == ['>b', '>b']
    assert ab.len() == 2
    assert ab[0] == 'ab'
    assert ab[-1] == 'ab'

    a[0] = 'x'
    a[1] += 'y'
    assert a == ['x', 'ay']
    a += ['1', '2']
    assert a == ['x1', 'ay2']

    // 2. Slicing & set-builder of strings
    let words = ['one', 'two', 'three', 'four']
    assert words[1..3] == ['two', 'three']
    assert words[0..=1] == ['one', 'two']
    let built = [for i in 0..3 { 'k=${i}' }]
    assert built == ['k=0', 'k=1', 'k=2']

    // 3. Copy & deepcopy on Vec<Item> (struct containing Vec<float, 2> + str)
    var items = [
        Item { label: 'p0', vals: [1.0, 2.0] },
        Item { label: 'p1', vals: [3.0, 4.0] },
    ]
    var shallow = copy(items)
    shallow[0].vals[0] = 99.0
    assert abs(items[0].vals[0] - 99.0) < 1e-12   // shallow copy shares Item elements

    var deep = deepcopy(items)
    deep[0].vals[0] = -7.0
    assert abs(items[0].vals[0] - 99.0) < 1e-12   // deepcopy duplicates Item AND inner Vec!
    assert deep[1].label == 'p1'

    let formatted = "${ab}"
    assert formatted == "[\"ab\", \"ab\"]"
    ab.len() + built.len() + items.len()
}

fn main() {
    let a = ['a', 'a']
    let b = ['b', 'b']
    print(a + b)
    print(run_str_arrays())
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("str_arrays.sci", src).expect("should compile");
    assert_eq!(jit.call_i64("run_str_arrays").unwrap(), 7);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero leaked RC objects after string/object array suite"
    );

    let out = compile_and_run_aot("str_arrays", src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, vec!["[\"ab\", \"ab\"]", "7"]);

    // Dynamic string-array length mismatch must cleanly return Err without crashing or leaking
    let mismatch_src = r#"
fn run() -> int {
    let a: Vec<str, ?> = ['a', 'b']
    let b: Vec<str, ?> = ['c']
    let c = a + b
    c.len()
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit_m = compile_to_jit("str_mismatch.sci", mismatch_src).expect("should compile");
    let err = jit_m.call_i64("run").expect_err("expected mismatch error");
    assert!(err.contains("length mismatch"), "got: {err}");
    assert_eq!(sciscript_stdlib::sciscript_rt::sci_live_objects(), 0);
}

#[test]
fn jit_and_aot_int_float_interop_end_to_end() {
    let src = r#"
use std.ad
use std.stats

const SCALE: float = 5

struct Pair {
    a: float,
    b: float,
}

fn poly(x: float) -> float = 2 * x^2 + 3 * x + 1

fn ret_int_tail(n: int) -> float {
    n
}

fn ret_int_early(n: int) -> float {
    return n
}

fn sum_vec3(v: Vec<float, 3>) -> float = sum(v)

fn sum_mat22(m: Mat<float, 2, 2>) -> float = sum(m)

fn run_interop() -> float {
    let n = 5
    let m = 2

    // 1. Mixed arithmetic & int/int -> float division & negative int power
    let prod = 5 * 1.2                      // 6.0
    let div_ii = n / m                      // 2.5
    let div_if = 5 / 2.0                    // 2.5
    let div_fi = 5.0 / 2                    // 2.5
    let neg_pow = 2 ^ -1                    // 0.5
    let pos_pow: int = 2 ^ 3                // 8
    let var_pow = 2 ^ m                     // 4.0

    // 2. Mixed comparisons
    assert 1 == 1.0
    assert 1 != 1.5
    assert 1 < 1.5
    assert 2 > 1.5
    assert 2 >= 2.0
    assert 2 <= 2.0

    // 3. Units with ints (including identity-scale `[m]` and spaceless literal syntax `2[N]`)
    let dist: float[m] = 5[m]
    let scaled_dist: float[m] = 2 * dist    // 10.0 [m]
    let half_dist: float[m] = scaled_dist / 2 // 5.0 [m]
    let freq: float[s^-1] = 1 / 2.0[s]      // 0.5 [s^-1]
    let force: float[N] = 2[N]
    let work: float[J] = force * dist       // 10.0 [J]
    assert abs((half_dist in [m]) - 5.0) < 1e-12
    assert abs((freq in [s^-1]) - 0.5) < 1e-12
    assert abs((work in [J]) - 10.0) < 1e-12

    // 4. Scalar widening in let/var/assign/returns/calls/builtins/AD
    let f_let: float = n                    // 5.0
    var f_var: float = 1
    f_var += 2                              // 3.0
    f_var *= 2                              // 6.0
    f_var /= 3                              // 2.0
    let r_tail = ret_int_tail(4)            // 4.0
    let r_early = ret_int_early(3)          // 3.0
    let trig = cos(0) + sin(0) + sqrt(4)    // 1.0 + 0.0 + 2.0 = 3.0
    let d_poly = ad.deriv(poly, 3)          // 4*3 + 3 = 15.0

    // 5. Mixed if / match branches
    let br_if = if true { 1 } else { 2.5 }  // 1.0
    let br_match = match m {
        0 => 0.5,
        2 => 4,
        _ => 1.5,
    }                                       // 4.0

    // 6. Struct & tuple literal widening
    let pt = Pair { a: 1, b: n }            // 1.0, 5.0
    let tup: (float, float) = (2, n)
    let (ta, tb) = tup                      // 2.0, 5.0

    // 7. Mixed & integer array/matrix literals + stdlib generics
    let mix_v = [1, 2.5, 3]                 // sum = 6.5
    let lit_v: Vec<float, 3> = [1, 2, 3]    // sum = 6.0
    let mix_m = [1, 2; 3.5, 4]              // sum = 10.5
    let s_v = sum_vec3([1, 2, 3])           // 6.0
    let s_m = sum_mat22([1, 2; 3, 4])       // 10.0
    let avg = stats.mean([1, 2, 3])         // 2.0
    let ls = linspace(0, 10, 5)             // [0, 2.5, 5, 7.5, 10] -> sum = 25.0
    let v_ops = sum(([1, 2] * 2.5) + ([1.0, 2.0] / 2)) // [2.5, 5.0] + [0.5, 1.0] -> 9.0

    let p1 = SCALE + prod + div_ii + div_if + div_fi + neg_pow + pos_pow + var_pow
    let p2 = f_let + f_var + r_tail + r_early + trig + d_poly
    let p3 = br_if + br_match + pt.a + pt.b + ta + tb
    let p4 = sum(mix_v) + sum(lit_v) + sum(mix_m) + s_v + s_m + avg + sum(ls) + v_ops
    p1 + p2 + p3 + p4
}

fn main() {
    print("${run_interop():.1f}")
}
"#;
    let expected = 5.0
        + 6.0
        + 2.5
        + 2.5
        + 2.5
        + 0.5
        + 8.0
        + 4.0
        + 5.0
        + 2.0
        + 4.0
        + 3.0
        + 3.0
        + 15.0
        + 1.0
        + 4.0
        + 1.0
        + 5.0
        + 2.0
        + 5.0
        + 6.5
        + 6.0
        + 10.5
        + 6.0
        + 10.0
        + 2.0
        + 25.0
        + 9.0;

    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("int_float_interop.sci", src).expect("should compile");
    let got = jit.call_f64("run_interop").unwrap();
    assert!(
        (got - expected).abs() < 1e-10,
        "expected {expected}, got {got}"
    );
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero leaked RC objects after int/float interop test"
    );

    let out = compile_and_run_aot("int_float_interop", src, None, &[]);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        format!("{expected:.1}")
    );
}

#[test]
fn print_and_interp_structs_tuples_units_and_fns() {
    let src = r#"
struct Empty {}

struct Inner {
    tag: str
    ok: bool
}

struct Outer {
    n: int
    len: float[m]
    inner: Inner
    pair: (int, str)
    v: Vec<float, 2>
}

struct Custom {
    x: int
}

impl Custom {
    pub fn to_str(self) -> str {
        "Custom(${self.x})"
    }
}

struct SelfWrap {
    k: int
}

impl SelfWrap {
    pub fn to_str(self) -> str {
        "wrap:${self}"
    }
}

fn helper(x: int) -> int = x + 1

fn run_checks() -> int {
    let e = Empty {}
    let o = Outer {
        n: 7,
        len: 2.5 [m],
        inner: Inner { tag: "hi", ok: true },
        pair: (3, "ok"),
        v: [1.0, 2.0]
    }
    let c = Custom { x: 42 }
    let sw = SelfWrap { k: 9 }
    let t = ((1, 2), false)
    let u = ()

    assert "${e}" == "Empty {}"
    assert "${o}" == "Outer { n: 7, len: 2.5, inner: Inner { tag: \"hi\", ok: true }, pair: (3, \"ok\"), v: [1.0000, 2.0000] }"
    assert "${c}" == "Custom(42)"
    assert "${sw}" == "wrap:SelfWrap { k: 9 }"
    assert "${t}" == "((1, 2), false)"
    assert "${u}" == "()"
    assert "${helper}" == "<fn>"
    1
}

fn main() {
    let e = Empty {}
    let o = Outer {
        n: 7,
        len: 2.5 [m],
        inner: Inner { tag: "hi", ok: true },
        pair: (3, "ok"),
        v: [1.0, 2.0]
    }
    let c = Custom { x: 42 }
    let sw = SelfWrap { k: 9 }
    let t = ((1, 2), false)
    let u = ()

    print(3.5)
    print(e)
    print(o)
    print(c)
    print(sw)
    print(t)
    print(u)
    print(helper)
    print("interp:${c}|${e}|${u}|${helper}")
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("print_structs.sci", src).expect("should compile");
    assert_eq!(jit.call_i64("run_checks").unwrap(), 1);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero leaked RC objects after struct/tuple/to_str stringification"
    );

    let out = compile_and_run_aot("print_structs", src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "3.5",
            "Empty {}",
            "Outer { n: 7, len: 2.5, inner: Inner { tag: \"hi\", ok: true }, pair: (3, \"ok\"), v: [1.0000, 2.0000] }",
            "Custom(42)",
            "wrap:SelfWrap { k: 9 }",
            "((1, 2), false)",
            "()",
            "<fn>",
            "interp:Custom(42)|Empty {}|()|<fn>",
        ]
    );
}

#[test]
fn print_and_interp_extern_handles_with_and_without_getters() {
    let src = r#"
use std.rng
use std.plot
use std.ode

fn zero_rhs(t: float[s], y: Vec<float, 1>) -> Vec<float, 1> {
    [0.0]
}

fn check_interp() -> int {
    let r = rng.new(seed: 1)
    let fig = plot.figure(title: "t")
    let sol = ode.solve(zero_rhs, y0: [1.0], t_span: (0.0 [s], 0.0 [s]))

    assert "${r}" == "<Rng>"
    assert "${fig}" == "<Figure>"
    assert "${sol}" == "<OdeSolution { t: [0.0000] }>"
    1
}

fn main() {
    let r = rng.new(seed: 1)
    let fig = plot.figure(title: "t")
    let sol = ode.solve(zero_rhs, y0: [1.0], t_span: (0.0 [s], 0.0 [s]))

    // Mix float printing and extern handle printing in the same function
    // (regression test for sci_print_f64 I64-vs-F64 signature clash).
    print(1.25)
    print(r)
    print(fig)
    print(sol)
    print("mix:${r}|${fig}|${sol}")
}
"#;
    let jit = compile_to_jit("print_externs.sci", src).expect("should compile");
    assert_eq!(jit.call_i64("check_interp").unwrap(), 1);

    let out = compile_and_run_aot("print_externs", src, None, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "1.25",
            "<Rng>",
            "<Figure>",
            "<OdeSolution { t: [0.0000] }>",
            "mix:<Rng>|<Figure>|<OdeSolution { t: [0.0000] }>",
        ]
    );
}

#[test]
fn print_and_interp_native_extern_counter_package() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let virtual_entry = workspace_root.join("examples/packages/counter/_print_test.sci");

    let src = r#"
use counter

fn main() {
    let c = counter.Counter.new(start: 10)
    let _ = c.increment(by: 5)
    print(2.5)
    print(c)
    assert "${c}" == "<Counter { value: 15 }>"
}
"#;
    run_source(&virtual_entry.display().to_string(), src)
        .expect("printing and interpolating native extern Counter should succeed");
}

#[test]
fn autodiff_errors_for_non_differentiable_and_succeeds_for_valid_control_flow() {
    let invalid_cases = [
        (
            "extern_target",
            r#"
use std.ad
@link_name("sci_floor")
extern "C" fn raw_floor(x: float) -> float
fn main() { print(ad.deriv(raw_floor, 1.5)) }
"#,
        ),
        (
            "fn_param_target",
            r#"
use std.ad
fn deriv_of(f: fn(float) -> float, x: float) -> float = ad.deriv(f, x)
fn sq(x: float) -> float = x * x
fn main() { print(deriv_of(sq, 2.0)) }
"#,
        ),
        (
            "floor_on_x",
            r#"
use std.ad
fn f(x: float) -> float = floor(x)
fn main() { print(ad.deriv(f, 1.5)) }
"#,
        ),
        (
            "rem_on_x",
            r#"
use std.ad
fn f(x: float) -> float = x % 2.0
fn main() { print(ad.deriv(f, 3.5)) }
"#,
        ),
        (
            "cast_to_int",
            r#"
use std.ad
fn f(x: float) -> float = (x as int) as float
fn main() { print(ad.deriv(f, 3.5)) }
"#,
        ),
    ];

    for (label, src) in invalid_cases {
        let res = compile_to_jit(&format!("{label}.sci"), src);
        let err = match res {
            Ok(_) => panic!("case `{label}` should have failed compilation with E0211"),
            Err(e) => e,
        };
        assert!(
            err.contains("E0211"),
            "case `{label}` expected E0211, got:\n{err}"
        );
    }

    // Valid differentiable functions (loops, branches, constants, inactive floor/helper, pipe)
    let valid_src = r#"
use std.ad
fn helper(u: float) -> float = u * u

fn loop_acc(x: float) -> float {
    var total = 0.0
    for i in 0..10 {
        total += cos(x) - x
    }
    return total
}

fn piecewise(x: float) -> float {
    if x > 0.0 {
        return x * x
    } else {
        return -3.0 * x
    }
}

fn constant_fn(x: float) -> float = 42.0

fn inactive_helpers(x: float) -> float {
    let c = floor(3.7) + helper(2.0)
    return x * c
}

fn piped(x: float) -> float = x |> sin |> cos

fn d_loop(x: float) -> float = ad.deriv(loop_acc, x)
fn d_piecewise(x: float) -> float = ad.deriv(piecewise, x)
fn d_const(x: float) -> float = ad.deriv(constant_fn, x)
fn d_inactive(x: float) -> float = ad.deriv(inactive_helpers, x)
fn d_piped(x: float) -> float = ad.deriv(piped, x)
"#;
    let jit = compile_to_jit("ad_valid_cases.sci", valid_src)
        .expect("valid differentiable functions should compile");

    let x = 0.7_f64;
    let got_loop = jit.call_f64_1("d_loop", x).unwrap();
    let exp_loop = 10.0 * (-x.sin() - 1.0);
    assert!((got_loop - exp_loop).abs() < 1e-12, "{got_loop} vs {exp_loop}");

    assert!((jit.call_f64_1("d_piecewise", 3.0).unwrap() - 6.0).abs() < 1e-12);
    assert!((jit.call_f64_1("d_piecewise", -2.0).unwrap() - (-3.0)).abs() < 1e-12);
    assert!((jit.call_f64_1("d_const", 5.0).unwrap() - 0.0).abs() < 1e-12);
    assert!((jit.call_f64_1("d_inactive", 5.0).unwrap() - 7.0).abs() < 1e-12);

    let got_piped = jit.call_f64_1("d_piped", x).unwrap();
    let exp_piped = -x.sin().sin() * x.cos();
    assert!((got_piped - exp_piped).abs() < 1e-12, "{got_piped} vs {exp_piped}");
}

#[test]
fn autodiff_interprocedural_aggregates_linalg_grad_and_stop_grad() {
    let src = r#"
use std.ad
struct Beam {
    pub w: float
    pub h: float
}

enum CrossSection {
    Rect(w: float, h: float)
    Area(a: float)
}

impl Beam {
    pub fn inertia(self) -> float {
        self.w * self.h^3 / 12.0
    }
}

fn helper_sq(u: float) -> float = u * u

fn struct_enum_comp(x: float) -> float {
    let b = Beam { w: 2.0 * x, h: x + 1.0 }
    let sec = CrossSection.Rect(w: b.w, h: b.h)
    let area = match sec {
        CrossSection.Rect(w, h) => w * h
        CrossSection.Area(a) => a
    }
    let vals = [for i in 1..=3 { helper_sq(x) * (i as float) }]
    b.inertia() + area + sum(vals)
}

// Differentiate through a dense linear solve `A(x) \ rhs(x)`:
// A(x) = [[x + 2, 1], [1, 2x + 3]], rhs(x) = [x^2, 3x + 1]
fn linear_solve_fn(x: float) -> float {
    let A = [x + 2.0, 1.0; 1.0, 2.0 * x + 3.0]
    let b = [x * x, 3.0 * x + 1.0]
    let sol = A \ b
    dot(sol, sol)
}

// Implicit Newton differentiation via `ad.stop_grad`: solve u^3 + u - x = 0 for u(x)
// Exact derivative: du/dx = 1 / (3*u^2 + 1)
fn implicit_cube_root(x: float) -> float {
    let x0 = ad.stop_grad(x)
    var u = 1.0
    for _ in 0..12 {
        let r = u^3 + u - x0
        let J = 3.0 * u * u + 1.0
        u = u - r / J
    }
    let r_sens = u^3 + u - x
    let J_const = ad.stop_grad(3.0 * u * u + 1.0)
    u - r_sens / J_const
}

fn multi_param_obj(p: Vec<float, 3>) -> float {
    let A = [p[0] + 3.0, p[1]; p[1], p[2] + 4.0]
    let b = [p[0] * p[2], p[1] + 2.0]
    let u = A \ b
    dot(u, b) + hypot(p[0], p[1]) + atan2(p[1], p[2])
}

fn d_struct_enum_comp(x: float) -> float = ad.deriv(struct_enum_comp, x)
fn d_linear_solve(x: float) -> float = ad.deriv(linear_solve_fn, x)
fn d_implicit(x: float) -> float = ad.deriv(implicit_cube_root, x)

fn test_all() -> float {
    // 1. value_and_deriv
    let (v1, dv1) = ad.value_and_deriv(linear_solve_fn, 1.5)
    let h = 1e-6
    let fd1 = (linear_solve_fn(1.5 + h) - linear_solve_fn(1.5 - h)) / (2.0 * h)
    assert abs(v1 - linear_solve_fn(1.5)) < 1e-12, "value_and_deriv primal mismatch"
    assert abs(dv1 - fd1) < 1e-7, "linear_solve_fn deriv mismatch"

    // 2. struct + enum + method + comprehension
    let dv2 = d_struct_enum_comp(2.0)
    let fd2 = (struct_enum_comp(2.0 + h) - struct_enum_comp(2.0 - h)) / (2.0 * h)
    assert abs(dv2 - fd2) < 1e-6, "struct_enum_comp deriv mismatch"

    // 3. implicit differentiation via ad.stop_grad
    let u_val = implicit_cube_root(10.0)
    let du_ad = d_implicit(10.0)
    let du_exact = 1.0 / (3.0 * u_val * u_val + 1.0)
    assert abs(du_ad - du_exact) < 1e-12, "implicit stop_grad deriv mismatch"

    // 4. ad.grad & ad.value_and_grad
    let p: Vec<float, 3> = [1.2, 0.7, 2.3]
    let g = ad.grad(multi_param_obj, p)
    let (v3, vg) = ad.value_and_grad(multi_param_obj, p)
    assert abs(v3 - multi_param_obj(p)) < 1e-12, "value_and_grad primal mismatch"
    for i in 0..3 {
        var pp = copy(p)
        var pm = copy(p)
        pp[i] += h
        pm[i] -= h
        let fd = (multi_param_obj(pp) - multi_param_obj(pm)) / (2.0 * h)
        assert abs(g[i] - fd) < 1e-6, "ad.grad component mismatch"
        assert abs(vg[i] - g[i]) < 1e-12, "ad.value_and_grad grad mismatch"
    }
    0.0
}
"#;
    let jit = compile_to_jit("ad_general_e2e.sci", src)
        .expect("general AD e2e program should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let res = jit.call_f64("test_all").unwrap();
    assert_eq!(res, 0.0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "general AD execution must have zero RC leaks"
    );
}

#[test]
fn std_optimization_slsqp_e2e_jit_and_zero_leaks() {
    let src = r#"
use std.ad
use std.optimization
use std.optimization.{Objective, Constraint, Eval, Problem, SlsqpOptions}

// 1. Unconstrained quadratic (both FD and ad.grad)
fn quad_obj(x: Vec<float, ?>) -> float {
    (x[0] - 3.0)^2 + 4.0 * (x[1] + 2.0)^2 + 5.0
}
fn quad_grad(x: Vec<float, ?>) -> Vec<float, ?> = ad.grad(quad_obj, x)

// 2. Nonlinear inequality-constrained problem (engineering convention g(x) <= 0):
//    min (x0 - 2)^2 + (x1 - 2)^2
//    s.t. x0^2 + x1^2 - 2 <= 0  (unit-ish circle of radius sqrt(2))
//         x0 - 0.5 <= 0
//    Exact optimum: x0 = 0.5, x1 = sqrt(1.75)
fn circle_obj(x: Vec<float, ?>) -> float {
    (x[0] - 2.0)^2 + (x[1] - 2.0)^2
}
fn circle_grad(x: Vec<float, ?>) -> Vec<float, ?> = ad.grad(circle_obj, x)

fn con_circle(x: Vec<float, ?>) -> float = x[0]^2 + x[1]^2 - 2.0
fn con_circle_grad(x: Vec<float, ?>) -> Vec<float, ?> = ad.grad(con_circle, x)
fn con_halfspace(x: Vec<float, ?>) -> float = x[0] - 0.5

// 3. Equality + inequality constrained problem:
//    min -(x0 + x1)  s.t.  x0^2 + x1^2 - 1 == 0  and  x0 - 0.6 <= 0
//    Exact optimum: (0.6, 0.8), fun = -1.4
fn lin_obj(x: Vec<float, ?>) -> float = -(x[0] + x[1])
fn lin_grad(x: Vec<float, ?>) -> Vec<float, ?> = ad.grad(lin_obj, x)
fn unit_circle_eq(x: Vec<float, ?>) -> float = x[0]^2 + x[1]^2 - 1.0
fn unit_circle_eq_grad(x: Vec<float, ?>) -> Vec<float, ?> = ad.grad(unit_circle_eq, x)
fn x0_cap(x: Vec<float, ?>) -> float = x[0] - 0.6

// 4. Infeasible constraints: x0 <= -1 and x0 >= 1
fn c_le_neg1(x: Vec<float, ?>) -> float = x[0] + 1.0
fn c_ge_pos1(x: Vec<float, ?>) -> float = 1.0 - x[0]

// 5. Coupled problem reusing shared evaluation across objective + inequality + equality
fn eval_coupled(x: Vec<float, ?>) -> Eval {
    let r2 = x[0]^2 + x[1]^2
    Eval {
        fun: -(x[0] + x[1]),
        ineq: [x[0] - 0.6],
        eq: [r2 - 1.0],
    }
}
fn scaled_quad_with_aux(x: Vec<float, ?>, weights: Vec<float, ?>, offset: float) -> float {
    weights[0] * x[0]^2 + weights[1] * x[1]^2 + offset
}

fn eval_coupled_manual(x: Vec<float, ?>) -> Eval {
    let r2 = x[0]^2 + x[1]^2
    Eval {
        fun: -(x[0] + x[1]),
        grad: Some([-1.0, -1.0]),
        ineq: [x[0] - 0.6],
        ineq_jac: Some([[1.0, 0.0]]),
        eq: [r2 - 1.0],
        eq_jac: Some([[2.0 * x[0], 2.0 * x[1]]]),
    }
}

fn run_tests() -> float {
    // Default args (FD, unconstrained)
    let r1 = optimization.slsqp(Objective.new(quad_obj), [0.0, 0.0])
    assert r1.success, "unconstrained FD failed"
    assert abs(r1.x[0] - 3.0) < 1e-4 && abs(r1.x[1] + 2.0) < 1e-4, "unconstrained FD x mismatch"
    assert abs(r1.fun - 5.0) < 1e-6, "unconstrained FD fun mismatch"

    // With ad.grad analytical gradient
    let r2 = optimization.slsqp(
        Objective { func: quad_obj, grad: Some(quad_grad) },
        [0.0, 0.0],
        options: SlsqpOptions { ftol: 1e-10, xtol: 1e-10, max_iter: 100 },
    )
    assert r2.success, "unconstrained AD failed"
    assert abs(r2.x[0] - 3.0) < 1e-6 && abs(r2.x[1] + 2.0) < 1e-6, "unconstrained AD x mismatch"
    assert r2.nfev < r1.nfev, "analytical gradient should use fewer evals than FD"

    // Multiple inequality constraints (mixing analytical ad.grad + FD Constraint.new)
    let r3 = optimization.slsqp(
        Objective { func: circle_obj, grad: Some(circle_grad) },
        [0.0, 0.0],
        bounds: [(-5.0, 5.0), (-5.0, 5.0)],
        ineq: [
            Constraint { func: con_circle, grad: Some(con_circle_grad) },
            Constraint.new(con_halfspace),
        ],
        options: SlsqpOptions { ftol: 1e-9, xtol: 1e-9, max_iter: 100 },
    )
    assert r3.success, "ineq problem failed"
    assert abs(r3.x[0] - 0.5) < 1e-4, "ineq x0 mismatch"
    assert abs(r3.x[1] - sqrt(1.75)) < 1e-4, "ineq x1 mismatch"

    // Combined equality + inequality constraints
    let r4 = optimization.slsqp(
        Objective { func: lin_obj, grad: Some(lin_grad) },
        [0.5, 0.5],
        bounds: [(0.0, 2.0), (0.0, 2.0)],
        ineq: [Constraint.new(x0_cap)],
        eq: [Constraint { func: unit_circle_eq, grad: Some(unit_circle_eq_grad), tol: 1e-7 }],
        options: SlsqpOptions { ftol: 1e-9, xtol: 1e-9, max_iter: 200 },
    )
    assert r4.success, "eq+ineq problem failed"
    assert abs(r4.x[0] - 0.6) < 1e-3 && abs(r4.x[1] - 0.8) < 1e-3, "eq+ineq x mismatch"
    assert abs(r4.fun + 1.4) < 1e-3, "eq+ineq fun mismatch"

    // Infeasible problem cleanly reports success == false
    let r5 = optimization.slsqp(
        Objective { func: quad_obj },
        [0.0, 0.0],
        ineq: [Constraint.new(c_le_neg1), Constraint.new(c_ge_pos1)],
    )
    assert !r5.success, "infeasible problem must report success == false"

    // Inverted bounds cleanly reports success == false
    let r6 = optimization.slsqp(
        Objective.new(quad_obj),
        [0.0, 0.0],
        bounds: [(5.0, 1.0), (0.0, 10.0)],
    )
    assert !r6.success, "inverted bounds must report success == false"

    // Coupled Problem.new with 1-arg `ad.value_and_grad(eval_coupled)` populating Eval gradients
    let r7 = optimization.slsqp_problem(
        Problem.new(ad.value_and_grad(eval_coupled), eq_tol: 1e-7),
        [0.5, 0.5],
        bounds: [(0.0, 2.0), (0.0, 2.0)],
        options: SlsqpOptions { ftol: 1e-9, xtol: 1e-9, max_iter: 200 },
    )
    assert r7.success, "Problem.new ad.value_and_grad failed"
    assert abs(r7.x[0] - 0.6) < 1e-3 && abs(r7.x[1] - 0.8) < 1e-3, "Problem.new ad.value_and_grad x mismatch"
    assert abs(r7.fun + 1.4) < 1e-3, "Problem.new ad.value_and_grad fun mismatch"

    // Coupled Problem.new with manual analytical gradients inside Eval
    let r7m = optimization.slsqp_problem(
        Problem.new(eval_coupled_manual, eq_tol: 1e-7),
        [0.5, 0.5],
        bounds: [(0.0, 2.0), (0.0, 2.0)],
        options: SlsqpOptions { ftol: 1e-9, xtol: 1e-9, max_iter: 200 },
    )
    assert r7m.success, "Problem.new manual Eval grad failed"
    assert abs(r7m.x[0] - 0.6) < 1e-3 && abs(r7m.x[1] - 0.8) < 1e-3, "Problem.new manual x mismatch"
    assert abs(r7m.fun + 1.4) < 1e-3, "Problem.new manual fun mismatch"

    // 1-arg `ad.grad(f)` with Objective.new + Constraint.new
    let r7b = optimization.slsqp(
        Objective.new(circle_obj, grad: Some(ad.grad(circle_obj))),
        [0.1, 0.5],
        bounds: [(-5.0, 5.0), (-5.0, 5.0)],
        ineq: [
            Constraint.new(con_circle, grad: Some(ad.grad(con_circle))),
            Constraint.new(con_halfspace, grad: Some(ad.grad(con_halfspace))),
        ],
        options: SlsqpOptions { ftol: 1e-9, xtol: 1e-9, max_iter: 100 },
    )
    assert r7b.success, "Objective/Constraint ad.grad failed"
    assert abs(r7b.x[0] - 0.5) < 1e-4 && abs(r7b.x[1] - sqrt(1.75)) < 1e-4, "ad.grad x mismatch"

    // Coupled Problem.new (cached FD when Eval leaves grad/jac as None)
    let r8 = optimization.slsqp_problem(
        Problem.new(eval_coupled, eq_tol: 1e-7),
        [0.5, 0.5],
        bounds: [(0.0, 2.0), (0.0, 2.0)],
        options: SlsqpOptions { ftol: 1e-9, xtol: 1e-9, max_iter: 200 },
    )
    assert r8.success, "Problem.new FD failed"
    assert abs(r8.x[0] - 0.6) < 1e-3 && abs(r8.x[1] - 0.8) < 1e-3, "Problem.new FD x mismatch"
    assert r7.nfev < r8.nfev && r7m.nfev < r8.nfev, "analytical Eval should use fewer evals than FD"

    // Multi-argument `ad.grad(f, x, aux...)` differentiates w.r.t. x only, treating aux as constant
    let g_aux = ad.grad(scaled_quad_with_aux, [2.0, 3.0], [5.0, 7.0], 11.0)
    assert abs(g_aux[0] - 20.0) < 1e-12 && abs(g_aux[1] - 42.0) < 1e-12, "multi-arg ad.grad mismatch"

    0.0
}
"#;
    let jit = compile_to_jit("std_optimization_slsqp.sci", src)
        .expect("std.optimization SLSQP e2e should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let res = jit.call_f64("run_tests").unwrap();
    assert_eq!(res, 0.0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "std.optimization SLSQP execution must have zero RC leaks"
    );
}

#[test]
fn std_optimization_check_gradients_e2e() {
    let src = r#"
use std.ad
use std.optimization
use std.optimization.{Eval, GradCheckOptions, Problem}

fn coupled_nonlinear(x: Vec<float, ?>) -> Eval {
    let x0 = x[0]
    let x1 = x[1]
    Eval {
        fun: sin(x0 * x1) + x0 * x0 * exp(x1),
        ineq: [x0 * x0 + x1 * x1 - 4.0, x0 - 2.0 * x1],
        eq: [x0 * x1 - 1.0],
    }
}

fn manual_wrong_grad(x: Vec<float, ?>) -> Eval {
    Eval {
        fun: x[0] * x[0] + 3.0 * x[1] * x[1],
        grad: Some([2.0 * x[0], -6.0 * x[1]]),
    }
}

fn manual_wrong_ineq_jac(x: Vec<float, ?>) -> Eval {
    Eval {
        fun: x[0] + x[1],
        grad: Some([1.0, 1.0]),
        ineq: [x[0] * x[1]],
        ineq_jac: Some([[x[1] + 1.0, x[0]]]),
    }
}

fn manual_no_grads(x: Vec<float, ?>) -> Eval {
    Eval {
        fun: x[0] * x[0] + x[1] * x[1],
    }
}

fn run_tests() -> float {
    // 1. AD-differentiated coupled nonlinear problem passes with tiny error
    let p_ad = Problem.new(ad.value_and_grad(coupled_nonlinear))
    let r1 = optimization.check_gradients(p_ad, [1.2, -0.4])
    assert r1.passed, "AD gradient check should pass"
    assert r1.max_abs_err < 1e-6, "AD max_abs_err too large"
    assert r1.max_rel_err < 1e-6, "AD max_rel_err too large"
    assert r1.nfev == 5, "central FD on 2D problem should use 5 evals"
    assert r1.grad_analytical.len() == 2 && r1.grad_fd.len() == 2, "grad length mismatch"
    assert r1.ineq_jac_analytical.len() == 2 && r1.ineq_jac_fd.len() == 2, "ineq_jac rows mismatch"
    assert r1.eq_jac_analytical.len() == 1 && r1.eq_jac_fd.len() == 1, "eq_jac rows mismatch"
    assert abs(r1.ineq_jac_analytical[0][0] - r1.ineq_jac_fd[0][0]) < 1e-6, "ineq_jac[0][0] mismatch"
    assert abs(r1.eq_jac_analytical[0][1] - r1.eq_jac_fd[0][1]) < 1e-6, "eq_jac[0][1] mismatch"

    // 2. Bound corners use one-sided FD without stepping outside bounds
    let r2 = optimization.check_gradients(
        p_ad,
        [0.0, 2.0],
        bounds: [(0.0, 2.0), (0.0, 2.0)],
    )
    assert r2.passed, "corner gradient check should pass"
    assert r2.nfev == 3, "both corners should use one-sided FD (3 evals)"

    // 3. Partial fixed variable (lb == ub) is skipped cleanly
    let r3 = optimization.check_gradients(
        p_ad,
        [1.0, 0.5],
        bounds: [(1.0, 1.0), (0.0, 2.0)],
    )
    assert r3.passed, "partial fixed variable check should pass"
    assert r3.nfev == 3, "only free variable should be perturbed"

    // 4. Wrong objective gradient fails
    let r4 = optimization.check_gradients(Problem.new(manual_wrong_grad), [1.0, 2.0])
    assert !r4.passed, "wrong obj grad must fail"
    assert r4.max_abs_err > 20.0, "wrong obj grad error magnitude mismatch"

    // 5. Wrong constraint Jacobian fails
    let r5 = optimization.check_gradients(Problem.new(manual_wrong_ineq_jac), [2.0, 3.0])
    assert !r5.passed, "wrong ineq_jac must fail"
    assert abs(r5.max_abs_err - 1.0) < 1e-3, "wrong ineq_jac error magnitude mismatch"

    // 6. Problem with no analytical gradients fails (not vacuously passing)
    let r6 = optimization.check_gradients(Problem.new(manual_no_grads), [1.0, 2.0])
    assert !r6.passed, "problem with no analytical gradients must fail"

    // 7. Out-of-bounds evaluation point fails cleanly
    let r7 = optimization.check_gradients(
        p_ad,
        [5.0, 0.5],
        bounds: [(0.0, 2.0), (0.0, 2.0)],
    )
    assert !r7.passed, "out-of-bounds x must fail"

    // 8. Custom tight options fail when fd_step is huge
    let r8 = optimization.check_gradients(
        p_ad,
        [1.2, -0.4],
        options: GradCheckOptions { fd_step: 1e-1, atol: 1e-10, rtol: 1e-10 },
    )
    assert !r8.passed, "huge fd_step with tight tolerance must fail"

    0.0
}
"#;
    let jit = compile_to_jit("std_optimization_check_gradients.sci", src)
        .expect("std.optimization check_gradients e2e should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let res = jit.call_f64("run_tests").unwrap();
    assert_eq!(res, 0.0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "std.optimization check_gradients execution must have zero RC leaks"
    );
}

#[test]
fn std_optimization_problem_ctx_and_zero_leaks() {
    let src = r#"
use std.ad
use std.optimization
use std.optimization.{Eval, Problem, SlsqpOptions}

struct Params {
    scale: float
    radius: float
}

// Minimize scale * (x + y) subject to x^2 + y^2 == radius^2
// Optimal: x = y = -radius / sqrt(2)
fn eval_f64_ctx(x: Vec<float, ?>, scale: float) -> Eval {
    Eval {
        fun: scale * (x[0] + x[1]),
        eq: [x[0] * x[0] + x[1] * x[1] - 1.0],
    }
}

fn eval_struct_ctx(x: Vec<float, ?>, p: Params) -> Eval {
    Eval {
        fun: p.scale * (x[0] + x[1]),
        eq: [x[0] * x[0] + x[1] * x[1] - p.radius * p.radius],
    }
}

fn eval_int_ctx(x: Vec<float, ?>, power: int) -> Eval {
    let r2 = x[0] * x[0] + x[1] * x[1]
    Eval {
        fun: (x[0] + x[1]) * power,
        eq: [r2 - 1.0],
    }
}

fn eval_bool_ctx(x: Vec<float, ?>, maximize_neg: bool) -> Eval {
    let s = if maximize_neg { 1.0 } else { -1.0 }
    Eval {
        fun: s * (x[0] + x[1]),
        eq: [x[0] * x[0] + x[1] * x[1] - 1.0],
    }
}

fn run_tests() -> float {
    let inv_s2 = 1.0 / sqrt(2.0)

    // 1. float ctx + AD + check_gradients + slsqp_problem
    let p_f64_ad = Problem.new(ad.value_and_grad(eval_f64_ctx), ctx: 3.5, eq_tol: 1e-7)
    let gc1 = optimization.check_gradients(p_f64_ad, [0.3, -0.7])
    assert gc1.passed, "f64 ctx gradient check failed"
    let r1 = optimization.slsqp_problem(
        p_f64_ad,
        [-0.2, -0.8],
        bounds: [(-2.0, 2.0), (-2.0, 2.0)],
        options: SlsqpOptions { ftol: 1e-8, xtol: 1e-8, max_iter: 100 },
    )
    assert r1.success, "f64 ctx AD slsqp failed"
    assert abs(r1.x[0] + inv_s2) < 1e-3 && abs(r1.x[1] + inv_s2) < 1e-3, "f64 ctx AD x mismatch"
    assert abs(r1.fun + 3.5 * sqrt(2.0)) < 1e-3, "f64 ctx AD fun mismatch"

    // 2. float ctx without AD (finite differences)
    let p_f64_fd = Problem.new(eval_f64_ctx, ctx: 2.0, eq_tol: 1e-7)
    let r2 = optimization.slsqp_problem(
        p_f64_fd,
        [-0.2, -0.8],
        bounds: [(-2.0, 2.0), (-2.0, 2.0)],
        options: SlsqpOptions { ftol: 1e-8, xtol: 1e-8, max_iter: 100 },
    )
    assert r2.success, "f64 ctx FD slsqp failed"
    assert abs(r2.x[0] + inv_s2) < 1e-3 && abs(r2.x[1] + inv_s2) < 1e-3, "f64 ctx FD x mismatch"
    assert abs(r2.fun + 2.0 * sqrt(2.0)) < 1e-3, "f64 ctx FD fun mismatch"

    // 3. struct (heap/RC ptr) ctx + AD + check_gradients + slsqp_problem
    let params = Params { scale: 5.0, radius: 2.0 }
    let p_struct = Problem.new(ad.value_and_grad(eval_struct_ctx), ctx: params, eq_tol: 1e-7)
    let gc3 = optimization.check_gradients(p_struct, [1.2, 0.8])
    assert gc3.passed, "struct ctx gradient check failed"
    let r3 = optimization.slsqp_problem(
        p_struct,
        [-0.4, -1.6],
        bounds: [(-3.0, 3.0), (-3.0, 3.0)],
        options: SlsqpOptions { ftol: 1e-8, xtol: 1e-8, max_iter: 100 },
    )
    assert r3.success, "struct ctx AD slsqp failed"
    let target = -2.0 * inv_s2
    assert abs(r3.x[0] - target) < 1e-3 && abs(r3.x[1] - target) < 1e-3, "struct ctx x mismatch"
    assert abs(r3.fun + 10.0 * sqrt(2.0)) < 1e-3, "struct ctx fun mismatch"

    // 4. int ctx + AD
    let p_int = Problem.new(ad.value_and_grad(eval_int_ctx), ctx: 4, eq_tol: 1e-7)
    let r4 = optimization.slsqp_problem(
        p_int,
        [-0.2, -0.8],
        bounds: [(-2.0, 2.0), (-2.0, 2.0)],
        options: SlsqpOptions { ftol: 1e-8, xtol: 1e-8, max_iter: 100 },
    )
    assert r4.success, "int ctx AD slsqp failed"
    assert abs(r4.fun + 4.0 * sqrt(2.0)) < 1e-3, "int ctx fun mismatch"

    // 5. bool ctx + AD
    let p_bool = Problem.new(ad.value_and_grad(eval_bool_ctx), ctx: false, eq_tol: 1e-7)
    let r5 = optimization.slsqp_problem(
        p_bool,
        [0.2, 0.8],
        bounds: [(-2.0, 2.0), (-2.0, 2.0)],
        options: SlsqpOptions { ftol: 1e-8, xtol: 1e-8, max_iter: 100 },
    )
    assert r5.success, "bool ctx AD slsqp failed"
    assert abs(r5.x[0] - inv_s2) < 1e-3 && abs(r5.x[1] - inv_s2) < 1e-3, "bool ctx x mismatch"

    0.0
}
"#;
    let jit = compile_to_jit("std_optimization_problem_ctx.sci", src)
        .expect("std.optimization Problem ctx e2e should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let res = jit.call_f64("run_tests").unwrap();
    assert_eq!(res, 0.0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "std.optimization Problem ctx execution must have zero RC leaks"
    );

    // Negative typecheck tests for Problem.new ctx:
    let bad_missing_ctx = r#"
use std.optimization.{Eval, Problem}
fn eval_with_ctx(x: Vec<float, ?>, s: float) -> Eval { Eval { fun: s * x[0] } }
fn main() { let _ = Problem.new(eval_with_ctx) }
"#;
    assert!(
        compile_to_jit("bad_missing_ctx.sci", bad_missing_ctx).is_err(),
        "Problem.new without ctx: for 2-arg eval must fail to compile"
    );

    let bad_ctx_type = r#"
use std.optimization.{Eval, Problem}
fn eval_with_ctx(x: Vec<float, ?>, s: float) -> Eval { Eval { fun: s * x[0] } }
fn main() { let _ = Problem.new(eval_with_ctx, ctx: "nope") }
"#;
    assert!(
        compile_to_jit("bad_ctx_type.sci", bad_ctx_type).is_err(),
        "Problem.new with mismatched ctx: type must fail to compile"
    );
}

#[test]
fn vectorized_ad_single_execution_proof_all_ops_edge_cases_and_zero_leaks() {
    let src = r#"
use std.ad
use std.linalg.{det, inv, trace}
use std.optimization
use std.optimization.{Eval, Problem, SlsqpOptions}

enum Shape {
    Rect(w: float, h: float),
    Circle(r: float),
}

struct Part {
    pub shape: Shape
    pub weight: float
}

impl Part {
    fn area(self) -> float {
        match self.shape {
            Shape.Rect(w, h) => w * h
            Shape.Circle(r) => 3.141592653589793 * r * r
        }
    }
}

// Proves vectorized forward-mode AD executes the function body ONCE for ALL k = 6 design variables!
fn counted_multi_op(x: Vec<float, ?>, mut counter: Vec<float, ?>) -> float {
    counter[0] = counter[0] + 1.0

    // Struct + enum + method dispatch
    let p1 = Part { shape: Shape.Rect(w: x[0], h: x[1]), weight: x[2] }
    let p2 = Part { shape: Shape.Circle(r: x[3]), weight: 1.0 }
    var acc = p1.area() * p1.weight + p2.area()

    // Scalar math & aliased self-updates (`acc = acc + ...`)
    acc = acc + sin(x[0]) * cos(x[1]) + exp(x[2] * 0.1) + ln(x[3] + 2.0) + sqrt(x[4]^2 + 1.0)
    acc = acc + hypot(x[0], x[1]) + atan2(x[1], x[0]) + cbrt(x[5] + 3.0)
    acc = acc + sinh(x[4] * 0.2) + cosh(x[5] * 0.2) + tanh(x[0] * 0.3)
    acc = acc + atan(x[1] * 0.5) + asin(x[2] * 0.1) + acos(x[3] * 0.1)
    acc = acc + log10(x[4] + 2.0) + log2(x[5] + 2.0) + abs(x[0] - 5.0)
    acc = acc + min(x[0], x[1]) + max(x[2], x[3]) + clamp(x[4], -10.0, 10.0)

    // Linear algebra: multi-RHS LU solve `A \ b`, `det`, `inv`, `trace`, `block_diag`, `concat`, `copy`
    let A = [x[0] + 4.0, x[1] * 0.5; x[2] * 0.25, x[3] + 5.0]
    let b = [x[4] + 1.0, x[5] + 2.0]
    let u = A \ b
    let u_copy = copy(u)
    let combo = concat([u_copy, [x[0] * x[5]]])
    let m1: Mat<float, ?, ?> = zeros(1, 1) .+ (x[4] + 2.0)
    let bd = block_diag([A, m1])

    acc + dot(u, b) + norm(combo) + det(A) + trace(inv(A)) + sum(bd)
}

// Implicit differentiation via `ad.stop_grad` Newton solve (proves Newton loop runs ONCE for k = 4!)
fn implicit_newton_primal(a: float, b: float, c: float, d: float, mut iters: Vec<float, ?>) -> float {
    // Solves u^3 + a*u - (b + c*d) = 0
    var u = 1.0
    for _ in 0..20 {
        iters[0] = iters[0] + 1.0
        let r = u^3 + a * u - (b + c * d)
        if abs(r) < 1e-13 {
            return u
        }
        u = u - r / (3.0 * u^2 + a)
    }
    u
}

fn implicit_root_obj(x: Vec<float, ?>, mut iters: Vec<float, ?>) -> float {
    let u_star = implicit_newton_primal(
        ad.stop_grad(x[0]),
        ad.stop_grad(x[1]),
        ad.stop_grad(x[2]),
        ad.stop_grad(x[3]),
        iters,
    )
    let r = u_star^3 + x[0] * u_star - (x[1] + x[2] * x[3])
    let dr_du = ad.stop_grad(3.0 * u_star^2 + x[0])
    let u_diff = u_star - r / dr_du
    u_diff^2 + 0.5 * u_diff
}

// Constant function (null tangent -> must normalize cleanly to zero vector)
fn const_fn(x: Vec<float, ?>) -> float = 42.0

// Empty input vector (k = 0 edge case)
fn sum_sq_any(x: Vec<float, ?>) -> float {
    var s = 0.0
    for i in 0..x.len() {
        s = s + x[i]^2
    }
    s
}

// Coupled Eval problem with 4 design variables (single vectorized pass per SLSQP evaluation!)
fn coupled_4d(x: Vec<float, ?>) -> Eval {
    let r2 = x[0]^2 + x[1]^2 + x[2]^2 + x[3]^2
    Eval {
        fun: (x[0] - 2.0)^2 + (x[1] - 1.0)^2 + (x[2] + 1.0)^2 + (x[3] - 0.5)^2,
        ineq: [r2 - 4.0, x[0] + x[1] - 2.0],
        eq: [x[2] + x[3]],
    }
}

fn run_tests() -> float {
    let x = [1.2, 2.3, 0.7, 1.5, 0.9, 1.1]
    var c1 = [0.0]
    let (v, g) = ad.value_and_grad(counted_multi_op, x, c1)
    assert c1[0] == 1.0, "vectorized ad.value_and_grad must execute body EXACTLY once for k=6"

    var c2 = [0.0]
    let g2 = ad.grad(counted_multi_op, x, c2)
    assert c2[0] == 1.0, "vectorized ad.grad must execute body EXACTLY once for k=6"
    assert abs(v - counted_multi_op(x, c2)) < 1e-12, "primal value mismatch"

    // Verify all 6 analytical gradient components against central finite differences
    let h = 1e-6
    var dummy = [0.0]
    for i in 0..6 {
        var xp = copy(x)
        var xm = copy(x)
        xp[i] = xp[i] + h
        xm[i] = xm[i] - h
        let fd = (counted_multi_op(xp, dummy) - counted_multi_op(xm, dummy)) / (2.0 * h)
        assert abs(g[i] - fd) < 1e-6, "vectorized AD value_and_grad component mismatch"
        assert abs(g2[i] - g[i]) < 1e-12, "ad.grad vs ad.value_and_grad mismatch"
    }

    // Verify implicit differentiation via ad.stop_grad runs Newton loop ONLY ONCE for k = 4
    let xr = [2.0, 3.0, 1.5, 4.0]
    var primal_iters = [0.0]
    let _ = implicit_root_obj(xr, primal_iters)
    var ad_iters = [0.0]
    let gr = ad.grad(implicit_root_obj, xr, ad_iters)
    assert ad_iters[0] == primal_iters[0], "stop_grad Newton loop must run once (not k times)"
    for i in 0..4 {
        var xp = copy(xr)
        var xm = copy(xr)
        xp[i] = xp[i] + h
        xm[i] = xm[i] - h
        let fd = (implicit_root_obj(xp, dummy) - implicit_root_obj(xm, dummy)) / (2.0 * h)
        assert abs(gr[i] - fd) < 1e-6, "implicit stop_grad vectorized AD mismatch"
    }

    // Constant function (null tangent -> exact zeros)
    let gc = ad.grad(const_fn, [1.0, 2.0, 3.0])
    assert gc.len() == 3 && gc[0] == 0.0 && gc[1] == 0.0 && gc[2] == 0.0, "const_fn grad must be zeros"
    let (vc, gvc) = ad.value_and_grad(const_fn, [1.0, 2.0])
    assert vc == 42.0 && gvc.len() == 2 && gvc[0] == 0.0 && gvc[1] == 0.0, "const_fn vag mismatch"

    // Empty vector edge case (k = 0)
    let empty_x: Vec<float, ?> = []
    let ge = ad.grad(sum_sq_any, empty_x)
    assert ge.len() == 0, "k=0 ad.grad must return empty vec"
    let (ve, gve) = ad.value_and_grad(sum_sq_any, empty_x)
    assert ve == 0.0 && gve.len() == 0, "k=0 ad.value_and_grad mismatch"

    // Coupled 4D SLSQP problem using single-pass vectorized `ad.value_and_grad(coupled_4d)`
    let opt_res = optimization.slsqp_problem(
        Problem.new(ad.value_and_grad(coupled_4d), eq_tol: 1e-7),
        [0.5, 0.5, -0.2, 0.2],
        bounds: [(-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)],
        options: SlsqpOptions { ftol: 1e-9, xtol: 1e-9, max_iter: 200 },
    )
    assert opt_res.success, "4D coupled vectorized AD SLSQP failed"
    assert abs(opt_res.x[2] + opt_res.x[3]) < 1e-5, "4D equality constraint violated"
    assert opt_res.x[0]^2 + opt_res.x[1]^2 + opt_res.x[2]^2 + opt_res.x[3]^2 <= 4.0 + 1e-5, "4D sphere violated"
    assert opt_res.x[0] + opt_res.x[1] <= 2.0 + 1e-5, "4D linear ineq violated"

    0.0
}
"#;

    let jit = compile_to_jit("vectorized_ad_comprehensive.sci", src)
        .expect("vectorized AD comprehensive test should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let res = jit.call_f64("run_tests").unwrap();
    assert_eq!(res, 0.0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "vectorized AD comprehensive execution must have zero RC leaks"
    );
}

#[test]
fn jit_and_aot_comprehensive_brace_comprehensions() {
    let src = r#"
struct Item {
    pub id: int
    pub label: str
    pub value: float
}

fn check_all() -> int {
    // 1. Range comprehensions: exclusive, inclusive, empty, reversed
    let sq = [for i in 0..5 { i * i }]
    assert sq == [0, 1, 4, 9, 16]

    let inc = [for i in 1..=4 { i * 10 }]
    assert inc == [10, 20, 30, 40]

    let empty_eq = [for i in 3..3 { i }]
    assert empty_eq.len() == 0

    let empty_rev = [for i in 5..2 { i }]
    assert empty_rev.len() == 0

    let empty_rev_inc = [for i in 5..=2 { i }]
    assert empty_rev_inc.len() == 0

    // 2. Filtered range comprehensions (partial match, zero match, identifier filter)
    let evens = [for i in 0..10 if i % 2 == 0 { i }]
    assert evens == [0, 2, 4, 6, 8]

    let none_match = [for i in 0..5 if i > 100 { i }]
    assert none_match.len() == 0

    let keep = true
    let all_kept = [for i in 0..3 if keep { i + 1 }]
    assert all_kept == [1, 2, 3]

    // 3. Multi-statement block bodies with local variables and branching
    let multi = [for i in 0..5 {
        let doubled = i * 2
        if doubled >= 4 {
            doubled + 1
        } else {
            -doubled
        }
    }]
    assert multi == [0, -2, 5, 7, 9]

    // 4. Nested comprehensions (Vec<Vec<int, ?>, ?>)
    let grid = [for r in 0..3 {
        [for c in 0..2 { r * 10 + c }]
    }]
    assert grid.len() == 3
    assert grid[0] == [0, 1]
    assert grid[1] == [10, 11]
    assert grid[2] == [20, 21]

    // 5. Iterating over Vec<float>, Vec<int>, Vec<bool>, Vec<str>
    let fs = [1.5, 2.5, 3.5]
    let fs_doubled = [for x in fs { x * 2.0 }]
    assert abs(sum(fs_doubled) - 15.0) < 1e-12

    let fs_big = [for x in fs if x > 2.0 { x + 10.0 }]
    assert fs_big.len() == 2
    assert abs(fs_big[0] - 12.5) < 1e-12
    assert abs(fs_big[1] - 13.5) < 1e-12

    let ints = [2, 3, 4, 5]
    let odd_sq = [for n in ints if n % 2 == 1 { n * n }]
    assert odd_sq == [9, 25]

    let flags = [true, false, true]
    let inverted = [for b in flags { !b }]
    assert inverted[0] == false && inverted[1] == true && inverted[2] == false

    let words = ["a", "bb", "ccc"]
    let excited = [for w in words { w + "!" }]
    assert excited == ["a!", "bb!", "ccc!"]

    let filtered_words = [for w in words if w != "bb" { "[" + w + "]" }]
    assert filtered_words == ["[a]", "[ccc]"]

    // 6. Struct literals inside body & iterating over Vec<Struct>
    let items = [for i in 0..4 {
        Item { id: i, label: "item-${i}", value: (i as float) * 1.5 }
    }]
    assert items.len() == 4
    assert items[2].label == "item-2"

    let big_labels = [for it in items if it.id >= 2 { it.label + ":ok" }]
    assert big_labels == ["item-2:ok", "item-3:ok"]

    // 7. Iterating over Vec<(int, float)> with tuple destructuring
    let pairs = [(1, 0.5), (2, 1.5), (3, 2.5)]
    let pair_sums = [for (a, b) in pairs if a != 2 { (a as float) + b }]
    assert pair_sums.len() == 2
    assert abs(pair_sums[0] - 1.5) < 1e-12
    assert abs(pair_sums[1] - 5.5) < 1e-12

    // 8. Physical units preserved across range & vector comprehensions
    let lens = [for i in 1..=3 { (i as float) * 2.0 [m] }]
    let cm_vals = [for l in lens { l in [cm] }]
    assert abs(sum(cm_vals) - 1200.0) < 1e-9

    sum(sq) + sum(inc) + sum(evens) + sum(multi) + sum(odd_sq)
}

fn main() {
    print("${check_all()}")
}
"#;
    // sum(sq)=30 + sum(inc)=100 + sum(evens)=20 + sum(multi)=19 + sum(odd_sq)=34 = 203
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("brace_comprehensions.sci", src).expect("JIT should compile");
    let res = jit.call_i64("check_all").expect("JIT should run");
    assert_eq!(res, 203);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "brace comprehensions must not leak RC-managed objects"
    );

    let out = compile_and_run_aot("brace_comprehensions_aot", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "203");
}

#[test]
fn jit_and_aot_phase1_inline_ops_and_phase2_fused_broadcasts() {
    let src = r#"
use std.ad
struct Particle {
    pub x: float
    pub id: int
    pub alive: bool
    pub name: str
    pub vel: Vec<float, ?>
}

enum Op {
    Zero
    Bias(offset: float, scale: int)
}

fn poly_with_inlined_reads(x: float) -> float {
    let c = [3.0, 2.0]
    let M = [1.0, 4.0; 5.0, 6.0]
    let p = Particle { x: 10.0, id: 1, alive: true, name: "p", vel: [0.0] }
    c[0] * x * x + M[1, 0] * x + p.x
}

fn run_all() -> float {
    // 1. Inline Vec/Mat positive & negative indexing + compound assignments
    var v = [10.0, 20.0, 30.0, 40.0]
    assert v.len() == 4
    assert abs(v[-1] - 40.0) < 1e-12
    v[-1] = 45.0
    v[1] += 5.0
    v[-4] *= 2.0
    assert abs(v[0] - 20.0) < 1e-12
    assert abs(v[1] - 25.0) < 1e-12
    assert abs(v[3] - 45.0) < 1e-12

    var M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]
    assert abs(M[1, 2] - 6.0) < 1e-12
    assert abs(M[-1, -1] - 6.0) < 1e-12
    assert abs(M[-2, -3] - 1.0) < 1e-12
    M[-1, -2] += 10.0
    M[0, -1] *= 3.0
    assert abs(M[1, 1] - 15.0) < 1e-12
    assert abs(M[0, 2] - 9.0) < 1e-12

    // 2. Inline scalar struct fields + RC fields + enum matching
    var p = Particle { x: 1.5, id: 7, alive: true, name: "alpha", vel: [1.0, 2.0] }
    p.x += 2.5
    p.id *= 3
    p.alive = false
    p.vel .+= 10.0
    p.vel .*= 2.0
    assert abs(p.x - 4.0) < 1e-12
    assert p.id == 21
    assert p.alive == false
    assert abs(p.vel[0] - 22.0) < 1e-12 && abs(p.vel[1] - 24.0) < 1e-12

    let op1 = Op.Bias(2.5, 4)
    let op2 = Op.Zero
    let eval_op1 = match op1 {
        Op.Zero => 0.0,
        Op.Bias(off, sc) => off + (sc as float),
    }
    let eval_op2 = match op2 {
        Op.Zero => 1.0,
        Op.Bias(off, _) => off,
    }
    assert abs(eval_op1 - 6.5) < 1e-12
    assert abs(eval_op2 - 1.0) < 1e-12

    // 3. Inline Retain/Release stress across loops & rebindings
    var shared = [1.0, 2.0, 3.0]
    for i in 0..20 {
        let alias1 = shared
        let alias2 = alias1
        assert abs(alias2[0] - 1.0) < 1e-12
        if i % 2 == 0 {
            shared = copy(alias2)
        }
    }

    // 4. Phase 2 fused vector broadcasts (multi-op, repeated leaf, scalar LHS/RHS, empty)
    let xs = linspace(0.0, 3.141592653589793, 64)
    let ones = (sin.(xs) .^ 2) .+ (cos.(xs) .^ 2)
    assert abs(sum(ones) - 64.0) < 1e-10

    let a = [1.0, 2.0, 4.0]
    let b = [4.0, 9.0, 16.0]
    let combo = abs.(log10.(exp.(ln.(a .* 10.0)))) .+ sqrt.(b) .- (-a)
    // log10(10*a) + sqrt(b) + a:
    //   i=0: 1.0 + 2.0 + 1.0 = 4.0
    //   i=1: (1 + log10(2)) + 3.0 + 2.0
    //   i=2: (1 + log10(4)) + 4.0 + 4.0
    assert abs(combo[0] - 4.0) < 1e-12
    assert abs(combo[1] - (6.0 + log10(2.0))) < 1e-12
    assert abs(combo[2] - (9.0 + log10(4.0))) < 1e-12

    let scalar_ops = (a .* 2.0 .+ 3.0) ./ 2.0 .+ (b .^ 0.5) .- 1.0
    // a + 1.5 + sqrt(b) - 1.0 = a + sqrt(b) + 0.5 = [3.5, 5.5, 8.5]
    assert abs(scalar_ops[0] - 3.5) < 1e-12
    assert abs(scalar_ops[1] - 5.5) < 1e-12
    assert abs(scalar_ops[2] - 8.5) < 1e-12

    let empty_v: Vec<float, ?> = zeros(0)
    let empty_res = (sin.(empty_v) .^ 2) .+ 1.0
    assert empty_res.len() == 0

    // 5. Fused broadcasts with units & affine temperature conversion + Mat*Vec leaf
    let d1 = [1.0, 2.0] [m]
    let d2 = [0.5, 1.5] [m]
    let d_cm = (d1 .+ d2) in [cm]
    assert abs(d_cm[0] - 150.0) < 1e-9 && abs(d_cm[1] - 350.0) < 1e-9

    let temps_k = [273.15, 373.15] [K]
    let temps_c = (temps_k .+ 10.0 [K]) in [degC]
    assert abs(temps_c[0] - 10.0) < 1e-9 && abs(temps_c[1] - 110.0) < 1e-9

    let A2 = [2.0, 0.0; 0.0, 3.0]
    let v2 = [4.0, 5.0]
    let mv_fused = (A2 * v2) .* 2.0 .+ 1.0
    assert abs(mv_fused[0] - 17.0) < 1e-12 && abs(mv_fused[1] - 31.0) < 1e-12

    // 6. Phase 2 fused matrix broadcasts (non-square 2x3 + compound assigns + empty)
    let P = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0]
    let Q = [2.0, 1.0, 0.5; 0.5, 2.0, 1.0]
    let mat_trig = (sin.(P) .^ 2) .+ (cos.(P) .^ 2)
    assert abs(sum(mat_trig) - 6.0) < 1e-11

    let mat_expr = 2.0 * P .+ (-Q) .* 4.0 .+ 1.0
    // (0,0): 2-8+1 = -5; (1,2): 12-4+1 = 9
    assert abs(mat_expr[0, 0] - (-5.0)) < 1e-12
    assert abs(mat_expr[1, 2] - 9.0) < 1e-12

    var mut_m = copy(P)
    mut_m += Q
    mut_m .-= 1.0
    mut_m .*= 2.0
    mut_m ./= 4.0
    // (0,0): (1+2-1)*2/4 = 1.0; (1,2): (6+1-1)*2/4 = 3.0
    assert abs(mut_m[0, 0] - 1.0) < 1e-12
    assert abs(mut_m[1, 2] - 3.0) < 1e-12

    let empty_m = zeros(0, 0) .+ zeros(0, 0)
    let (er, ec) = empty_m.shape()
    assert er == 0 && ec == 0

    // 7. Forward-mode AD with inactive inline Vec/Mat/Struct reads: d/dx(3x^2 + 5x + 10) at x=2 -> 17
    let deriv = ad.deriv(poly_with_inlined_reads, 2.0)
    assert abs(deriv - 17.0) < 1e-12

    sum(scalar_ops) + deriv
}

fn main() {
    print("${run_all():.1f}")
}
"#;
    // sum(scalar_ops)=17.5 + deriv=17.0 = 34.5
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("phase1_phase2.sci", src).expect("JIT compile should succeed");
    let res = jit.call_f64("run_all").expect("JIT run should succeed");
    assert!((res - 34.5).abs() < 1e-9, "got {res}");
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "Phase 1/2 inline ops and fused broadcasts must have zero RC leaks"
    );

    let out = compile_and_run_aot("phase1_phase2_aot", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "34.5");

    // 8. Runtime safety checks: inline OOB & fused broadcast shape mismatches must error cleanly
    let error_cases = [
        (
            "fn main() { let v: Vec<float, ?> = [1.0, 2.0]\n let _ = v[5] }",
            "out of bounds",
        ),
        (
            "fn main() { let v: Vec<float, ?> = [1.0, 2.0]\n let _ = v[-3] }",
            "out of bounds",
        ),
        (
            "fn main() { var v: Vec<float, ?> = [1.0, 2.0]\n v[4] = 9.0 }",
            "out of bounds",
        ),
        (
            "fn main() { let M: Mat<float, ?, ?> = [1.0, 2.0; 3.0, 4.0]\n let _ = M[2, 0] }",
            "matrix row",
        ),
        (
            "fn main() { let M: Mat<float, ?, ?> = [1.0, 2.0; 3.0, 4.0]\n let _ = M[0, -3] }",
            "matrix column",
        ),
        (
            "fn main() { var M: Mat<float, ?, ?> = [1.0, 2.0; 3.0, 4.0]\n M[0, 5] = 1.0 }",
            "matrix column",
        ),
        (
            "fn main() { let a: Vec<float, ?> = [1.0, 2.0]\n let b: Vec<float, ?> = [1.0, 2.0, 3.0]\n let _ = a .+ b }",
            "vector length mismatch",
        ),
        (
            "fn main() { let A: Mat<float, ?, ?> = zeros(2, 2)\n let B: Mat<float, ?, ?> = zeros(3, 2)\n let _ = A .+ B }",
            "matrix row mismatch",
        ),
        (
            "fn main() { let A: Mat<float, ?, ?> = zeros(2, 2)\n let B: Mat<float, ?, ?> = zeros(2, 3)\n let _ = A .+ B }",
            "matrix column mismatch",
        ),
    ];

    for (case_src, expected_err) in error_cases {
        sciscript_stdlib::sciscript_rt::reset_live_objects();
        let err = run_source("phase12_err.sci", case_src)
            .expect_err(&format!("expected runtime error for `{case_src}`"));
        assert!(
            err.contains(expected_err),
            "expected `{expected_err}` in `{err}` for `{case_src}`"
        );
        assert_eq!(
            sciscript_stdlib::sciscript_rt::sci_live_objects(),
            0,
            "runtime error path must not leak RC objects for `{case_src}`"
        );
    }
}


#[test]
fn jit_and_aot_rich_slicing_gather_scatter_masks_and_zero_leaks() {
    let src = r#"
fn test_all() -> float {
    // 1. Vec gather, scatter, slice assignment, compound broadcast, overlapping copy
    var v: Vec<float, ?> = [10.0, 20.0, 30.0, 40.0, 50.0]
    let gathered = v[[4, 0, -2]]
    assert gathered == [50.0, 10.0, 40.0]

    v[1..4] = [2.0, 3.0, 4.0]
    assert v == [10.0, 2.0, 3.0, 4.0, 50.0]

    v[1..=3] += 10.0
    assert v == [10.0, 12.0, 13.0, 14.0, 50.0]

    // Duplicate index scatter accumulates sequentially
    v[[0, 0, -1]] += [1.0, 2.0, -5.0]
    assert v[0] == 13.0 && v[-1] == 45.0

    // Overlapping slice assignment
    v[2..5] = v[0..3]
    assert v == [13.0, 12.0, 13.0, 12.0, 13.0]

    // 2. Elementwise comparisons, !mask, boolean mask indexing & assignment
    var w = [1.0, -2.0, 3.0, -4.0, 5.0]
    let pos = w .> 0.0
    let neg = !pos
    assert w[pos] == [1.0, 3.0, 5.0]
    assert w[neg] == [-2.0, -4.0]
    w[neg] = 0.0
    assert w == [1.0, 0.0, 3.0, 0.0, 5.0]
    w[pos] *= 2.0
    assert w == [2.0, 0.0, 6.0, 0.0, 10.0]

    // 3. Object Vec (Vec<str>) gather, mask, slice set, scatter
    var names: Vec<str, ?> = ["a", "b", "c", "d"]
    assert names[[3, 1]] == ["d", "b"]
    let m_str = [true, false, true, false]
    assert names[m_str] == ["a", "c"]
    names[1..3] = ["B", "C"]
    names[[0, -1]] = ["A", "D"]
    assert names == ["A", "B", "C", "D"]

    // 4. 2D Matrix subrange slicing, row/col subranges, gather/scatter, mask axes
    var M = zeros(4, 4)
    M[0..2, 0..2] = [1.0, 2.0; 3.0, 4.0]
    M[2..4, 2..4] = 5.0 * eye(2)
    M[0, 2..4] = [7.0, 8.0]
    M[2..4, 0] = [9.0, 10.0]
    assert M[0, 2..4] == [7.0, 8.0]
    assert M[2..4, 0] == [9.0, 10.0]
    assert M[0..2, 0..2] == [1.0, 2.0; 3.0, 4.0]

    // Index-list gather & scatter with +=
    let rows = [0, 3]
    let cols = [1, 2]
    let sub = M[rows, cols]
    assert sub == [2.0, 7.0; 0.0, 0.0]
    M[rows, cols] += [10.0, 20.0; 30.0, 40.0]
    assert M[0, 1] == 12.0 && M[0, 2] == 27.0 && M[3, 1] == 30.0 && M[3, 2] == 40.0

    // Mixed axis: range x index-list, mask x fullrange, scalar x mask
    let row_mask = [true, false, false, true]
    let r_sel = M[row_mask, ..]
    let (rr, rc) = r_sel.shape()
    assert rr == 2 && rc == 4
    let col_slice = M[.., [0, 3]]
    let (cr, cc) = col_slice.shape()
    assert cr == 4 && cc == 2
    M[1, [0, 3]] = [100.0, 200.0]
    assert M[1, 0] == 100.0 && M[1, 3] == 200.0

    // Matrix elementwise comparisons
    let gt = M .>= 100.0
    assert gt[1, 0] && gt[1, 3] && !gt[0, 0]

    sum(M) + sum(w)
}

fn main() {
    print("${test_all():.1f}")
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("rich_slicing.sci", src).expect("should compile");
    let got = jit.call_f64("test_all").unwrap();
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero RC leaks"
    );
    let out = compile_and_run_aot("rich_slicing_aot", src, None, &[]);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        format!("{got:.1}")
    );
}

#[test]
fn jit_and_aot_growable_vec_option_result_panic_and_zero_leaks() {
    let src = r#"
struct Item { id: int, name: str }

fn find_even(xs: Vec<int, ?>) -> Option<int> {
    for x in xs {
        if x % 2 == 0 {
            return Some(x)
        }
    }
    None
}

fn add_first_evens(a: Vec<int, ?>, b: Vec<int, ?>) -> Option<int> {
    let x = find_even(a)?
    let y = find_even(b)?
    Some(x + y)
}

fn safe_div(a: float, b: float) -> Result<float, str> {
    if b == 0.0 {
        return Err("divide by zero")
    }
    Ok(a / b)
}

fn chain_div(a: float, b: float, c: float) -> Result<float, str> {
    let q1 = safe_div(a, b)?
    let q2 = safe_div(q1, c)?
    Ok(q2)
}

fn run_test() -> int {
    // 1. Growable numeric & object Vecs
    var nums: Vec<int, ?> = []
    assert nums.is_empty()
    nums.push(10)
    nums.push(30)
    nums.insert(1, 20)
    nums.extend([40, 50])
    assert !nums.is_empty() && nums.len() == 5
    assert nums.remove(0) == 10
    nums.reverse()
    assert nums == [50, 40, 30, 20]
    assert nums.pop() == Some(20)
    nums.clear()
    assert nums.is_empty() && nums.pop() == None

    // concat on numeric & object vecs
    let c1 = concat([[1, 2], [], [3, 4, 5]])
    assert c1 == [1, 2, 3, 4, 5]
    let c2 = concat([["a", "b"], ["c"]])
    assert c2 == ["a", "b", "c"]

    var items: Vec<Item, ?> = []
    items.push(Item { id: 1, name: "one" })
    items.push(Item { id: 2, name: "two" })
    let popped_item = items.pop().unwrap()
    assert popped_item.id == 2 && popped_item.name == "two"

    // 2. Option<T>: Some/None, ?, ==, unwrap_or, expect, Option.Some / Option.None
    let o1: Option<int> = Option.Some(7)
    let o2: Option<int> = Option.None
    assert o1.is_some() && !o1.is_none()
    assert o2.is_none() && !o2.is_some()
    assert o1 == Some(7) && o1 != Some(8) && o1 != None && o2 == None
    assert o1.unwrap() == 7
    assert o1.expect("should exist") == 7
    assert o2.unwrap_or(99) == 99
    assert add_first_evens([1, 4, 5], [3, 6]) == Some(10)
    assert add_first_evens([1, 3], [2, 4]) == None
    assert "${o1}" == "Some(7)" && "${o2}" == "None"

    // 3. Result<T, E>: Ok/Err, ?, ==, unwrap, unwrap_or, unwrap_err, formatting
    let r1 = chain_div(100.0, 2.0, 5.0)
    let r2 = chain_div(100.0, 0.0, 5.0)
    assert r1.is_ok() && !r1.is_err()
    assert r2.is_err() && !r2.is_ok()
    assert r1.unwrap() == 10.0
    assert r2.unwrap_or(-1.0) == -1.0
    assert r2.unwrap_err() == "divide by zero"
    assert r1 == Ok(10.0) && r2 == Err("divide by zero") && r1 != r2
    assert "${r2}" == "Err(\"divide by zero\")"

    // 4. Non-returning panic in unreachable branch
    let checked = if o1.is_some() { o1.unwrap() } else { panic("unreachable") }
    checked + c1.len() + c2.len()
}

fn main() {
    print("${run_test()}")
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("growable_opt_res.sci", src).expect("should compile");
    let val = jit.call_i64("run_test").unwrap();
    assert_eq!(val, 7 + 5 + 3);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero RC leaks"
    );
    let out = compile_and_run_aot("growable_opt_res_aot", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "15");

    // Verify runtime panic / unwrap / expect / slice-mismatch errors capture cleanly with 0 leaks
    let err_cases = [
        ("fn main() { panic(\"boom!\") }", "boom!"),
        ("fn main() { let o: Option<int> = None\n let _ = o.unwrap() }", "None"),
        ("fn main() { let o: Option<int> = None\n let _ = o.expect(\"missing key\") }", "missing key"),
        ("fn main() { let r: Result<int, str> = Err(\"bad\")\n let _ = r.unwrap() }", "Err"),
        ("fn main() { let r: Result<int, str> = Ok(1)\n let _ = r.unwrap_err() }", "Ok"),
        ("fn main() { var v = [1.0, 2.0, 3.0]\n v[0..2] = [1.0, 2.0, 3.0] }", "length mismatch"),
        ("fn main() { var v = [1.0, 2.0]\n let _ = v[[true]] }", "boolean mask length"),
    ];
    for (esrc, needle) in err_cases {
        sciscript_stdlib::sciscript_rt::reset_live_objects();
        let err = run_source("opt_panic_err.sci", esrc)
            .expect_err(&format!("expected runtime error for `{esrc}`"));
        assert!(err.contains(needle), "expected `{needle}` in `{err}`");
        assert_eq!(
            sciscript_stdlib::sciscript_rt::sci_live_objects(),
            0,
            "error path must not leak RC objects for `{esrc}`"
        );
    }
}

#[test]
fn jit_and_aot_direct_for_loops_and_all_match_patterns_zero_leaks() {
    let src = r#"
struct Pt { x: int, y: int, label: str }

enum Shape {
    Point
    Circle(r: float)
    Rect(width: float, height: float)
    Box3(width: float, height: float, depth: float)
}

fn classify_int(n: int) -> str {
    match n {
        | ..-10 => "very_neg"
        -10..=-1 => "neg"
        0 => "zero"
        1 | 2 | 3 => "small"
        x @ 4..10 if x % 2 == 0 => "even_mid"
        4..10 => "odd_mid"
        10..=20 => "teens"
        21.. => "big"
    }
}

fn classify_float(x: float) -> int {
    match x {
        -1.5 => 1
        0.0..1.0 => 2
        1.0..=2.0 => 3
        _ => 4
    }
}

fn shape_area_or_perim(s: Shape) -> float {
    match s {
        Shape.Rect(w, h) | Shape.Box3(w, h, _) => w * h
        Shape.Circle(r: rad) => rad * rad
        Shape.Point => 0.0
    }
}

fn slice_score(xs: Vec<int, ?>) -> int {
    match xs {
        [] => 0
        [only] => only * 10
        [a, b] => a + b
        [first, ..mid, last] => first * 100 + mid.len() * 10 + last
    }
}

fn str_slice_score(xs: Vec<str, ?>) -> str {
    match xs {
        [] => "empty"
        ["start", ..rest] => "start:${rest.len()}"
        [.., "end"] => "ends"
        _ => "other"
    }
}

fn run_patterns() -> int {
    // 1. Ranges, negative literals, or-patterns, @ bindings, guards
    assert classify_int(-25) == "very_neg"
    assert classify_int(-10) == "neg"
    assert classify_int(-1) == "neg"
    assert classify_int(0) == "zero"
    assert classify_int(2) == "small"
    assert classify_int(6) == "even_mid"
    assert classify_int(7) == "odd_mid"
    assert classify_int(10) == "teens"
    assert classify_int(20) == "teens"
    assert classify_int(21) == "big"

    assert classify_float(-1.5) == 1
    assert classify_float(0.5) == 2
    assert classify_float(1.0) == 3
    assert classify_float(2.0) == 3
    assert classify_float(2.5) == 4

    // 2. Or-patterns with bindings & named variant fields & rest `..`
    assert shape_area_or_perim(Shape.Rect(3.0, 4.0)) == 12.0
    assert shape_area_or_perim(Shape.Box3(3.0, 5.0, 9.0)) == 15.0
    assert shape_area_or_perim(Shape.Circle(2.0)) == 4.0
    assert shape_area_or_perim(Shape.Point) == 0.0
    let box_depth = match Shape.Box3(1.0, 2.0, 7.0) {
        Shape.Box3(depth: d, ..) => d
        _ => 0.0
    }
    assert box_depth == 7.0

    // 3. Nested tuple patterns with `..`, literals, and or-patterns
    let t4 = (10, 20, 30, 40)
    let t_sum = match t4 {
        (first, .., last) => first + last
    }
    assert t_sum == 50
    let nested = match (2, "b") {
        (1 | 2, "a" | "b") => 99
        _ => 0
    }
    assert nested == 99

    // 4. Struct patterns (including nested inside Option!)
    let opt_pt = Some(Pt { x: 3, y: 4, label: "hit" })
    let pt_val = match opt_pt {
        Some(Pt { x: 0, .. }) => -1
        Some(p @ Pt { x, y, label: "hit" }) => x + y + p.x
        Some(_) | None => 0
    }
    assert pt_val == 10

    // 5. Slice patterns on numeric and string vectors
    assert slice_score([]) == 0
    assert slice_score([7]) == 70
    assert slice_score([3, 4]) == 7
    assert slice_score([1, 8, 9, 2]) == 122
    assert str_slice_score([]) == "empty"
    assert str_slice_score(["start", "a", "b"]) == "start:2"
    assert str_slice_score(["x", "end"]) == "ends"
    assert str_slice_score(["x", "y"]) == "other"

    // 6. Direct for loops over Vec (numeric, string, struct), enumerate, zip, break/continue
    var sum_v = 0
    for x in [1, 2, 3, 4, 5] {
        if x == 2 { continue }
        if x == 5 { break }
        sum_v += x
    }
    assert sum_v == 1 + 3 + 4

    var str_len_sum = 0
    for (i, s) in enumerate(["hi", "sci", "script"]) {
        str_len_sum += i + s.len()
    }
    assert str_len_sum == (0 + 2) + (1 + 3) + (2 + 6)

    let pts = [Pt { x: 1, y: 2, label: "a" }, Pt { x: 3, y: 4, label: "b" }]
    var pt_acc = 0
    for Pt { x, y, .. } in pts {
        pt_acc += x * y
    }
    assert pt_acc == 2 + 12

    var zip_acc = 0
    for (a, b) in zip([10, 20, 30], [1, 2]) {
        zip_acc += a + b
    }
    assert zip_acc == 11 + 22

    // Empty vector loop executes 0 times
    let empty_v: Vec<int, ?> = []
    var ran = 0
    for _ in empty_v {
        ran += 1
    }
    assert ran == 0

    // Comprehensions with struct/tuple destructuring
    let comp_xs = [for Pt { x, .. } in pts { x * 10 }]
    assert comp_xs == [10, 30]

    sum_v + str_len_sum + pt_acc + zip_acc
}

fn main() {
    print("${run_patterns()}")
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("for_and_patterns.sci", src).expect("should compile");
    let got = jit.call_i64("run_patterns").unwrap();
    assert_eq!(got, 8 + 14 + 14 + 33);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero RC leaks"
    );
    let out = compile_and_run_aot("for_and_patterns_aot", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "69");
}

#[test]
fn jit_and_aot_stdlib_math_and_linalg_additions_zero_leaks() {
    let src = r#"
use std.linalg

fn run_math_linalg() -> float {
    // Scalar math + SI units + broadcasting
    let h: float[m] = hypot(3.0 [m], 4.0 [m])
    assert abs((h in [m]) - 5.0) < 1e-12
    assert abs(atan2(1.0 [m], -1.0 [m]) - 0.75 * PI) < 1e-12
    assert abs(cbrt(-27.0) - (-3.0)) < 1e-12
    assert sign(-4.2) == -1.0 && sign(0.0) == 0.0 && sign(9.0) == 1.0
    assert clamp(15, 0, 10) == 10 && clamp(-3, 0, 10) == 0
    assert abs((clamp(12.0 [m], 0.0 [m], 5.0 [m]) in [m]) - 5.0) < 1e-12
    assert min(3, 7) == 3 && max(3, 7) == 7
    assert abs((min(2.0 [m], 5.0 [m]) in [m]) - 2.0) < 1e-12
    assert abs((max(2.0 [m], 5.0 [m]) in [m]) - 5.0) < 1e-12

    let cb = cbrt.([-8.0, 0.0, 27.0])
    assert abs(cb[0] + 2.0) < 1e-12 && cb[1] == 0.0 && abs(cb[2] - 3.0) < 1e-12
    let sg = sign.([-5.0, 0.0, 3.0])
    assert sg == [-1.0, 0.0, 1.0]

    // Matrix constructors: eye, outer, diag, block_diag, vstack, hstack
    let I3 = eye(3)
    assert diag(I3) == [1.0, 1.0, 1.0]
    let D = diag([2.0, 3.0])
    assert D == [2.0, 0.0; 0.0, 3.0]
    let O = outer([1.0, 2.0], [3.0, 4.0])
    assert O == [3.0, 4.0; 6.0, 8.0]
    let BD = block_diag([[1.0, 2.0; 3.0, 4.0], eye(2)])
    let (br, bc) = BD.shape()
    assert br == 4 && bc == 4 && BD[2, 2] == 1.0 && BD[0, 3] == 0.0
    let VS = vstack([eye(2), 2.0 * eye(2)])
    assert VS.shape() == (4, 2) && VS[2, 0] == 2.0
    let HS = hstack([eye(2), 3.0 * eye(2)])
    assert HS.shape() == (2, 4) && HS[1, 3] == 3.0

    // std.linalg: trace, det, inv
    let A = [2.0, 1.0, 1.0; 1.0, 3.0, 2.0; 1.0, 0.0, 0.0]
    assert abs(linalg.trace(A) - 5.0) < 1e-12
    assert abs(linalg.det(A) - (-1.0)) < 1e-12
    let Ainv = linalg.inv(A)
    let prod = A * Ainv
    assert norm(prod - eye(3)) < 1e-11

    linalg.trace(A) + linalg.det(A) + (h in [m])
}

fn main() {
    print("${run_math_linalg():.2f}")
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("math_linalg.sci", src).expect("should compile");
    let got = jit.call_f64("run_math_linalg").unwrap();
    assert!((got - 9.0).abs() < 1e-11, "got {got}");
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero RC leaks"
    );
    let out = compile_and_run_aot("math_linalg_aot", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "9.00");
}

#[test]
fn jit_and_aot_inlined_mir_ops_fused_reductions_ad_and_zero_leaks() {
    let src = r#"
use std.ad
struct Node {
    tag: str,
    vals: Vec<float, ?>,
}

fn ad_test_fn(x: float) -> float {
    abs(x) * 2.0 + x^3 + x^2 + x^(-1)
}

fn run_all() -> float {
    // 1. Scalar floor/ceil/sign/min/max/clamp/const-pow/irem
    assert floor(2.9) == 2.0 && floor(-2.1) == -3.0
    assert ceil(2.1) == 3.0 && ceil(-2.9) == -2.0
    assert sign(-7.5) == -1.0 && sign(0.0) == 0.0 && sign(3.2) == 1.0
    assert min(10, -3) == -3 && max(10, -3) == 10
    assert min(2.5, -1.5) == -1.5 && max(2.5, -1.5) == 2.5
    assert clamp(15, 0, 10) == 10 && clamp(-5, 0, 10) == 0 && clamp(4, 0, 10) == 4
    assert clamp(15.0, 0.0, 10.0) == 10.0 && clamp(-5.0, 0.0, 10.0) == 0.0 && clamp(4.5, 0.0, 10.0) == 4.5
    assert 17 % 5 == 2 && (-17) % 5 == -2

    let x = 2.0
    assert x^0 == 1.0 && x^1 == 2.0 && x^2 == 4.0 && x^3 == 8.0 && x^4 == 16.0 && x^5 == 32.0
    assert abs(x^(-1) - 0.5) < 1e-12 && abs(x^(-2) - 0.25) < 1e-12 && abs(4.0^0.5 - 2.0) < 1e-12

    // 2. TupleGetPtr + ObjVecLen + ObjVecGet (positive & negative indices, loop rebinding)
    let nodes = [
        Node { tag: "a", vals: [1.0, 2.0] },
        Node { tag: "bc", vals: [3.0, 4.0, 5.0] },
    ]
    assert nodes.len() == 2
    assert nodes[-1].tag == "bc"
    var acc = 0.0
    for nd in nodes {
        let vs = nd.vals
        acc += sum(vs) + nd.tag.len()
    }
    // (1+2+1) + (3+4+5+2) = 4 + 14 = 18
    assert abs(acc - 18.0) < 1e-12

    // 3. Destructured mat.shape() + non-aliasing & self-aliasing slice/scatter/extend
    var M = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0; 7.0, 8.0, 9.0]
    let (mr, mc) = M.shape()
    assert mr == 3 && mc == 3
    let sub = M[0..2, 1..3]
    M[1..3, 0..2] = sub
    assert M[1, 0] == 2.0 && M[2, 1] == 6.0
    M[0..2, 0..2] = M[1..3, 1..3]
    assert M[0, 0] == 3.0 && M[1, 1] == 9.0
    var v: Vec<float, ?> = [1.0, 2.0, 3.0]
    v.extend(v)
    assert v.len() == 6 && v[0] == 1.0 && v[3] == 1.0 && v[5] == 3.0

    // 4. Fused reductions + broadcast comparisons + floor/ceil broadcast + cross
    let a = [1.0, 2.0, 3.0, 4.0]
    let b = [4.0, 3.0, 2.0, 1.0]
    let sse = sum((a - b) .^ 2)
    assert abs(sse - 20.0) < 1e-12
    assert abs(min(a .+ 10.0) - 11.0) < 1e-12
    assert abs(max(a * 3.0 .- 1.0) - 11.0) < 1e-12
    let A = [1.0, -2.0; 3.0, 4.0]
    assert abs(sum(A * 2.0) - 12.0) < 1e-12
    assert abs(min(A .- 1.0) - (-3.0)) < 1e-12
    assert abs(max(A .+ 5.0) - 9.0) < 1e-12

    let mask = (a * 2.0 .- 5.0) .> 0.0
    assert mask == [false, false, true, true]
    assert abs(sum(a[mask]) - 7.0) < 1e-12
    let fl = floor.([1.9, -1.1])
    let cl = ceil.([1.1, -1.9])
    assert fl == [1.0, -2.0] && cl == [2.0, -1.0]

    let cr = cross([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert cr == [-3.0, 6.0, -3.0]

    // 5. Empty reductions match runtime semantics
    let empty: Vec<float, ?> = []
    assert sum(empty) == 0.0

    // 6. Forward-mode AD through branchless abs and expanded constant powers (x^3, x^2, x^-1)
    // d/dx (2|x| + x^3 + x^2 + 1/x) = 2*sign(x) + 3x^2 + 2x - 1/x^2
    // At x = -0.5: -2 + 0.75 - 1.0 - 4.0 = -6.25
    let d1 = ad.deriv(ad_test_fn, -0.5)
    assert abs(d1 - (-6.25)) < 1e-12
    // At x = 2.0: 2 + 12 + 4 - 0.25 = 17.75
    let d2 = ad.deriv(ad_test_fn, 2.0)
    assert abs(d2 - 17.75) < 1e-12

    acc + sse + d1 + d2
}

fn main() {
    print("${run_all():.2f}")
}
"#;
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let jit = compile_to_jit("inlined_mir_ops.sci", src).expect("should compile");
    let got = jit.call_f64("run_all").unwrap();
    // 18 + 20 - 6.25 + 17.75 = 49.50
    assert!((got - 49.5).abs() < 1e-11, "got {got}");
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "expected zero RC leaks"
    );

    let out = compile_and_run_aot("inlined_mir_ops_aot", src, None, &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "49.50");
}

#[test]
fn jit_inlined_traps_report_exact_errors_without_crashing() {
    // 1. Inlined assert failure preserves exact error message
    let assert_src = r#"
fn boom() -> int {
    assert 1 == 2, "custom boom"
    42
}
"#;
    let jit = compile_to_jit("assert_boom.sci", assert_src).expect("should compile");
    let err = jit.call_i64("boom").expect_err("expected captured assertion error");
    assert!(err.contains("SciScript assertion failed: custom boom"), "got {err}");

    // 2. Inlined clamp invalid bounds preserves exact error message
    let clamp_src = r#"
fn boom_clamp() -> float {
    clamp(5.0, 10.0, 2.0)
}
"#;
    let jit2 = compile_to_jit("clamp_boom.sci", clamp_src).expect("should compile");
    let err2 = jit2
        .call_f64("boom_clamp")
        .expect_err("expected captured clamp error");
    assert!(err2.contains("clamp bounds invalid: lo > hi"), "got {err2}");

    // 3. Inlined int clamp invalid bounds + fused reduction shape mismatch
    let clamp_int_src = r#"
fn boom_clamp_int() -> int {
    clamp(5, 10, 2)
}
"#;
    let jit3 = compile_to_jit("clamp_int_boom.sci", clamp_int_src).expect("should compile");
    let err3 = jit3
        .call_i64("boom_clamp_int")
        .expect_err("expected captured int clamp error");
    assert!(err3.contains("clamp bounds invalid: lo > hi"), "got {err3}");

    let red_mismatch_src = r#"
fn boom_reduce_mismatch() -> float {
    let a: Vec<float, ?> = [1.0, 2.0]
    let b: Vec<float, ?> = [1.0, 2.0, 3.0]
    sum(a + b)
}
"#;
    let jit3b =
        compile_to_jit("reduce_mismatch.sci", red_mismatch_src).expect("should compile");
    let err3b = jit3b
        .call_f64("boom_reduce_mismatch")
        .expect_err("expected captured shape mismatch error");
    assert!(err3b.contains("length mismatch"), "got {err3b}");

    // 4. Inlined integer remainder by zero fast-path trap
    let rem_src = r#"
fn boom_rem() -> int {
    let z = 0
    17 % z
}
"#;
    let jit4 = compile_to_jit("rem_boom.sci", rem_src).expect("should compile");
    let err4 = jit4
        .call_i64("boom_rem")
        .expect_err("expected captured rem-by-zero error");
    assert!(err4.contains("integer remainder by zero"), "got {err4}");

    // 5. Inlined ObjVecGet OOB trap
    let oob_src = r#"
fn boom_obj_oob() -> int {
    let ss: Vec<str, ?> = ["hi", "there"]
    var idx = 5
    let s = ss[idx]
    s.len()
}
"#;
    let jit5 = compile_to_jit("obj_oob.sci", oob_src).expect("should compile");
    let err5 = jit5
        .call_i64("boom_obj_oob")
        .expect_err("expected captured obj_vec OOB error");
    assert!(err5.contains("out of bounds"), "got {err5}");
}

#[test]
fn static_dispatch_traits_monomorphization_ad_and_zero_leaks() {
    let src = r#"
use std.ad

trait Area {
    fn area(self) -> float
}

trait Zero {
    fn zero() -> Self
}

trait Scale {
    fn scale(mut self, k: float)
}

struct Rect { w: float, h: float }
struct Circle { r: float }
enum ShapeKind { Square(float), Empty }

impl Area for Rect {
    fn area(self) -> float = self.w * self.h
}
impl Zero for Rect {
    fn zero() -> Self = Rect { w: 0.0, h: 0.0 }
}
impl Scale for Rect {
    fn scale(mut self, k: float) {
        self.w = self.w * k
        self.h = self.h * k
    }
}

impl Area for Circle {
    fn area(self) -> float = 3.0 * self.r * self.r
}

impl Area for ShapeKind {
    fn area(self) -> float {
        match self {
            ShapeKind.Square(s) => s * s,
            ShapeKind.Empty => 0.0,
        }
    }
}

impl Area for float {
    fn area(self) -> float = self * self
}
impl Zero for float {
    fn zero() -> Self = 0.0
}

fn single_area<T: Area>(x: T) -> float = x.area()
fn weighted_area<U: Area>(x: U, w: float) -> float = w * single_area(x)

fn total_area<T: Area>(items: Vec<T, ?>) -> float {
    var acc = 0.0
    for it in items {
        acc = acc + it.area()
    }
    acc
}

fn make_zero<T: Zero>() -> T = T.zero()

fn scale_twice<T: Scale>(mut x: T, k: float) {
    x.scale(k)
    x.scale(k)
}

fn ad_area_obj(x: Vec<float, 2>) -> float {
    let r = Rect { w: x[0], h: x[1] }
    let c = Circle { r: x[0] }
    weighted_area(r, 2.0) + single_area(c)
}

fn run_trait_tests() -> float {
    // 1. Structs, enums, primitives via generic static dispatch
    var r = Rect { w: 3.0, h: 4.0 }
    let c = Circle { r: 2.0 }
    let sq = ShapeKind.Square(5.0)
    let em = ShapeKind.Empty

    assert abs(single_area(r) - 12.0) < 1e-12, "Rect area"
    assert abs(single_area(c) - 12.0) < 1e-12, "Circle area"
    assert abs(single_area(sq) - 25.0) < 1e-12, "Enum Square area"
    assert abs(single_area(em) - 0.0) < 1e-12, "Enum Empty area"
    assert abs(single_area(4.0) - 16.0) < 1e-12, "float area"

    // 2. Nested generic forwarding
    assert abs(weighted_area(r, 0.5) - 6.0) < 1e-12, "nested generic Rect"
    assert abs(weighted_area(c, 2.0) - 24.0) < 1e-12, "nested generic Circle"

    // 3. Vec<T, ?> monomorphized for both ObjVec (Rect) and float SciVec (float)
    let rects = [Rect { w: 2.0, h: 3.0 }, Rect { w: 4.0, h: 5.0 }]
    assert abs(total_area(rects) - 26.0) < 1e-12, "total_area<Rect>"
    let floats = [2.0, 3.0, 4.0]
    assert abs(total_area(floats) - 29.0) < 1e-12, "total_area<float>"

    // 4. Static trait methods via T.zero()
    let zr: Rect = make_zero()
    let zf: float = make_zero()
    assert abs(zr.w) < 1e-12 && abs(zr.h) < 1e-12, "Rect.zero()"
    assert abs(zf) < 1e-12, "float.zero()"

    // 5. mut self trait method
    scale_twice(r, 2.0)
    assert abs(r.w - 12.0) < 1e-12 && abs(r.h - 16.0) < 1e-12, "scale_twice<Rect>"

    // 6. Forward-mode AD through statically monomorphized generic trait functions!
    // ad_area_obj([w, h]) = 2 * w * h + 3 * w^2
    // d/dw = 2*h + 6*w, d/dh = 2*w
    let (v, g) = ad.value_and_grad(ad_area_obj, [3.0, 5.0])
    assert abs(v - (2.0 * 3.0 * 5.0 + 3.0 * 9.0)) < 1e-12, "AD primal value"
    assert abs(g[0] - (2.0 * 5.0 + 6.0 * 3.0)) < 1e-12, "AD grad[0]"
    assert abs(g[1] - (2.0 * 3.0)) < 1e-12, "AD grad[1]"

    0.0
}
"#;

    let jit = compile_to_jit("static_traits_e2e.sci", src)
        .expect("static-dispatch traits test should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let res = jit.call_f64("run_trait_tests").unwrap();
    assert_eq!(res, 0.0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "static-dispatch traits execution must have zero RC leaks"
    );
}

#[test]
fn generic_structs_enums_impl_ad_and_zero_leaks() {
    let src = r#"
use std.ad

struct Box<T> {
    value: T,
}

impl<T> Box<T> {
    fn get(self) -> T = self.value
    fn set(mut self, v: T) {
        self.value = v
    }
}

struct Pair<A, B> {
    first: A,
    second: B,
}

enum MyOpt<T> {
    None,
    Some(T),
}

fn unbox<T>(b: Box<T>) -> T = b.value

fn unwrap_or<T>(o: MyOpt<T>, default: T) -> T {
    match o {
        MyOpt.None => default,
        MyOpt.Some(v) => v,
    }
}

fn box_quad(x: float) -> float {
    let b: Box<float> = Box { value: x }
    b.value * b.value + 3.0 * b.value
}

fn run_generic_tests() -> float {
    // 1. Box<int>, Box<float>, Box<str> (distinct MIR field types: I64, F64, RC Ptr)
    var bi: Box<int> = Box { value: 7 }
    let bf: Box<float> = Box { value: 3.5 }
    let bs: Box<str> = Box { value: "sciscript" }
    assert bi.get() == 7, "Box<int>.get()"
    bi.set(42)
    assert bi.get() == 42, "Box<int>.set()"
    assert abs(bf.get() - 3.5) < 1e-12, "Box<float>.get()"
    assert bs.get() == "sciscript", "Box<str>.get()"
    assert unbox(bi) == 42, "unbox<int>"
    assert abs(unbox(bf) - 3.5) < 1e-12, "unbox<float>"
    assert unbox(bs) == "sciscript", "unbox<str>"

    // 2. Pair<A, B> and nested Box<Pair<int, float>>
    let p: Pair<int, float> = Pair { first: 5, second: 2.25 }
    let nested: Box<Pair<int, float>> = Box { value: p }
    assert nested.value.first == 5, "nested pair first"
    assert abs(nested.value.second - 2.25) < 1e-12, "nested pair second"

    // 3. Generic enum MyOpt<float> and MyOpt<str> with match
    let none_f: MyOpt<float> = MyOpt.None
    let some_f: MyOpt<float> = MyOpt.Some(9.5)
    let none_s: MyOpt<str> = MyOpt.None
    let some_s: MyOpt<str> = MyOpt.Some("ok")
    assert abs(unwrap_or(none_f, -1.0) - (-1.0)) < 1e-12, "MyOpt<float>.None"
    assert abs(unwrap_or(some_f, -1.0) - 9.5) < 1e-12, "MyOpt<float>.Some"
    assert unwrap_or(none_s, "fallback") == "fallback", "MyOpt<str>.None"
    assert unwrap_or(some_s, "fallback") == "ok", "MyOpt<str>.Some"

    // 4. Forward-mode AD through generic struct Box<float>
    // d/dx (x^2 + 3x) at x = 4 is 11
    let (v, dv) = ad.value_and_deriv(box_quad, 4.0)
    assert abs(v - 28.0) < 1e-12, "AD Box<float> value"
    assert abs(dv - 11.0) < 1e-12, "AD Box<float> deriv"

    0.0
}
"#;

    let jit = compile_to_jit("generic_structs_enums_e2e.sci", src)
        .expect("generic structs & enums test should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    let res = jit.call_f64("run_generic_tests").unwrap();
    assert_eq!(res, 0.0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "generic structs & enums execution must have zero RC leaks"
    );
}

#[test]
fn generic_enum_trait_impl_bounded_fn_and_zero_leaks() {
    let src = r#"
enum Wrapper<Type> {
    Val(a: Type),
}

trait HasCode {
    fn must_have(self) -> int
}

impl<T> HasCode for Wrapper<T> {
    fn must_have(self) -> int = 12
}

fn call_trait<T: HasCode>(a: T) -> int = a.must_have()

fn run_test() -> int {
    let a = Wrapper.Val(1)
    let b = Wrapper.Val("hi")
    call_trait(a) + call_trait(b)
}
"#;

    let jit = compile_to_jit("generic_enum_trait_bound.sci", src)
        .expect("generic enum trait impl should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    assert_eq!(jit.call_i64("run_test").unwrap(), 24);
    assert_eq!(sciscript_stdlib::sciscript_rt::sci_live_objects(), 0);
}

#[test]
fn specialized_generic_trait_impl_dispatch_and_zero_leaks() {
    let src = r#"
enum A<Type> {
    Val(a: Type),
}

trait Code {
    fn code(self) -> int
}

impl Code for A<float> {
    fn code(self) -> int = 12
}

impl Code for A<int> {
    fn code(self) -> int = 99
}

fn get_code<T: Code>(x: T) -> int = x.code()

fn run_test() -> int {
    let af: A<float> = A.Val(1.5)
    let ai: A<int> = A.Val(1)
    get_code(af) * 100 + get_code(ai)
}
"#;

    let jit = compile_to_jit("specialized_generic_trait_impl.sci", src)
        .expect("specialized generic trait impls should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    assert_eq!(jit.call_i64("run_test").unwrap(), 1299);
    assert_eq!(sciscript_stdlib::sciscript_rt::sci_live_objects(), 0);
}

#[test]
fn traits_edge_cases_primitives_multi_trait_units_recursion_and_zero_leaks() {
    let src = r#"
trait Tag {
    fn tag(self) -> int
}

trait FromVal {
    fn from_val(v: float) -> Self
}

trait Decay {
    fn step(self) -> float
}

trait Mass {
    fn mass(self) -> float[kg]
}

trait Force {
    fn force(self, a: float[m/s^2]) -> float[N]
}

impl Tag for float { fn tag(self) -> int = 1 }
impl Tag for int { fn tag(self) -> int = 2 }
impl Tag for bool { fn tag(self) -> int = 3 }
impl Tag for str { fn tag(self) -> int = 4 }

struct Body { m: float[kg] }
impl Mass for Body { fn mass(self) -> float[kg] = self.m }
impl Force for Body { fn force(self, a: float[m/s^2]) -> float[N] = self.m * a }
impl FromVal for Body { fn from_val(v: float) -> Self = Body { m: v * 1.0 [kg] } }

struct Counter { v: float }
impl Decay for Counter { fn step(self) -> float = self.v * 0.5 }

fn get_tag<T: Tag>(x: T) -> int = x.tag()
fn build<T: FromVal>(v: float) -> T = T.from_val(v)
fn compute_force<T: Force>(x: T, a: float[m/s^2]) -> float[N] = x.force(a)

fn rec_decay<T: Decay>(x: T, n: int) -> float {
    if n <= 0 {
        return x.step()
    }
    x.step() + rec_decay(x, n - 1)
}

fn run_all() -> float {
    // All 4 primitives implementing a trait
    assert get_tag(1.5) == 1
    assert get_tag(42) == 2
    assert get_tag(true) == 3
    assert get_tag("hi") == 4

    // Static trait method with argument + multiple traits + physical units
    let b: Body = build(5.0)
    let f: float[N] = compute_force(b, 2.0 [m/s^2])
    assert abs((f / 1.0 [N]) - 10.0) < 1e-12

    // Recursive generic function with trait bound
    let c = Counter { v: 4.0 }
    assert abs(rec_decay(c, 3) - 8.0) < 1e-12

    0.0
}
"#;

    let jit = compile_to_jit("traits_edge_cases.sci", src)
        .expect("traits edge cases should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    assert_eq!(jit.call_f64("run_all").unwrap(), 0.0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "traits edge cases must have zero RC leaks"
    );
}

#[test]
fn generic_structs_and_enums_stress_nested_methods_vecs_copy_and_zero_leaks() {
    let src = r#"
struct Box<T> {
    val: T,
}

impl<T> Box<T> {
    fn get(self) -> T = self.val
    fn set(mut self, v: T) {
        self.val = v
    }
}

struct Tagged<T> {
    val: T,
    label: str = "default",
}

struct Pair<A, B> {
    first: A,
    second: B,
}

impl<A, B> Pair<A, B> {
    fn fst(self) -> A = self.first
    fn snd(self) -> B = self.second
}

enum MyOpt<T> {
    None,
    Some(val: T),
}

impl<T> MyOpt<T> {
    fn is_some(self) -> bool {
        match self {
            MyOpt.None => false,
            MyOpt.Some(_) => true,
        }
    }
    fn unwrap_or(self, fallback: T) -> T {
        match self {
            MyOpt.None => fallback,
            MyOpt.Some(v) => v,
        }
    }
}

fn run_stress() -> int {
    // 1. Deeply nested Box<Box<int>> and Box<Box<str>>
    let bbi: Box<Box<int>> = Box { val: Box { val: 77 } }
    assert bbi.val.val == 77
    assert bbi.get().get() == 77

    let bbs: Box<Box<str>> = Box { val: Box { val: "deep" } }
    assert bbs.get().get() == "deep"

    // 2. Generic struct with default field value
    let t1: Tagged<int> = Tagged { val: 5 }
    let t2: Tagged<str> = Tagged { val: "x", label: "custom" }
    assert t1.val == 5 && t1.label == "default"
    assert t2.val == "x" && t2.label == "custom"

    // 3. Multi-param Pair<A, B> methods
    let p: Pair<int, str> = Pair { first: 11, second: "eleven" }
    assert p.fst() == 11 && p.snd() == "eleven"

    // 4. Generic enum impl<T> methods on both scalar & RC payloads
    let o1: MyOpt<int> = MyOpt.None
    let o2: MyOpt<int> = MyOpt.Some(99)
    let o3: MyOpt<str> = MyOpt.None
    let o4: MyOpt<str> = MyOpt.Some("yes")
    assert !o1.is_some() && o2.is_some()
    assert o1.unwrap_or(10) == 10 && o2.unwrap_or(10) == 99
    assert !o3.is_some() && o4.is_some()
    assert o3.unwrap_or("no") == "no" && o4.unwrap_or("no") == "yes"

    // 5. Nested MyOpt<Pair<int, str>>
    let op: MyOpt<Pair<int, str>> = MyOpt.Some(Pair { first: 3, second: "three" })
    let unwrapped = op.unwrap_or(Pair { first: 0, second: "" })
    assert unwrapped.fst() == 3 && unwrapped.snd() == "three"

    // 6. Vec of generic structs and generic enums
    let boxes: Vec<Box<int>, ?> = [Box { val: 1 }, Box { val: 2 }, Box { val: 3 }]
    var sum_b = 0
    for b in boxes {
        sum_b = sum_b + b.get()
    }
    assert sum_b == 6

    let opts: Vec<MyOpt<int>, ?> = [MyOpt.Some(10), MyOpt.None, MyOpt.Some(20)]
    var sum_o = 0
    for o in opts {
        sum_o = sum_o + o.unwrap_or(5)
    }
    assert sum_o == 35

    // 7. Mutation + copy on RC-holding generic struct
    var bs: Box<str> = Box { val: "a" }
    let bs_copy = copy(bs)
    bs.set("b")
    assert bs.get() == "b" && bs_copy.get() == "a"

    0
}
"#;

    let jit = compile_to_jit("generic_stress_e2e.sci", src)
        .expect("generic stress test should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    assert_eq!(jit.call_i64("run_stress").unwrap(), 0);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "generic stress test must have zero RC leaks"
    );
}

#[test]
fn generic_struct_static_new_constructor_with_trait_bound_and_zero_leaks() {
    let src = r#"
trait Val {
    fn val(self) -> int
}

struct S { x: int }
impl Val for S {
    fn val(self) -> int = self.x
}

struct Named { label: str, n: int }
impl Val for Named {
    fn val(self) -> int = self.n
}

struct Box1<E: Val> {
    inner: E,
}

impl<E: Val> Box1<E> {
    fn new(inner: E) -> Self {
        let b: Box1<E> = Box1 { inner: inner }
        b
    }
    fn get(self) -> int = self.inner.val()
}

fn wrap_fn<E: Val>(inner: E) -> Box1<E> {
    Box1 { inner: inner }
}

fn run_test() -> int {
    let b1 = Box1.new(S { x: 42 })
    let b2 = Box1.new(Named { label: "hi", n: 8 })
    let b3 = wrap_fn(S { x: 5 })
    b1.get() + b2.get() + b3.get() + Box1.new(S { x: 1 }).get()
}
"#;

    let jit = compile_to_jit("generic_static_new.sci", src)
        .expect("generic static new constructor should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    assert_eq!(jit.call_i64("run_test").unwrap(), 56);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "generic static new constructor must have zero RC leaks"
    );
}

#[test]
fn nested_generic_trait_containers_static_new_enumerate_and_zero_leaks() {
    let src = r#"
pub trait T {
    fn flags(self) -> Vec<bool, ?>
}

pub enum B {
    Flex
    Rigid
}

impl T for B {
    fn flags(self) -> Vec<bool, ?> {
        match self {
            Flex => [true, true, true]
            Rigid => [false, false, false]
        }
    }
}

pub struct El<E: T> {
    pub properties: E
}

impl<E: T> El<E> {
    pub fn new(properties: E) -> Self {
        El { properties: properties }
    }
}

pub struct M<E: T> {
    pub elements: Vec<El<E>, ?>
}

impl<E: T> M<E> {
    pub fn new(elements: Vec<El<E>, ?>) -> Self {
        M { elements: elements }
    }
}

pub struct S<E: T> {
    pub items: Vec<E, ?>
    pub out: Vec<bool, ?>
}

impl<E: T> S<E> {
    pub fn new(m: M<E>) -> Self {
        var items: Vec<E, ?> = []
        for el in m.elements {
            items.push(el.properties)
        }
        var out: Vec<bool, ?> = []
        for (i, item) in enumerate(items) {
            let f = item.flags()
            assert f.len() == 3
            let _ = i
            out.extend(f)
        }
        S { items: items, out: out }
    }
}

fn run_repro() -> int {
    let m = M.new([El.new(B.Flex), El.new(B.Rigid)])
    let s = S.new(m)
    assert s.out.len() == 6
    assert s.out[0] && s.out[1] && s.out[2]
    assert !s.out[3] && !s.out[4] && !s.out[5]
    s.out.len()
}
"#;

    let jit = compile_to_jit("nested_generic_trait_containers.sci", src)
        .expect("nested generic trait containers repro should compile");
    sciscript_stdlib::sciscript_rt::reset_live_objects();
    assert_eq!(jit.call_i64("run_repro").unwrap(), 6);
    assert_eq!(
        sciscript_stdlib::sciscript_rt::sci_live_objects(),
        0,
        "nested generic trait containers must have zero RC leaks"
    );
}

#[test]
fn imported_package_type_errors_block_jit_and_dynamic_vec_if_runs() {
    let dir = std::env::temp_dir().join(format!(
        "sciscript_pkg_typecheck_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Direct & transitive broken imports must refuse to compile/run
    std::fs::write(
        dir.join("leaf_bad.sci"),
        "pub fn broken() -> int {\n    \"not an int\"\n}\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("mid.sci"),
        "use leaf_bad\npub fn forward() -> int {\n    leaf_bad.broken()\n}\n",
    )
    .unwrap();
    let bad_main_path = dir.join("bad_main.sci");
    let bad_main_src = "use mid\nfn run() -> int {\n    mid.forward()\n}\n";
    std::fs::write(&bad_main_path, bad_main_src).unwrap();

    let bad_res = check_source(bad_main_path.to_str().unwrap(), bad_main_src);
    assert!(
        bad_res.diags.has_errors(),
        "transitive imported package type error must fail check_source"
    );
    assert!(
        bad_res.mir.is_none(),
        "broken imported package must prevent MIR lowering"
    );
    let jit_err = compile_to_jit(bad_main_path.to_str().unwrap(), bad_main_src)
        .err()
        .expect("compile_to_jit must reject broken imported package");
    assert!(
        jit_err.contains("leaf_bad") && jit_err.contains("E0204"),
        "expected error mentioning `leaf_bad` and `E0204`, got: {jit_err}"
    );

    // 2. Valid imported package using `if / else` returning `Vec<float, ?>` compiles and runs
    std::fs::write(
        dir.join("good_util.sci"),
        r#"
pub fn linear_root(c: float, d: float) -> Vec<float, ?> {
    return if c == 0.0 { [] } else { [-d / c] }
}
"#,
    )
    .unwrap();
    let good_main_path = dir.join("good_main.sci");
    let good_main_src = r#"
use good_util

fn run() -> int {
    let empty = good_util.linear_root(0.0, 5.0)
    let one = good_util.linear_root(2.0, -6.0)
    assert empty.len() == 0
    assert one.len() == 1
    assert abs(one[0] - 3.0) < 1e-12
    one.len()
}
"#;
    std::fs::write(&good_main_path, good_main_src).unwrap();

    let jit = compile_to_jit(good_main_path.to_str().unwrap(), good_main_src)
        .expect("valid imported package with dynamic Vec if/else should compile");
    assert_eq!(jit.call_i64("run").unwrap(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}
