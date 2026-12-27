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
    // Locate libsciscript_rt.a in target/debug if built, or skip gracefully if not yet built as staticlib
    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let rt_lib = workspace_root.join("target/debug/libsciscript_rt.a");
    if !rt_lib.exists() {
        // Build staticlib on demand so the AOT native linking test always runs!
        let st = Command::new("cargo")
            .args(["build", "--offline", "-p", "sciscript-rt"])
            .current_dir(workspace_root)
            .status()
            .expect("cargo build sciscript-rt");
        assert!(st.success());
    }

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
    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let rt_lib = workspace_root.join("target/debug/libsciscript_rt.a");
    if !rt_lib.exists() {
        let st = Command::new("cargo")
            .args(["build", "--offline", "-p", "sciscript-rt"])
            .current_dir(workspace_root)
            .status()
            .expect("cargo build sciscript-rt");
        assert!(st.success());
    }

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
    // Typecheck rejects arguments passed to `fig.show(...)`
    let bad = check_source(
        "bad_show.sci",
        "use std.plot\nfn main() { let fig = plot.figure()\n fig.show(123) }",
    );
    assert!(bad.diags.has_errors());

    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let rt_lib = workspace_root.join("target/debug/libsciscript_rt.a");
    if !rt_lib.exists() {
        let st = Command::new("cargo")
            .args(["build", "--offline", "-p", "sciscript-rt"])
            .current_dir(workspace_root)
            .status()
            .expect("cargo build sciscript-rt");
        assert!(st.success());
    }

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
                "#!/bin/sh\nprintf '%s' \"$1\" > \"{}\"\ncat > \"{}\"\n",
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
