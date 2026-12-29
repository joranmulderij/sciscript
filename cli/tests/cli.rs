//! End-to-end integration tests for the `sciscript` CLI binary (`check`, `run`, `test`, `build`, `repl`, `lsp`, `__plot-viewer`).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn cli_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_sciscript"))
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn ensure_rt_lib() -> PathBuf {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let root = workspace_root();
    ONCE.call_once(|| {
        let st = Command::new("cargo")
            .args(["build", "--offline", "-p", "sciscript-stdlib"])
            .current_dir(&root)
            .status()
            .expect("cargo build sciscript-stdlib");
        assert!(st.success(), "failed to build sciscript-stdlib archive");
    });
    root.join("target/debug/libsciscript_stdlib.a")
}

#[test]
fn cli_check_valid_invalid_and_missing_file() {
    let dir = std::env::temp_dir().join(format!("sciscript_cli_check_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let good = dir.join("good.sci");
    let bad = dir.join("bad.sci");
    let missing = dir.join("does_not_exist.sci");
    std::fs::write(&good, "fn main() { let v = 10.0 [m] / 2.0 [s]\n print(v) }\n").unwrap();
    std::fs::write(&bad, "fn main() { let x = 1.0 [m] + 2.0 [s] }\n").unwrap();

    let ok_out = Command::new(cli_bin()).args(["check"]).arg(&good).output().unwrap();
    assert!(ok_out.status.success());
    assert!(String::from_utf8_lossy(&ok_out.stdout).contains("OK:"));

    let bad_out = Command::new(cli_bin()).args(["check"]).arg(&bad).output().unwrap();
    assert!(!bad_out.status.success());
    assert!(String::from_utf8_lossy(&bad_out.stderr).contains("E0201"));

    let miss_out = Command::new(cli_bin()).args(["check"]).arg(&missing).output().unwrap();
    assert!(!miss_out.status.success());
    assert!(String::from_utf8_lossy(&miss_out.stderr).contains("failed to read"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_run_valid_and_error_scripts() {
    let dir = std::env::temp_dir().join(format!("sciscript_cli_run_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let good = dir.join("hello.sci");
    let bad = dir.join("err.sci");
    std::fs::write(
        &good,
        "use std.ad\nfn sq(x: float) -> float = x^2\nfn main() { print(\"d=${ad.deriv(sq, 5.0):.1f}\") }\n",
    )
    .unwrap();
    std::fs::write(&bad, "fn main() { let x = 1 + \"bad\" }\n").unwrap();

    let out = Command::new(cli_bin()).args(["run"]).arg(&good).output().unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "d=10.0");

    let err_out = Command::new(cli_bin()).args(["run"]).arg(&bad).output().unwrap();
    assert!(!err_out.status.success());
    assert!(!String::from_utf8_lossy(&err_out.stderr).trim().is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_test_subcommand_passing_and_failing_suites() {
    let dir = std::env::temp_dir().join(format!("sciscript_cli_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let pass_file = dir.join("pass.sci");
    std::fs::write(
        &pass_file,
        r#"
@test
fn t1() { assert 1 + 1 == 2 }
@test
fn t2() { assert abs(sin(0.0)) < 1e-12 }
"#,
    )
    .unwrap();

    let pass_out = Command::new(cli_bin()).args(["test"]).arg(&pass_file).output().unwrap();
    assert!(pass_out.status.success());
    let stdout = String::from_utf8_lossy(&pass_out.stdout);
    assert!(stdout.contains("PASS  t1"));
    assert!(stdout.contains("PASS  t2"));
    assert!(stdout.contains("2 passed, 0 failed"));

    let fail_file = dir.join("fail.sci");
    std::fs::write(
        &fail_file,
        r#"
@test
fn ok_test() { assert true }
@test
fn bad_test() { assert 1 == 2, "broken math" }
"#,
    )
    .unwrap();

    let fail_out = Command::new(cli_bin()).args(["test"]).arg(&fail_file).output().unwrap();
    assert!(!fail_out.status.success());
    let fstdout = String::from_utf8_lossy(&fail_out.stdout);
    assert!(fstdout.contains("PASS  ok_test"), "got: {fstdout}");
    assert!(fstdout.contains("FAIL  bad_test"), "got: {fstdout}");
    assert!(fstdout.contains("broken math"), "got: {fstdout}");
    assert!(fstdout.contains("1 passed, 1 failed"), "got: {fstdout}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_build_produces_working_native_binary_and_errors_on_missing_runtime() {
    let dir = std::env::temp_dir().join(format!("sciscript_cli_build_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let src = dir.join("prog.sci");
    let out_bin = dir.join("prog_native");
    std::fs::write(
        &src,
        "fn main() { let v = 72.0 [km] / 2.0 [h]\n print(\"${v in [m/s]:.1f}\") }\n",
    )
    .unwrap();

    // Missing runtime archive reports clean error
    let bad_rt = Command::new(cli_bin())
        .args(["build"])
        .arg(&src)
        .args(["--runtime", "/tmp/definitely_missing_sciscript_rt.a"])
        .output()
        .unwrap();
    assert!(!bad_rt.status.success());
    assert!(String::from_utf8_lossy(&bad_rt.stderr).contains("could not locate"));

    // Valid native build & execution
    let rt = ensure_rt_lib();
    let build_out = Command::new(cli_bin())
        .args(["build"])
        .arg(&src)
        .arg("-o")
        .arg(&out_bin)
        .arg("--runtime")
        .arg(&rt)
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "build stderr: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    assert!(String::from_utf8_lossy(&build_out.stdout).contains("Compiled native binary"));

    let run_out = Command::new(&out_bin).output().unwrap();
    assert!(run_out.status.success());
    assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "10.0");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_repl_evaluates_bindings_type_command_and_recovers_from_errors() {
    let mut child = Command::new(cli_bin())
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sciscript repl");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "let d = 50.0 [m]").unwrap();
        writeln!(stdin, "let t = 2.0 [s]").unwrap();
        writeln!(stdin, ":type d / t").unwrap();
        writeln!(stdin, "let bad = 1.0 [m] + 2.0 [s]").unwrap();
        writeln!(stdin, "(d / t) in [m/s]").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stdout.contains("float[m/s]"), "expected :type output in {stdout}");
    assert!(stdout.contains("25"), "expected evaluated speed in {stdout}");
    assert!(stderr.contains("E0201"), "expected unit error in {stderr}");
}

#[test]
fn cli_lsp_subcommand_speaks_json_rpc_over_stdio() {
    let mut child = Command::new(cli_bin())
        .arg("lsp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sciscript lsp");

    let send = |w: &mut dyn Write, body: &str| {
        write!(w, "Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    };
    {
        let stdin = child.stdin.as_mut().unwrap();
        send(stdin, r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#);
        send(stdin, r#"{"jsonrpc":"2.0","id":2,"method":"shutdown"}"#);
        send(stdin, r#"{"jsonrpc":"2.0","method":"exit"}"#);
        stdin.flush().unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Content-Length:"));
    assert!(stdout.contains("\"sciscript-lsp\""));
    assert!(stdout.contains("\"id\":2"));
}

#[test]
fn cli_plot_viewer_rejects_invalid_json_cleanly() {
    let mut child = Command::new(cli_bin())
        .arg("__plot-viewer")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn __plot-viewer");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "{{not valid json").unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid figure JSON"));
}

#[test]
fn cli_error_handling_auto_runtime_detection_and_repl_eof() {
    let dir = std::env::temp_dir().join(format!("sciscript_cli_edges_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let missing = dir.join("nope.sci");
    let invalid = dir.join("bad.sci");
    let valid = dir.join("ok.sci");
    let auto_out = dir.join("ok_auto_bin");
    std::fs::write(&invalid, "fn main() { let x = 1.0 [m] + 2.0 [s] }\n").unwrap();
    std::fs::write(&valid, "fn main() { print(123) }\n").unwrap();

    // Missing file errors on run, build, test
    for sub in ["run", "build", "test"] {
        let out = Command::new(cli_bin()).arg(sub).arg(&missing).output().unwrap();
        assert!(!out.status.success(), "{sub} on missing file must fail");
        assert!(String::from_utf8_lossy(&out.stderr).contains("failed to read"));
    }

    // Compile error on build & test
    let rt = ensure_rt_lib();
    let bad_build = Command::new(cli_bin())
        .args(["build"])
        .arg(&invalid)
        .args(["-o"])
        .arg(&auto_out)
        .args(["--runtime"])
        .arg(&rt)
        .output()
        .unwrap();
    assert!(!bad_build.status.success());
    assert!(String::from_utf8_lossy(&bad_build.stderr).contains("E0201"));

    let bad_test = Command::new(cli_bin()).args(["test"]).arg(&invalid).output().unwrap();
    assert!(!bad_test.status.success());
    assert!(String::from_utf8_lossy(&bad_test.stderr).contains("E0201"));

    // Auto-detect runtime archive (no --runtime flag) when invoked from workspace root
    let auto_build = Command::new(cli_bin())
        .current_dir(workspace_root())
        .args(["build"])
        .arg(&valid)
        .arg("-o")
        .arg(&auto_out)
        .output()
        .unwrap();
    assert!(
        auto_build.status.success(),
        "auto-detected runtime build failed: {}",
        String::from_utf8_lossy(&auto_build.stderr)
    );
    let run_auto = Command::new(&auto_out).output().unwrap();
    assert!(run_auto.status.success());
    assert_eq!(String::from_utf8_lossy(&run_auto.stdout).trim(), "123");

    // REPL handles blank lines, invalid :type, invalid expression, and clean EOF without :quit
    let mut repl = Command::new(cli_bin())
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = repl.stdin.as_mut().unwrap();
        writeln!(stdin).unwrap();
        writeln!(stdin, ":type unknown_ident").unwrap();
        writeln!(stdin, "unknown_ident + 1").unwrap();
    }
    let repl_out = repl.wait_with_output().unwrap();
    assert!(repl_out.status.success());
    let rerr = String::from_utf8_lossy(&repl_out.stderr);
    assert!(rerr.contains("E0202"), "expected undefined ident error in REPL stderr: {rerr}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_custom_pure_sciscript_package_example_thermo() {
    let root = workspace_root();
    let pkg = root.join("examples/packages/thermo/thermo.sci");
    let demo = root.join("examples/packages/thermo/demo.sci");
    let tests = root.join("examples/packages/thermo/thermo_test.sci");
    let dir = std::env::temp_dir().join(format!("sciscript_cli_thermo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let out_bin = dir.join("thermo_demo");

    // 1. Static check (no `--pkg` flag needed: `thermo.sci` auto-discovered next to `demo.sci`)
    let chk = Command::new(cli_bin())
        .args(["check"])
        .arg(&demo)
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "check stderr: {}",
        String::from_utf8_lossy(&chk.stderr)
    );

    // 1b. Inline `@test` unit tests inside `thermo.sci`
    let inline_test = Command::new(cli_bin())
        .args(["test"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        inline_test.status.success(),
        "thermo inline test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&inline_test.stdout),
        String::from_utf8_lossy(&inline_test.stderr)
    );
    assert!(String::from_utf8_lossy(&inline_test.stdout).contains("2 passed, 0 failed"));

    // 1c. Public API `@test` suite in `thermo_test.sci` (auto-discovers `thermo.sci`)
    let api_test = Command::new(cli_bin())
        .args(["test"])
        .arg(&tests)
        .output()
        .unwrap();
    assert!(
        api_test.status.success(),
        "thermo API test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&api_test.stdout),
        String::from_utf8_lossy(&api_test.stderr)
    );
    assert!(String::from_utf8_lossy(&api_test.stdout).contains("5 passed, 0 failed"));

    // 2. JIT run (auto-discovers `thermo.sci` without `--pkg`)
    let run = Command::new(cli_bin())
        .args(["run"])
        .arg(&demo)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "run stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run_stdout.contains("Sea-level density:    1.2250 kg/m^3"), "{run_stdout}");
    assert!(run_stdout.contains("Cruise Mach number:   0.7347"), "{run_stdout}");

    // 3. AOT native build + execute (auto-discovers `thermo.sci` without `--pkg`)
    let rt = ensure_rt_lib();
    let bld = Command::new(cli_bin())
        .args(["build"])
        .arg(&demo)
        .args(["-o"])
        .arg(&out_bin)
        .args(["--runtime"])
        .arg(&rt)
        .output()
        .unwrap();
    assert!(
        bld.status.success(),
        "build stderr: {}",
        String::from_utf8_lossy(&bld.stderr)
    );

    let bin_run = Command::new(&out_bin).output().unwrap();
    assert!(bin_run.status.success());
    assert_eq!(String::from_utf8_lossy(&bin_run.stdout), run_stdout);

    // 4. Explicit `--pkg alias=path` override still works for scripts located elsewhere
    let alias_script = dir.join("alias_demo.sci");
    std::fs::write(
        &alias_script,
        "use my.aero\nfn main() { print(\"${aero.speed_of_sound(aero.STD_TEMP) in [m/s]:.1f}\") }\n",
    )
    .unwrap();
    let alias_run = Command::new(cli_bin())
        .args(["run", "--pkg", &format!("my.aero={}", pkg.display())])
        .arg(&alias_script)
        .output()
        .unwrap();
    assert!(
        alias_run.status.success(),
        "alias run stderr: {}",
        String::from_utf8_lossy(&alias_run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&alias_run.stdout).trim(), "340.3");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_custom_rust_native_package_example_kalman() {
    let root = workspace_root();
    let kalman_dir = root.join("examples/packages/kalman");
    let manifest = kalman_dir.join("Cargo.toml");
    let pkg = kalman_dir.join("kalman.sci");
    let demo = kalman_dir.join("demo.sci");
    let tests = kalman_dir.join("kalman_test.sci");

    let dir = std::env::temp_dir().join(format!("sciscript_cli_kalman_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target_dir = dir.join("target");
    let out_bin = dir.join("kalman_demo");

    // 1a. Run the Rust unit & C-ABI test suite inside `kalman-native`
    let cargo_test = Command::new("cargo")
        .args(["test", "--offline", "--manifest-path"])
        .arg(&manifest)
        .args(["--target-dir"])
        .arg(&target_dir)
        .output()
        .expect("cargo test kalman-native");
    assert!(
        cargo_test.status.success(),
        "kalman-native rust tests failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&cargo_test.stdout),
        String::from_utf8_lossy(&cargo_test.stderr)
    );

    // 1b. Compile the custom Rust package crate to both `.a` (staticlib) and `.dylib`/`.so` (cdylib)
    let cargo_st = Command::new("cargo")
        .args(["build", "--offline", "--manifest-path"])
        .arg(&manifest)
        .args(["--target-dir"])
        .arg(&target_dir)
        .output()
        .expect("cargo build kalman-native");
    assert!(
        cargo_st.status.success(),
        "kalman-native build failed:\n{}",
        String::from_utf8_lossy(&cargo_st.stderr)
    );

    let static_lib = target_dir.join("debug/libkalman_native.a");
    #[cfg(target_os = "macos")]
    let shared_lib = target_dir.join("debug/libkalman_native.dylib");
    #[cfg(not(target_os = "macos"))]
    let shared_lib = target_dir.join("debug/libkalman_native.so");
    assert!(static_lib.exists(), "missing staticlib: {}", static_lib.display());
    assert!(shared_lib.exists(), "missing cdylib: {}", shared_lib.display());

    // 2. Static check (no `--pkg` flag needed: `kalman.sci` auto-discovered next to `demo.sci`)
    let chk = Command::new(cli_bin())
        .args(["check"])
        .arg(&demo)
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "check stderr: {}",
        String::from_utf8_lossy(&chk.stderr)
    );

    // 2b. Inline `@test` unit tests inside `kalman.sci`
    let inline_test = Command::new(cli_bin())
        .args(["test", "--lib"])
        .arg(&shared_lib)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        inline_test.status.success(),
        "kalman inline test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&inline_test.stdout),
        String::from_utf8_lossy(&inline_test.stderr)
    );
    assert!(String::from_utf8_lossy(&inline_test.stdout).contains("2 passed, 0 failed"));

    // 2c. Public API `@test` suite in `kalman_test.sci` (auto-discovers `kalman.sci`)
    let api_test = Command::new(cli_bin())
        .args(["test", "--lib"])
        .arg(&shared_lib)
        .arg(&tests)
        .output()
        .unwrap();
    assert!(
        api_test.status.success(),
        "kalman API test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&api_test.stdout),
        String::from_utf8_lossy(&api_test.stderr)
    );
    assert!(String::from_utf8_lossy(&api_test.stdout).contains("5 passed, 0 failed"));

    // 3. Passing a static archive `.a` to JIT `run` reports a clear diagnostic
    let bad_jit = Command::new(cli_bin())
        .args(["run", "--lib"])
        .arg(&static_lib)
        .arg(&demo)
        .output()
        .unwrap();
    assert!(!bad_jit.status.success());
    assert!(String::from_utf8_lossy(&bad_jit.stderr).contains("cannot be loaded directly into the JIT"));

    // 4. JIT run linking the compiled Rust shared library dynamically (auto-discovers `kalman.sci`)
    let run = Command::new(cli_bin())
        .args(["run", "--lib"])
        .arg(&shared_lib)
        .arg(&demo)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "JIT run stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run_stdout.contains("Updates applied:    60"), "{run_stdout}");
    assert!(run_stdout.contains("Estimated position:"), "{run_stdout}");
    assert!(run_stdout.contains("Estimated velocity:"), "{run_stdout}");

    // 5. AOT native build statically linking `libkalman_native.a` + standalone execution
    let rt = ensure_rt_lib();
    let bld = Command::new(cli_bin())
        .args(["build", "--lib"])
        .arg(&static_lib)
        .arg(&demo)
        .args(["-o"])
        .arg(&out_bin)
        .args(["--runtime"])
        .arg(&rt)
        .output()
        .unwrap();
    assert!(
        bld.status.success(),
        "AOT build stderr: {}",
        String::from_utf8_lossy(&bld.stderr)
    );

    let bin_run = Command::new(&out_bin).output().unwrap();
    assert!(bin_run.status.success());
    assert_eq!(String::from_utf8_lossy(&bin_run.stdout), run_stdout);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_kalman_zero_flags_auto_builds_and_links_native_crate() {
    let root = workspace_root();
    let src_kalman = root.join("examples/packages/kalman");
    let dir = std::env::temp_dir().join(format!(
        "sciscript_cli_kalman_zero_flags_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src")).unwrap();

    // Copy kalman package into a clean temp dir with NO pre-built `target/` directory
    for rel in [
        "Cargo.toml",
        "Cargo.lock",
        "src/lib.rs",
        "kalman.sci",
        "demo.sci",
        "kalman_test.sci",
    ] {
        std::fs::copy(src_kalman.join(rel), dir.join(rel)).unwrap();
    }

    let demo = dir.join("demo.sci");
    let pkg = dir.join("kalman.sci");
    let tests = dir.join("kalman_test.sci");
    let out_bin = dir.join("kalman_auto_bin");

    // 1. `sciscript run demo.sci` with NO `--pkg` and NO `--lib` auto-builds & links the Rust cdylib
    let run = Command::new(cli_bin()).args(["run"]).arg(&demo).output().unwrap();
    assert!(
        run.status.success(),
        "zero-flag run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run_stdout.contains("Updates applied:    60"), "{run_stdout}");

    // 2. `sciscript test` on both `kalman.sci` and `kalman_test.sci` works with zero flags
    let t_inline = Command::new(cli_bin()).args(["test"]).arg(&pkg).output().unwrap();
    assert!(
        t_inline.status.success(),
        "zero-flag inline test stderr: {}",
        String::from_utf8_lossy(&t_inline.stderr)
    );
    assert!(String::from_utf8_lossy(&t_inline.stdout).contains("2 passed, 0 failed"));

    let t_api = Command::new(cli_bin()).args(["test"]).arg(&tests).output().unwrap();
    assert!(
        t_api.status.success(),
        "zero-flag API test stderr: {}",
        String::from_utf8_lossy(&t_api.stderr)
    );
    assert!(String::from_utf8_lossy(&t_api.stdout).contains("5 passed, 0 failed"));

    // 3. `sciscript build demo.sci` with NO `--pkg` and NO `--lib` auto-links `libkalman_native.a`
    let rt = ensure_rt_lib();
    let bld = Command::new(cli_bin())
        .args(["build"])
        .arg(&demo)
        .args(["-o"])
        .arg(&out_bin)
        .args(["--runtime"])
        .arg(&rt)
        .output()
        .unwrap();
    assert!(
        bld.status.success(),
        "zero-flag build stderr: {}",
        String::from_utf8_lossy(&bld.stderr)
    );
    let bin_run = Command::new(&out_bin).output().unwrap();
    assert!(bin_run.status.success());
    assert_eq!(String::from_utf8_lossy(&bin_run.stdout), run_stdout);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_unresolved_extern_symbol_errors_cleanly_without_panicking() {
    let dir = std::env::temp_dir().join(format!(
        "sciscript_cli_missing_sym_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let script = dir.join("missing_sym.sci");
    std::fs::write(
        &script,
        r#"
extern "C" fn definitely_missing_native_sym(x: float) -> float

fn main() {
    print(definitely_missing_native_sym(1.0))
}
"#,
    )
    .unwrap();

    let out = Command::new(cli_bin()).args(["run"]).arg(&script).output().unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("definitely_missing_native_sym"),
        "expected missing symbol name in stderr: {stderr}"
    );
    assert!(
        !stderr.contains("panicked"),
        "CLI must return clean error, not panic: {stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_minimal_rust_counter_package_example() {
    let root = workspace_root();
    let src_counter = root.join("examples/packages/counter");
    let dir = std::env::temp_dir().join(format!("sciscript_cli_counter_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src")).unwrap();

    for rel in ["Cargo.toml", "src/lib.rs", "counter.sci", "demo.sci"] {
        std::fs::copy(src_counter.join(rel), dir.join(rel)).unwrap();
    }

    let cargo_test = Command::new("cargo")
        .args(["test", "--offline", "--manifest-path"])
        .arg(dir.join("Cargo.toml"))
        .output()
        .unwrap();
    assert!(
        cargo_test.status.success(),
        "counter rust test stderr: {}",
        String::from_utf8_lossy(&cargo_test.stderr)
    );

    let run = Command::new(cli_bin())
        .args(["run"])
        .arg(dir.join("demo.sci"))
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "counter run stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(stdout.contains("Start: 10"), "{stdout}");
    assert!(stdout.contains("After +1, +5: 16"), "{stdout}");
    assert!(stdout.contains("After reset: 0"), "{stdout}");

    let test = Command::new(cli_bin())
        .args(["test"])
        .arg(dir.join("counter.sci"))
        .output()
        .unwrap();
    assert!(
        test.status.success(),
        "counter test stderr: {}",
        String::from_utf8_lossy(&test.stderr)
    );
    assert!(String::from_utf8_lossy(&test.stdout).contains("1 passed, 0 failed"));

    // Selective type import: `use counter.Counter` -> `Counter.new(start: 3)`
    let bare_script = dir.join("bare_counter.sci");
    std::fs::write(
        &bare_script,
        "use counter.Counter\nfn main() {\n    let c: Counter = Counter.new(start: 3)\n    assert c.increment(by: 4) == 7\n}\n",
    )
    .unwrap();
    let bare_run = Command::new(cli_bin())
        .args(["run"])
        .arg(&bare_script)
        .output()
        .unwrap();
    assert!(
        bare_run.status.success(),
        "bare Counter.new stderr: {}",
        String::from_utf8_lossy(&bare_run.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}
