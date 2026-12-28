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
        "fn sq(x: float) -> float = x^2\nfn main() { print(\"d=${ad.deriv(sq, 5.0):.1f}\") }\n",
    )
    .unwrap();
    std::fs::write(&bad, "fn main() { let x = 1 + 2.0 }\n").unwrap();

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
