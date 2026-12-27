//! End-to-end SciScript compiler driver:
//! Source -> Lex -> Parse -> Type/Unit/Shape Check -> MIR + AD -> Cranelift JIT / Native AOT Binary.

use sciscript_codegen::{compile_jit, compile_object, CompiledJit};
use sciscript_diag::DiagBag;
use sciscript_mir::{lower_program, MirModule};
use sciscript_parser::parse;
use sciscript_span::{FileId, SourceMap};
use sciscript_ty::{check, CheckedProgram};
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct CheckResult {
    pub sources: SourceMap,
    pub file: FileId,
    pub checked: CheckedProgram,
    pub diags: DiagBag,
    pub mir: Option<MirModule>,
}

/// Parse, typecheck, unit-check, shape-check, and (if clean) lower to MIR.
pub fn check_source(name: &str, src: &str) -> CheckResult {
    let mut sources = SourceMap::new();
    let file = sources.add_file(name, src);
    let (prog, mut diags) = parse(file, src);
    let (checked, ty_diags) = check(&prog);
    diags.extend(ty_diags);
    let mir = if !diags.has_errors() {
        Some(lower_program(&prog, &checked))
    } else {
        None
    };
    CheckResult {
        sources,
        file,
        checked,
        diags,
        mir,
    }
}

/// Compile a `.sci` source string to in-memory native machine code (Cranelift JIT).
pub fn compile_to_jit(name: &str, src: &str) -> Result<CompiledJit, String> {
    let res = check_source(name, src);
    if res.diags.has_errors() {
        return Err(res.diags.render_all(&res.sources));
    }
    let mir = res.mir.expect("clean check must produce MIR");
    compile_jit(&mir)
}

/// Compile and execute a `.sci` source string natively via Cranelift JIT.
pub fn run_source(name: &str, src: &str) -> Result<(), String> {
    let jit = compile_to_jit(name, src)?;
    jit.run_main()
}

/// Compile a `.sci` file to a standalone native executable binary by emitting a `.o`
/// with Cranelift and linking against `libsciscript_rt.a` via `cc`.
pub fn build_native_executable(
    src_name: &str,
    src: &str,
    out_bin: &Path,
    rt_lib_path: &Path,
) -> Result<PathBuf, String> {
    let res = check_source(src_name, src);
    if res.diags.has_errors() {
        return Err(res.diags.render_all(&res.sources));
    }
    let mir = res.mir.expect("clean check must produce MIR");
    let obj_bytes = compile_object(&mir)?;

    let obj_path = out_bin.with_extension("o");
    std::fs::write(&obj_path, &obj_bytes)
        .map_err(|e| format!("failed to write object file {}: {e}", obj_path.display()))?;

    let mut cmd = Command::new("cc");
    cmd.arg(&obj_path).arg(rt_lib_path).arg("-lm");
    #[cfg(target_os = "macos")]
    cmd.args([
        "-Wl,-dead_strip",
        "-framework",
        "CoreFoundation",
        "-framework",
        "Foundation",
        "-framework",
        "AppKit",
        "-framework",
        "CoreGraphics",
        "-framework",
        "QuartzCore",
        "-framework",
        "Carbon",
        "-framework",
        "UniformTypeIdentifiers",
    ]);
    let status = cmd
        .arg("-o")
        .arg(out_bin)
        .status()
        .map_err(|e| format!("failed to invoke system linker `cc`: {e}"))?;

    let _ = std::fs::remove_file(&obj_path);

    if !status.success() {
        return Err(format!("linker exited with status {status}"));
    }
    Ok(out_bin.to_path_buf())
}
