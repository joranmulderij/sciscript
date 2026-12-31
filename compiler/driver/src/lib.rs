//! End-to-end SciScript compiler driver:
//! Source -> Lex -> Parse -> Type/Unit/Shape Check -> MIR + AD -> Cranelift JIT / Native AOT Binary.

pub mod packages;

pub use packages::{
    discover_packages_for_program, load_package_file, load_package_spec, parse_package_source,
    source_name_to_path, stdlib_packages, DiscoveredPackages,
};
pub use sciscript_ast::PackageSource;

use sciscript_codegen::{compile_jit_with_symbols, compile_object, CompiledJit};
use sciscript_diag::{DiagBag, Diagnostic};
use sciscript_mir::{lower_program_with_packages_checked, MirInst, MirModule};
use sciscript_parser::parse;
use sciscript_span::{FileId, SourceMap};
use sciscript_ty::{check_with_packages, CheckedProgram};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct CheckResult {
    pub sources: SourceMap,
    pub file: FileId,
    pub checked: CheckedProgram,
    pub diags: DiagBag,
    pub mir: Option<MirModule>,
    pub package_dirs: Vec<PathBuf>,
    pub package_files: Vec<PathBuf>,
}

/// Parse, typecheck, unit-check, shape-check, and (if clean) lower to MIR using the default stdlib
/// packages plus any local `.sci` packages auto-discovered from `use` statements relative to `name`.
pub fn check_source(name: &str, src: &str) -> CheckResult {
    check_source_with_packages(name, src, stdlib_packages())
}

/// Parse, typecheck, unit-check, shape-check, and (if clean) lower to MIR with custom packages
/// plus any local `.sci` packages auto-discovered from `use` statements relative to `name`.
pub fn check_source_with_packages(
    name: &str,
    src: &str,
    pkgs: &[PackageSource],
) -> CheckResult {
    check_source_with_packages_and_resolver(name, src, pkgs, &[], |_| None)
}

/// Parse, typecheck, unit-check, shape-check, and (if clean) lower to MIR with custom packages,
/// additional package search roots, and an optional in-memory file resolver (used by the LSP).
pub fn check_source_with_packages_and_resolver<F>(
    name: &str,
    src: &str,
    pkgs: &[PackageSource],
    search_roots: &[PathBuf],
    read_override: F,
) -> CheckResult
where
    F: Fn(&Path) -> Option<String>,
{
    let mut sources = SourceMap::new();
    let file = sources.add_file(name, src);
    let (prog, mut diags) = parse(file, src);
    let source_path = source_name_to_path(name);
    let discovered = discover_packages_for_program(
        &prog,
        source_path.as_deref(),
        search_roots,
        pkgs,
        read_override,
    );
    let mut discovered_err_spans = Vec::with_capacity(discovered.errors.len());
    for (span, msg) in discovered.errors {
        discovered_err_spans.push(span);
        diags.push(
            Diagnostic::error(msg)
                .with_code("E0215")
                .with_label(span, "failed to load imported package"),
        );
    }
    let (checked, ty_diags) = check_with_packages(&prog, &discovered.packages);
    for d in ty_diags.items() {
        // Avoid duplicating an E0215 "unknown module" when package discovery already
        // reported a parse/IO error on the exact same `use` statement.
        if d.code == Some("E0215") {
            if let Some(lbl) = d.labels.first() {
                if discovered_err_spans
                    .iter()
                    .any(|s| s.start <= lbl.span.start && lbl.span.end <= s.end)
                {
                    continue;
                }
            }
        }
        diags.push(d.clone());
    }
    let mir = if !diags.has_errors() {
        let (mir_mod, mir_diags) =
            lower_program_with_packages_checked(&prog, &checked, &discovered.packages);
        diags.extend(mir_diags);
        if diags.has_errors() {
            None
        } else {
            Some(mir_mod)
        }
    } else {
        None
    };
    CheckResult {
        sources,
        file,
        checked,
        diags,
        mir,
        package_dirs: discovered.package_dirs,
        package_files: discovered.package_files,
    }
}

/// Compile a `.sci` source string to in-memory native machine code (Cranelift JIT).
pub fn compile_to_jit(name: &str, src: &str) -> Result<CompiledJit, String> {
    compile_to_jit_with_packages(name, src, stdlib_packages())
}

/// Compile a `.sci` source string to in-memory native machine code with custom packages.
pub fn compile_to_jit_with_packages(
    name: &str,
    src: &str,
    pkgs: &[PackageSource],
) -> Result<CompiledJit, String> {
    compile_to_jit_with_packages_and_libs(name, src, pkgs, &[])
}

/// Compile a `.sci` source string to in-memory native machine code with custom packages
/// and optional compiled native shared libraries (`.dylib` / `.so`) whose C-ABI symbols
/// are resolved dynamically for `extern "C" fn` / `@get` / `@index_get` declarations.
pub fn compile_to_jit_with_packages_and_libs(
    name: &str,
    src: &str,
    pkgs: &[PackageSource],
    native_libs: &[PathBuf],
) -> Result<CompiledJit, String> {
    let res = check_source_with_packages(name, src, pkgs);
    if res.diags.has_errors() {
        return Err(res.diags.render_all(&res.sources));
    }
    let mir = res.mir.expect("clean check must produce MIR");
    let stdlib_syms = sciscript_stdlib::jit_symbols();
    let dyn_syms = load_dynamic_lib_symbols(native_libs, &res.package_dirs, &mir)?;
    let mut all_syms: Vec<(&str, *const u8)> =
        Vec::with_capacity(stdlib_syms.len() + dyn_syms.len());
    for &(sym, ptr) in &stdlib_syms {
        all_syms.push((sym, ptr));
    }
    for (sym, ptr) in &dyn_syms {
        all_syms.push((sym.as_str(), *ptr));
    }
    compile_jit_with_symbols(&mir, &all_syms)
}

/// Compile and execute a `.sci` source string natively via Cranelift JIT.
pub fn run_source(name: &str, src: &str) -> Result<(), String> {
    run_source_with_packages(name, src, stdlib_packages())
}

/// Compile and execute a `.sci` source string natively via Cranelift JIT with custom packages.
pub fn run_source_with_packages(
    name: &str,
    src: &str,
    pkgs: &[PackageSource],
) -> Result<(), String> {
    run_source_with_packages_and_libs(name, src, pkgs, &[])
}

/// Compile and execute a `.sci` source string natively via Cranelift JIT with custom packages
/// and optional native shared libraries (`.dylib` / `.so`).
pub fn run_source_with_packages_and_libs(
    name: &str,
    src: &str,
    pkgs: &[PackageSource],
    native_libs: &[PathBuf],
) -> Result<(), String> {
    let jit = compile_to_jit_with_packages_and_libs(name, src, pkgs, native_libs)?;
    jit.run_main()
}

/// Compile a `.sci` file to a standalone native executable binary by emitting a `.o`
/// with Cranelift and linking against `libsciscript_stdlib.a` via `cc`.
pub fn build_native_executable(
    src_name: &str,
    src: &str,
    out_bin: &Path,
    rt_lib_path: &Path,
) -> Result<PathBuf, String> {
    build_native_executable_with_packages(src_name, src, out_bin, rt_lib_path, stdlib_packages())
}

/// Compile a `.sci` file to a standalone native executable binary with custom packages.
pub fn build_native_executable_with_packages(
    src_name: &str,
    src: &str,
    out_bin: &Path,
    rt_lib_path: &Path,
    pkgs: &[PackageSource],
) -> Result<PathBuf, String> {
    build_native_executable_with_packages_and_libs(
        src_name,
        src,
        out_bin,
        rt_lib_path,
        pkgs,
        &[],
    )
}

/// Compile a `.sci` file to a standalone native executable binary with custom packages
/// and optional extra native libraries (`.a` static archives or `.dylib` / `.so` shared libraries).
pub fn build_native_executable_with_packages_and_libs(
    src_name: &str,
    src: &str,
    out_bin: &Path,
    rt_lib_path: &Path,
    pkgs: &[PackageSource],
    native_libs: &[PathBuf],
) -> Result<PathBuf, String> {
    for lib in native_libs {
        if !lib.exists() {
            return Err(format!("native library `{}` does not exist", lib.display()));
        }
    }

    let res = check_source_with_packages(src_name, src, pkgs);
    if res.diags.has_errors() {
        return Err(res.diags.render_all(&res.sources));
    }
    let mir = res.mir.expect("clean check must produce MIR");
    let needed = collect_external_mir_symbols(&mir);
    let mut link_libs = native_libs.to_vec();
    if !needed.is_empty() && link_libs.is_empty() {
        link_libs = discover_native_libs_for_aot(&res.package_dirs)?;
    }
    let obj_bytes = compile_object(&mir)?;

    let obj_path = out_bin.with_extension("o");
    std::fs::write(&obj_path, &obj_bytes)
        .map_err(|e| format!("failed to write object file {}: {e}", obj_path.display()))?;

    let mut cmd = Command::new("cc");
    cmd.arg(&obj_path);
    for lib in &link_libs {
        cmd.arg(lib);
        let is_shared = matches!(
            lib.extension().and_then(|e| e.to_str()),
            Some("dylib" | "so")
        );
        if is_shared {
            if let Ok(abs) = lib.canonicalize() {
                if let Some(parent) = abs.parent() {
                    cmd.arg(format!("-Wl,-rpath,{}", parent.display()));
                }
            }
        }
    }
    cmd.arg(rt_lib_path).arg("-lm");
    #[cfg(target_os = "macos")]
    cmd.args([
        "-Wl,-dead_strip",
        "-framework",
        "Accelerate",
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

fn collect_external_mir_symbols(mir: &MirModule) -> Vec<String> {
    let mut builtin: HashSet<&str> = HashSet::new();
    for (name, _) in sciscript_stdlib::sciscript_rt::jit_symbols() {
        builtin.insert(name);
    }
    for (name, _) in sciscript_stdlib::jit_symbols() {
        builtin.insert(name);
    }
    let mut needed = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for func in &mir.functions {
        for bb in &func.blocks {
            for inst in &bb.insts {
                let sym = match inst {
                    MirInst::RuntimeCall { symbol, .. }
                    | MirInst::RuntimeCallWithStr { symbol, .. }
                    | MirInst::ExternFnAddr { symbol, .. } => Some(symbol.as_str()),
                    _ => None,
                };
                if let Some(s) = sym {
                    if !builtin.contains(s) && seen.insert(s.to_string()) {
                        needed.push(s.to_string());
                    }
                }
            }
        }
    }
    needed
}

fn is_native_package_crate(pkg_dir: &Path) -> Option<PathBuf> {
    let manifest = pkg_dir.join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest).ok()?;
    if text.contains("[package]") && (text.contains("cdylib") || text.contains("staticlib")) {
        Some(manifest)
    } else {
        None
    }
}

fn find_native_libs_in_pkg_dir(pkg_dir: &Path, exts: &[&str]) -> Vec<PathBuf> {
    let search_dirs = [
        pkg_dir.to_path_buf(),
        pkg_dir.join("target/release"),
        pkg_dir.join("target/debug"),
    ];
    let mut found = Vec::new();
    for dir in &search_dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut dir_libs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                if !p.is_file() {
                    return false;
                }
                let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
                    return false;
                };
                if !exts.contains(&ext) {
                    return false;
                }
                let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                !fname.starts_with("libsciscript_")
            })
            .collect();
        dir_libs.sort();
        found.extend(dir_libs);
    }
    found
}

fn newest_mtime(path: &Path) -> Option<std::time::SystemTime> {
    if path.is_file() {
        return std::fs::metadata(path).ok()?.modified().ok();
    }
    let mut newest: Option<std::time::SystemTime> = None;
    let Ok(entries) = std::fs::read_dir(path) else {
        return None;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let mt = if p.is_dir() {
            newest_mtime(&p)
        } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            std::fs::metadata(&p).ok().and_then(|m| m.modified().ok())
        } else {
            None
        };
        if let Some(t) = mt {
            newest = Some(match newest {
                Some(prev) if prev >= t => prev,
                _ => t,
            });
        }
    }
    newest
}

fn needs_cargo_rebuild(pkg_dir: &Path, existing_libs: &[PathBuf]) -> bool {
    let Some(newest_lib) = existing_libs
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok()?.modified().ok())
        .max()
    else {
        return true;
    };
    let manifest_mtime = newest_mtime(&pkg_dir.join("Cargo.toml"));
    let src_mtime = newest_mtime(&pkg_dir.join("src"));
    let newest_src = match (manifest_mtime, src_mtime) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    newest_src.is_some_and(|src_t| src_t > newest_lib)
}

fn build_native_package_crate(manifest: &Path) -> Result<(), String> {
    let output = Command::new("cargo")
        .args(["build", "--manifest-path"])
        .arg(manifest)
        .arg("--release")
        .output()
        .map_err(|e| {
            format!(
                "failed to invoke `cargo build` for native package `{}`: {e}",
                manifest.display()
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "failed to build native Rust package `{}`:\n{}",
            manifest.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

fn shared_lib_exts() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &["dylib"]
    }
    #[cfg(not(target_os = "macos"))]
    {
        &["so"]
    }
}

fn discover_native_libs_for_aot(package_dirs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for dir in package_dirs {
        let mut libs = find_native_libs_in_pkg_dir(dir, &["a"]);
        if libs.is_empty() {
            libs = find_native_libs_in_pkg_dir(dir, shared_lib_exts());
        }
        if let Some(manifest) = is_native_package_crate(dir) {
            if needs_cargo_rebuild(dir, &libs) {
                build_native_package_crate(&manifest)?;
                libs = find_native_libs_in_pkg_dir(dir, &["a"]);
                if libs.is_empty() {
                    libs = find_native_libs_in_pkg_dir(dir, shared_lib_exts());
                }
            }
        }
        if let Some(first) = libs.into_iter().next() {
            out.push(first);
        }
    }
    Ok(out)
}

#[cfg(unix)]
fn load_dynamic_lib_symbols(
    native_libs: &[PathBuf],
    package_dirs: &[PathBuf],
    mir: &MirModule,
) -> Result<Vec<(String, *const u8)>, String> {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    const RTLD_NOW: c_int = 0x2;
    #[cfg(target_os = "macos")]
    const RTLD_FLAGS: c_int = RTLD_NOW | 0x4; // RTLD_NOW | RTLD_LOCAL
    #[cfg(not(target_os = "macos"))]
    const RTLD_FLAGS: c_int = RTLD_NOW;

    let open_lib = |lib: &Path| -> Result<*mut c_void, String> {
        if !lib.exists() {
            return Err(format!("native library `{}` does not exist", lib.display()));
        }
        if lib.extension().and_then(|e| e.to_str()) == Some("a") {
            return Err(format!(
                "static archive `{}` cannot be loaded directly into the JIT; pass a shared library (`.dylib`/`.so`) to `run`/`test`, or use `sciscript build` to link `.a` archives statically",
                lib.display()
            ));
        }
        let abs = lib.canonicalize().unwrap_or_else(|_| lib.to_path_buf());
        let c_path = CString::new(abs.to_string_lossy().as_bytes())
            .map_err(|_| format!("native library path `{}` contains interior NUL", lib.display()))?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_FLAGS) };
        if handle.is_null() {
            let detail = unsafe {
                let err = dlerror();
                if err.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                }
            };
            return Err(format!(
                "failed to load native library `{}`: {detail}",
                lib.display()
            ));
        }
        Ok(handle)
    };

    // Always validate explicitly supplied `--lib` paths upfront.
    let mut handles: Vec<*mut c_void> = Vec::with_capacity(native_libs.len());
    for lib in native_libs {
        handles.push(open_lib(lib)?);
    }

    let needed = collect_external_mir_symbols(mir);
    if needed.is_empty() {
        return Ok(Vec::new());
    }

    let resolve_all = |handles: &[*mut c_void]| -> (Vec<(String, *const u8)>, Vec<String>) {
        let mut resolved = Vec::with_capacity(needed.len());
        let mut missing = Vec::new();
        for sym in &needed {
            let Ok(c_sym) = CString::new(sym.as_bytes()) else {
                missing.push(sym.clone());
                continue;
            };
            let mut found: *const u8 = std::ptr::null();
            for &h in handles {
                let ptr = unsafe { dlsym(h, c_sym.as_ptr()) };
                if !ptr.is_null() {
                    found = ptr as *const u8;
                    break;
                }
            }
            if found.is_null() {
                missing.push(sym.clone());
            } else {
                resolved.push((sym.clone(), found));
            }
        }
        (resolved, missing)
    };

    let (mut resolved, mut missing) = resolve_all(&handles);

    // If symbols are still missing, auto-discover (and auto-build if a native Cargo crate exists)
    // shared libraries in the discovered package directories.
    if !missing.is_empty() {
        let exts = shared_lib_exts();
        for dir in package_dirs {
            let mut libs = find_native_libs_in_pkg_dir(dir, exts);
            if let Some(manifest) = is_native_package_crate(dir) {
                if needs_cargo_rebuild(dir, &libs) {
                    build_native_package_crate(&manifest)?;
                    libs = find_native_libs_in_pkg_dir(dir, exts);
                }
            }
            for lib in libs {
                if let Ok(h) = open_lib(&lib) {
                    handles.push(h);
                }
            }
            let (r, m) = resolve_all(&handles);
            resolved = r;
            missing = m;
            if missing.is_empty() {
                break;
            }
        }
    }

    if !missing.is_empty() {
        return Err(format!(
            "unresolved external C-ABI symbol(s): {} (build the package's native library or pass `--lib <path>`)",
            missing.join(", ")
        ));
    }

    Ok(resolved)
}

#[cfg(not(unix))]
fn load_dynamic_lib_symbols(
    native_libs: &[PathBuf],
    _package_dirs: &[PathBuf],
    mir: &MirModule,
) -> Result<Vec<(String, *const u8)>, String> {
    if !native_libs.is_empty() {
        return Err(
            "dynamic native library loading in JIT is currently supported on Unix targets only; use `sciscript build` for AOT linking"
                .to_string(),
        );
    }
    let needed = collect_external_mir_symbols(mir);
    if !needed.is_empty() {
        return Err(format!(
            "unresolved external C-ABI symbol(s): {} (dynamic native library loading in JIT is supported on Unix targets; use `sciscript build`)",
            needed.join(", ")
        ));
    }
    Ok(Vec::new())
}
