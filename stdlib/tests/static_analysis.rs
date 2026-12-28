//! Static analysis verification suite for all SciScript `.sci` files in `stdlib/` and `examples/`.
//!
//! Ensures that:
//! 1. Every `.sci` file in `stdlib/` parses cleanly and passes full static type, unit, and shape checks.
//! 2. Every `.sci` file on disk under `stdlib/` is registered in `STDLIB_SOURCES`.
//! 3. Every `extern "C" fn`, `@get`, and `@index_get` ABI symbol declared in `stdlib/**/*.sci`
//!    resolves to an exported symbol in `sciscript_stdlib::jit_symbols()` or `sciscript_rt::jit_symbols()`.
//! 4. Every `.sci` example script under `examples/` passes full static analysis against the stdlib.

use sciscript_ast::{ItemKind, PackageSource};
use sciscript_parser::parse;
use sciscript_span::SourceMap;
use sciscript_stdlib::STDLIB_SOURCES;
use sciscript_ty::{check, check_with_packages};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("stdlib crate lives directly inside workspace root")
        .to_path_buf()
}

fn collect_sci_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read directory `{}`: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            let skip = matches!(
                path.file_name().and_then(|n| n.to_str()),
                Some("target" | ".git" | "node_modules")
            );
            if !skip {
                collect_sci_files(&path, out);
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("sci") {
            out.push(path);
        }
    }
    out.sort();
}

fn parse_all_stdlib_packages() -> Vec<PackageSource> {
    STDLIB_SOURCES
        .iter()
        .map(|(path, src)| {
            let mut sm = SourceMap::new();
            let name = format!("{}.sci", path.join("/"));
            let fid = sm.add_file(&name, *src);
            let (program, diags) = parse(fid, src);
            assert!(
                !diags.has_errors(),
                "parse errors in embedded stdlib `{}`:\n{}",
                path.join("."),
                diags.render_all(&sm)
            );
            PackageSource {
                path: path.iter().map(|s| (*s).to_string()).collect(),
                name: path.last().unwrap().to_string(),
                doc: None,
                program,
            }
        })
        .collect()
}

#[test]
fn all_embedded_stdlib_sci_files_pass_static_analysis() {
    for (path, src) in STDLIB_SOURCES {
        let mut sm = SourceMap::new();
        let file_label = format!("{}.sci", path.join("/"));
        let fid = sm.add_file(&file_label, *src);
        let (prog, mut diags) = parse(fid, src);
        let (_, ty_diags) = check(&prog);
        diags.extend(ty_diags);
        assert!(
            !diags.has_errors(),
            "static analysis failed for stdlib package `{}`:\n{}",
            path.join("."),
            diags.render_all(&sm)
        );
    }
}

#[test]
fn all_disk_stdlib_sci_files_are_registered_and_pass_static_analysis() {
    let stdlib_dir = workspace_root().join("stdlib");
    let mut files = Vec::new();
    collect_sci_files(&stdlib_dir, &mut files);
    assert!(
        !files.is_empty(),
        "expected `.sci` files under `{}`",
        stdlib_dir.display()
    );

    let embedded_contents: HashSet<&str> = STDLIB_SOURCES.iter().map(|(_, s)| *s).collect();
    assert_eq!(
        files.len(),
        STDLIB_SOURCES.len(),
        "number of `.sci` files on disk ({}) does not match STDLIB_SOURCES ({}): {:?}",
        files.len(),
        STDLIB_SOURCES.len(),
        files
    );

    for path in &files {
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read `{}`: {e}", path.display()));
        assert!(
            embedded_contents.contains(src.as_str()),
            "stdlib file `{}` is not registered in `STDLIB_SOURCES`",
            path.display()
        );

        let mut sm = SourceMap::new();
        let fid = sm.add_file(path.display().to_string(), &src);
        let (prog, mut diags) = parse(fid, &src);
        let (_, ty_diags) = check(&prog);
        diags.extend(ty_diags);
        assert!(
            !diags.has_errors(),
            "static analysis failed for `{}`:\n{}",
            path.display(),
            diags.render_all(&sm)
        );
    }
}

#[test]
fn all_stdlib_abi_symbols_exist_in_runtime_or_stdlib() {
    let mut available: HashSet<&str> = HashSet::new();
    for (name, _) in sciscript_rt::jit_symbols() {
        available.insert(name);
    }
    for (name, _) in sciscript_stdlib::jit_symbols() {
        available.insert(name);
    }

    for pkg in parse_all_stdlib_packages() {
        for item in &pkg.program.items {
            match &item.kind {
                ItemKind::ExternFn(ef) => {
                    assert!(
                        available.contains(ef.symbol.as_str()),
                        "stdlib package `{}` declares `extern fn {}` -> ABI symbol `{}` which is missing from `jit_symbols()`",
                        pkg.path.join("."),
                        ef.name,
                        ef.symbol
                    );
                }
                ItemKind::ExternType(et) => {
                    for attr in &item.attrs {
                        if attr.name == "drop" {
                            if let Some(sym) = attr.args.first() {
                                assert!(
                                    available.contains(sym.as_str()),
                                    "stdlib package `{}` extern type `{}` `@drop` references ABI symbol `{}` which is missing from `jit_symbols()`",
                                    pkg.path.join("."),
                                    et.name,
                                    sym
                                );
                            }
                        }
                    }
                    for f in &et.fields {
                        for attr in &f.attrs {
                            if attr.name == "get" || attr.name == "index_get" {
                                if let Some(sym) = attr.args.first() {
                                    assert!(
                                        available.contains(sym.as_str()),
                                        "stdlib package `{}` field `{}.{}` references ABI symbol `{}` which is missing from `jit_symbols()`",
                                        pkg.path.join("."),
                                        et.name,
                                        f.name,
                                        sym
                                    );
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn packages_for_sci_file(path: &Path, stdlib_pkgs: &[PackageSource]) -> Vec<PackageSource> {
    let mut pkgs = stdlib_pkgs.to_vec();
    if let Some(parent) = path.parent() {
        let is_pkg_example = parent
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            == Some("packages");
        if is_pkg_example {
            if let Some(dir_name) = parent.file_name().and_then(|n| n.to_str()) {
                let sibling_pkg = parent.join(format!("{dir_name}.sci"));
                if sibling_pkg.exists() && sibling_pkg != path {
                    let src = std::fs::read_to_string(&sibling_pkg).unwrap_or_else(|e| {
                        panic!("failed to read sibling package `{}`: {e}", sibling_pkg.display())
                    });
                    let mut sm = SourceMap::new();
                    let fid = sm.add_file(sibling_pkg.display().to_string(), &src);
                    let (program, diags) = parse(fid, &src);
                    assert!(
                        !diags.has_errors(),
                        "parse errors in custom package `{}`:\n{}",
                        sibling_pkg.display(),
                        diags.render_all(&sm)
                    );
                    pkgs.push(PackageSource {
                        path: vec![dir_name.to_string()],
                        name: dir_name.to_string(),
                        doc: None,
                        program,
                    });
                }
            }
        }
        // Also discover `packages/<name>/<name>.sci` packages relative to the file's directory
        // (mirrors `sciscript-driver` auto-discovery for imports like `use packages.counter`).
        let pkgs_subdir = parent.join("packages");
        if pkgs_subdir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&pkgs_subdir) {
                for entry in entries.flatten() {
                    let dir = entry.path();
                    if !dir.is_dir() {
                        continue;
                    }
                    if let Some(dir_name) = dir.file_name().and_then(|n| n.to_str()) {
                        let pkg_file = dir.join(format!("{dir_name}.sci"));
                        if pkg_file.exists() && pkg_file != path {
                            let src = std::fs::read_to_string(&pkg_file).unwrap_or_else(|e| {
                                panic!("failed to read package `{}`: {e}", pkg_file.display())
                            });
                            let mut sm = SourceMap::new();
                            let fid = sm.add_file(pkg_file.display().to_string(), &src);
                            let (program, diags) = parse(fid, &src);
                            assert!(
                                !diags.has_errors(),
                                "parse errors in package `{}`:\n{}",
                                pkg_file.display(),
                                diags.render_all(&sm)
                            );
                            pkgs.push(PackageSource {
                                path: vec!["packages".to_string(), dir_name.to_string()],
                                name: dir_name.to_string(),
                                doc: None,
                                program,
                            });
                        }
                    }
                }
            }
        }
    }
    pkgs
}

#[test]
fn all_example_sci_files_pass_static_analysis() {
    let examples_dir = workspace_root().join("examples");
    let mut files = Vec::new();
    collect_sci_files(&examples_dir, &mut files);
    assert!(
        !files.is_empty(),
        "expected `.sci` example files under `{}`",
        examples_dir.display()
    );

    let stdlib_pkgs = parse_all_stdlib_packages();
    for path in &files {
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read `{}`: {e}", path.display()));
        let mut sm = SourceMap::new();
        let fid = sm.add_file(path.display().to_string(), &src);
        let (prog, mut diags) = parse(fid, &src);
        let pkgs = packages_for_sci_file(path, &stdlib_pkgs);
        let (_, ty_diags) = check_with_packages(&prog, &pkgs);
        diags.extend(ty_diags);
        assert!(
            !diags.has_errors(),
            "static analysis failed for example `{}`:\n{}",
            path.display(),
            diags.render_all(&sm)
        );
    }
}

#[test]
fn every_sci_file_in_workspace_passes_static_analysis() {
    let root = workspace_root();
    let stdlib_dir = root.join("stdlib");
    let mut files = Vec::new();
    collect_sci_files(&root, &mut files);
    assert!(!files.is_empty(), "expected at least one `.sci` file in workspace");

    let stdlib_pkgs = parse_all_stdlib_packages();
    for path in &files {
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read `{}`: {e}", path.display()));
        let mut sm = SourceMap::new();
        let fid = sm.add_file(path.display().to_string(), &src);
        let (prog, mut diags) = parse(fid, &src);
        let (_, ty_diags) = if path.starts_with(&stdlib_dir) {
            check(&prog)
        } else {
            let pkgs = packages_for_sci_file(path, &stdlib_pkgs);
            check_with_packages(&prog, &pkgs)
        };
        diags.extend(ty_diags);
        assert!(
            !diags.has_errors(),
            "static analysis failed for `{}`:\n{}",
            path.display(),
            diags.render_all(&sm)
        );
    }
}
