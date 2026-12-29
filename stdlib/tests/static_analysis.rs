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
                source_path: None,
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

fn find_local_pkg(roots: &[PathBuf], segs: &[String]) -> Option<PathBuf> {
    if segs.is_empty() {
        return None;
    }
    let rel: PathBuf = segs.iter().collect();
    let last = segs.last()?;
    for root in roots {
        let c1 = root.join(rel.with_extension("sci"));
        if c1.is_file() {
            return Some(c1);
        }
        let c2 = root.join(&rel).join(format!("{last}.sci"));
        if c2.is_file() {
            return Some(c2);
        }
        let c3 = root.join(&rel).join("mod.sci");
        if c3.is_file() {
            return Some(c3);
        }
    }
    None
}

fn packages_for_sci_file(
    path: &Path,
    entry_prog: &sciscript_ast::Program,
    stdlib_pkgs: &[PackageSource],
) -> Vec<PackageSource> {
    let mut pkgs = stdlib_pkgs.to_vec();
    let mut loaded_paths: std::collections::HashSet<Vec<String>> =
        pkgs.iter().map(|p| p.path.clone()).collect();
    let mut seen_files: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    if let Ok(canon) = std::fs::canonicalize(path) {
        seen_files.insert(canon);
    }

    let Some(entry_dir) = path.parent().map(Path::to_path_buf) else {
        return pkgs;
    };

    let extract_uses = |p: &sciscript_ast::Program| -> Vec<(Vec<String>, bool)> {
        p.items
            .iter()
            .filter_map(|item| match &item.kind {
                ItemKind::Use(u) => Some((u.path.clone(), u.imports.is_some())),
                _ => None,
            })
            .collect()
    };

    let mut queue: std::collections::VecDeque<(Vec<(Vec<String>, bool)>, PathBuf)> =
        std::collections::VecDeque::new();
    queue.push_back((extract_uses(entry_prog), entry_dir.clone()));

    while let Some((uses, local_dir)) = queue.pop_front() {
        let roots = if local_dir == entry_dir {
            vec![entry_dir.clone()]
        } else {
            vec![local_dir.clone(), entry_dir.clone()]
        };
        for (u_path, has_braced) in uses {
            if u_path.is_empty() || u_path[0] == "std" {
                continue;
            }
            if loaded_paths.contains(&u_path) {
                continue;
            }
            if !has_braced
                && u_path.len() >= 2
                && loaded_paths.contains(&u_path[..u_path.len() - 1])
            {
                continue;
            }
            let resolved = find_local_pkg(&roots, &u_path)
                .map(|f| (u_path.clone(), f))
                .or_else(|| {
                    if !has_braced && u_path.len() >= 2 {
                        let prefix = u_path[..u_path.len() - 1].to_vec();
                        find_local_pkg(&roots, &prefix).map(|f| (prefix, f))
                    } else {
                        None
                    }
                });
            let Some((mod_path, file_path)) = resolved else {
                continue;
            };
            let canon = std::fs::canonicalize(&file_path).unwrap_or_else(|_| file_path.clone());
            if !seen_files.insert(canon) {
                continue;
            }
            let src = std::fs::read_to_string(&file_path).unwrap_or_else(|e| {
                panic!("failed to read package `{}`: {e}", file_path.display())
            });
            let mut sm = SourceMap::new();
            let fid = sm.add_file(file_path.display().to_string(), &src);
            let (program, diags) = parse(fid, &src);
            assert!(
                !diags.has_errors(),
                "parse errors in package `{}`:\n{}",
                file_path.display(),
                diags.render_all(&sm)
            );
            let child_uses = extract_uses(&program);
            let child_dir = file_path.parent().unwrap_or(&entry_dir).to_path_buf();
            let name = mod_path.last().cloned().unwrap_or_default();
            loaded_paths.insert(mod_path.clone());
            pkgs.push(PackageSource {
                path: mod_path,
                name,
                doc: None,
                source_path: Some(file_path),
                program,
            });
            if !child_uses.is_empty() {
                queue.push_back((child_uses, child_dir));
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
        let pkgs = packages_for_sci_file(path, &prog, &stdlib_pkgs);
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
            let pkgs = packages_for_sci_file(path, &prog, &stdlib_pkgs);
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
