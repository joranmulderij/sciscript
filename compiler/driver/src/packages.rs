//! Package loader for SciScript standard-library and user `.sci` packages.
//!
//! Every standard-library package (`std.plot`, `std.ode`, `std.signal`, `std.stats`,
//! `std.linalg`, `std.rng`, `std.consts`, `std.parallel`) lives under `stdlib/` and is
//! embedded via `sciscript_stdlib::STDLIB_SOURCES`.

use sciscript_ast::{ItemKind, PackageSource, Program};
use sciscript_parser::parse;
use sciscript_span::{SourceMap, Span};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Parse a SciScript package definition from source text.
///
/// Leading `//` comment lines (if present) are used as the module's hover documentation.
pub fn parse_package_source(path: &[&str], src: &str) -> Result<PackageSource, String> {
    parse_package_source_with_path(path, src, None)
}

/// Parse a SciScript package definition from source text, preserving its filesystem path
/// for cross-file LSP navigation (Go to Definition, Find References, Rename).
pub fn parse_package_source_with_path(
    path: &[&str],
    src: &str,
    source_path: Option<PathBuf>,
) -> Result<PackageSource, String> {
    let mut sources = SourceMap::new();
    let full_name = format!("{}.sci", path.join("/"));
    let fid = sources.add_file(&full_name, src);
    let (program, diags) = parse(fid, src);
    if diags.has_errors() {
        return Err(format!(
            "failed to parse package `{}`:\n{}",
            path.join("."),
            diags.render_all(&sources)
        ));
    }
    let doc = src
        .lines()
        .take_while(|l| {
            let t = l.trim();
            t.starts_with("//") && !t.starts_with("///")
        })
        .map(|l| l.trim().trim_start_matches("//").trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let doc = if doc.is_empty() { None } else { Some(doc) };
    let path_vec: Vec<String> = path.iter().map(|s| (*s).to_string()).collect();
    let name = path_vec.last().cloned().unwrap_or_default();
    Ok(PackageSource {
        path: path_vec,
        name,
        doc,
        source_path,
        program,
    })
}

/// Load a SciScript package `.sci` file from disk.
pub fn load_package_file(module_path: &[&str], file: &Path) -> Result<PackageSource, String> {
    let src = std::fs::read_to_string(file)
        .map_err(|e| format!("failed to read package `{}`: {e}", file.display()))?;
    parse_package_source_with_path(module_path, &src, Some(file.to_path_buf()))
}

/// Load a SciScript package from a CLI specification of the form:
/// - `path/to/foo.sci` (module path inferred from file stem, e.g. `foo`)
/// - `my.pkg=path/to/foo.sci` (explicit dotted module path `my.pkg`)
pub fn load_package_spec(spec: &str) -> Result<PackageSource, String> {
    let (mod_path, file_path): (Vec<String>, &Path) = if let Some((name_part, path_part)) =
        spec.split_once('=')
    {
        let segs: Vec<String> = name_part
            .split('.')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if segs.is_empty() {
            return Err(format!("invalid package spec `{spec}`: empty module path"));
        }
        (segs, Path::new(path_part.trim()))
    } else {
        let p = Path::new(spec);
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                format!(
                    "cannot infer package name from `{spec}`; pass `name=path/to/pkg.sci`"
                )
            })?;
        (vec![stem.to_string()], p)
    };
    let refs: Vec<&str> = mod_path.iter().map(String::as_str).collect();
    load_package_file(&refs, file_path)
}

/// Return the parsed built-in SciScript standard-library packages from `stdlib/`.
pub fn stdlib_packages() -> &'static [PackageSource] {
    static STDLIB: OnceLock<Vec<PackageSource>> = OnceLock::new();
    STDLIB.get_or_init(|| {
        sciscript_stdlib::STDLIB_SOURCES
            .iter()
            .map(|(path, src)| {
                parse_package_source(path, src)
                    .unwrap_or_else(|e| panic!("invalid embedded stdlib package: {e}"))
            })
            .collect()
    })
}

/// Convert a source identifier (filesystem path or `file://` URI) to a filesystem [`PathBuf`].
pub fn source_name_to_path(name: &str) -> Option<PathBuf> {
    if let Some(stripped) = name.strip_prefix("file://") {
        return Some(PathBuf::from(percent_decode(stripped)));
    }
    if name.is_empty() || name.starts_with('<') {
        return None;
    }
    Some(PathBuf::from(name))
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.replace("%20", " "))
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn is_safe_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && !seg.contains('/')
        && !seg.contains('\\')
}

fn find_package_file<F>(roots: &[PathBuf], segs: &[String], has_override: &F) -> Option<PathBuf>
where
    F: Fn(&Path) -> bool,
{
    if segs.is_empty() || !segs.iter().all(|s| is_safe_segment(s)) {
        return None;
    }
    let last = segs.last().unwrap();
    for root in roots {
        let mut rel = PathBuf::new();
        for s in segs {
            rel.push(s);
        }
        // 1. `<root>/a/b.sci`
        let direct = root.join(&rel).with_extension("sci");
        if has_override(&direct) || direct.is_file() {
            return Some(direct);
        }
        // 2. `<root>/a/b/b.sci` (package directory layout, e.g. `packages/thermo/thermo.sci`)
        let nested_named = root.join(&rel).join(format!("{last}.sci"));
        if has_override(&nested_named) || nested_named.is_file() {
            return Some(nested_named);
        }
        // 3. `<root>/a/b/mod.sci`
        let nested_mod = root.join(&rel).join("mod.sci");
        if has_override(&nested_mod) || nested_mod.is_file() {
            return Some(nested_mod);
        }
    }
    None
}

fn canonical_key(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
}

fn push_unique_root(roots: &mut Vec<PathBuf>, dir: PathBuf) {
    let key = canonical_key(&dir);
    if !roots.iter().any(|r| canonical_key(r) == key) {
        roots.push(dir);
    }
}

/// Result of automatic local package discovery for a parsed SciScript program.
pub struct DiscoveredPackages {
    pub packages: Vec<PackageSource>,
    pub errors: Vec<(Span, String)>,
    /// Directories containing discovered custom packages (plus the source file's directory),
    /// used for automatic native library discovery (`.dylib`/`.so`/`.a`).
    pub package_dirs: Vec<PathBuf>,
    /// Filesystem paths of all discovered custom package `.sci` files (for LSP dependency tracking).
    pub package_files: Vec<PathBuf>,
}

/// Automatically discover and load local `.sci` packages referenced by `use` statements
/// relative to `source_file`'s directory and `search_roots`, without requiring `--pkg`.
///
/// Lookup order for a module path `a.b` in each search root `<dir>`:
/// 1. `<dir>/a/b.sci`
/// 2. `<dir>/a/b/b.sci`
/// 3. `<dir>/a/b/mod.sci`
///
/// For single-member imports like `use thermo.ideal_gas_density`, if `thermo/ideal_gas_density.sci`
/// does not exist, the parent module `thermo` is resolved instead.
///
/// `read_override` allows callers such as the LSP server to supply unsaved in-memory buffer text
/// before falling back to reading from disk.
pub fn discover_packages_for_program<F>(
    prog: &Program,
    source_file: Option<&Path>,
    search_roots: &[PathBuf],
    base_pkgs: &[PackageSource],
    read_override: F,
) -> DiscoveredPackages
where
    F: Fn(&Path) -> Option<String>,
{
    let mut pkgs = base_pkgs.to_vec();
    let mut errors: Vec<(Span, String)> = Vec::new();
    let mut package_dirs: Vec<PathBuf> = Vec::new();
    let mut package_files: Vec<PathBuf> = Vec::new();
    let mut loaded_paths: HashSet<Vec<String>> = pkgs.iter().map(|p| p.path.clone()).collect();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();

    let mut global_roots: Vec<PathBuf> = Vec::new();
    if let Some(sf) = source_file {
        seen_files.insert(canonical_key(sf));
        if let Some(parent) = sf.parent() {
            if !parent.as_os_str().is_empty() {
                push_unique_root(&mut global_roots, parent.to_path_buf());
                if parent.is_dir() {
                    push_unique_root(&mut package_dirs, parent.to_path_buf());
                }
            } else if sf.is_file() {
                push_unique_root(&mut global_roots, PathBuf::from("."));
                push_unique_root(&mut package_dirs, PathBuf::from("."));
            }
        }
    }
    for r in search_roots {
        push_unique_root(&mut global_roots, r.clone());
    }

    if global_roots.is_empty() {
        return DiscoveredPackages {
            packages: pkgs,
            errors,
            package_dirs,
            package_files,
        };
    }

    let has_override = |p: &Path| read_override(p).is_some();

    // BFS queue of `(use_items_to_inspect, local_dir_for_relative_imports, report_parse_errors)`
    let extract_uses = |p: &Program| -> Vec<(Span, Vec<String>, bool)> {
        p.items
            .iter()
            .filter_map(|item| match &item.kind {
                ItemKind::Use(u) => Some((item.span, u.path.clone(), u.imports.is_some())),
                _ => None,
            })
            .collect()
    };

    let mut queue: VecDeque<(Vec<(Span, Vec<String>, bool)>, Option<PathBuf>, bool)> =
        VecDeque::new();
    queue.push_back((extract_uses(prog), None, true));

    while let Some((uses, local_dir, is_entry)) = queue.pop_front() {
        let mut roots = Vec::with_capacity(global_roots.len() + 1);
        if let Some(ld) = &local_dir {
            push_unique_root(&mut roots, ld.clone());
        }
        for gr in &global_roots {
            push_unique_root(&mut roots, gr.clone());
        }

        for (span, u_path, has_braced_imports) in uses {
            if u_path.is_empty() || u_path[0] == "std" {
                continue;
            }
            // Already provided (stdlib or explicit `--pkg` or previously discovered)
            if loaded_paths.contains(&u_path) {
                continue;
            }
            if !has_braced_imports
                && u_path.len() >= 2
                && loaded_paths.contains(&u_path[..u_path.len() - 1])
            {
                continue;
            }

            // Try full path first (`use a.b` -> `a/b.sci`), then parent prefix for single-item imports (`use thermo.R_AIR` -> `thermo.sci`).
            let resolved = find_package_file(&roots, &u_path, &has_override)
                .map(|file| (u_path.clone(), file))
                .or_else(|| {
                    if !has_braced_imports && u_path.len() >= 2 {
                        let prefix = u_path[..u_path.len() - 1].to_vec();
                        find_package_file(&roots, &prefix, &has_override)
                            .map(|file| (prefix, file))
                    } else {
                        None
                    }
                });

            let Some((mod_path, file_path)) = resolved else {
                continue;
            };

            let file_key = canonical_key(&file_path);
            if !seen_files.insert(file_key) {
                continue;
            }

            let src = match read_override(&file_path) {
                Some(s) => s,
                None => match std::fs::read_to_string(&file_path) {
                    Ok(s) => s,
                    Err(e) => {
                        if is_entry {
                            errors.push((
                                span,
                                format!("failed to read package `{}`: {e}", file_path.display()),
                            ));
                        }
                        continue;
                    }
                },
            };

            let path_refs: Vec<&str> = mod_path.iter().map(String::as_str).collect();
            let resolved_file = file_path.canonicalize().unwrap_or_else(|_| file_path.clone());
            match parse_package_source_with_path(&path_refs, &src, Some(resolved_file.clone())) {
                Ok(pkg) => {
                    let child_uses = extract_uses(&pkg.program);
                    let child_dir = file_path.parent().map(Path::to_path_buf);
                    if let Some(cd) = &child_dir {
                        if cd.is_dir() {
                            push_unique_root(&mut package_dirs, cd.clone());
                        }
                    }
                    package_files.push(resolved_file);
                    loaded_paths.insert(mod_path);
                    pkgs.push(pkg);
                    if !child_uses.is_empty() {
                        queue.push_back((child_uses, child_dir, false));
                    }
                }
                Err(err) => {
                    if is_entry {
                        errors.push((span, err));
                    }
                }
            }
        }
    }

    DiscoveredPackages {
        packages: pkgs,
        errors,
        package_dirs,
        package_files,
    }
}
