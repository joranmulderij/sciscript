//! Package loader for SciScript standard-library and user `.sci` packages.
//!
//! Every standard-library package (`std.plot`, `std.ode`, `std.signal`, `std.stats`,
//! `std.linalg`, `std.rng`, `std.consts`, `std.parallel`) lives under `stdlib/` and is
//! embedded via `sciscript_stdlib::STDLIB_SOURCES`.

use sciscript_ast::PackageSource;
use sciscript_parser::parse;
use sciscript_span::SourceMap;
use std::path::Path;
use std::sync::OnceLock;

/// Parse a SciScript package definition from source text.
///
/// Leading `//` comment lines (if present) are used as the module's hover documentation.
pub fn parse_package_source(path: &[&str], src: &str) -> Result<PackageSource, String> {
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
        program,
    })
}

/// Load a SciScript package `.sci` file from disk.
pub fn load_package_file(module_path: &[&str], file: &Path) -> Result<PackageSource, String> {
    let src = std::fs::read_to_string(file)
        .map_err(|e| format!("failed to read package `{}`: {e}", file.display()))?;
    parse_package_source(module_path, &src)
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
