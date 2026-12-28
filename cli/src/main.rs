//! `sciscript` — The SciScript compiler, JIT runner, AOT builder, test runner, REPL, and LSP CLI.

use clap::{Parser, Subcommand};
use sciscript_driver::{
    build_native_executable_with_packages_and_libs, check_source, check_source_with_packages,
    compile_to_jit_with_packages_and_libs, load_package_spec, run_source,
    run_source_with_packages_and_libs, stdlib_packages, PackageSource,
};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "sciscript",
    version,
    about = "SciScript — Static Scientific & Engineering Language"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Type-check, unit-check, and JIT-execute a `.sci` script natively
    Run {
        file: PathBuf,
        /// Custom `.sci` package to load (`path/to/pkg.sci` or `mod.path=path/to/pkg.sci`)
        #[arg(long = "pkg", value_name = "SPEC")]
        packages: Vec<String>,
        /// Compiled native shared library (`.dylib` / `.so`) exporting C-ABI package symbols
        #[arg(long = "lib", value_name = "PATH")]
        libs: Vec<PathBuf>,
    },
    /// Compile a `.sci` script to a standalone native executable binary
    Build {
        file: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Path to `libsciscript_stdlib.a` (auto-detected from target/ if omitted)
        #[arg(long)]
        runtime: Option<PathBuf>,
        /// Custom `.sci` package to load (`path/to/pkg.sci` or `mod.path=path/to/pkg.sci`)
        #[arg(long = "pkg", value_name = "SPEC")]
        packages: Vec<String>,
        /// Compiled native library (`.a` static archive or `.dylib` / `.so`) to link
        #[arg(long = "lib", value_name = "PATH")]
        libs: Vec<PathBuf>,
    },
    /// Verify syntax, static types, SI physical units, and tensor shapes without running
    Check {
        file: PathBuf,
        /// Custom `.sci` package to load (`path/to/pkg.sci` or `mod.path=path/to/pkg.sci`)
        #[arg(long = "pkg", value_name = "SPEC")]
        packages: Vec<String>,
    },
    /// Discover and execute all `@test` functions natively via Cranelift JIT
    Test {
        file: PathBuf,
        /// Custom `.sci` package to load (`path/to/pkg.sci` or `mod.path=path/to/pkg.sci`)
        #[arg(long = "pkg", value_name = "SPEC")]
        packages: Vec<String>,
        /// Compiled native shared library (`.dylib` / `.so`) exporting C-ABI package symbols
        #[arg(long = "lib", value_name = "PATH")]
        libs: Vec<PathBuf>,
    },
    /// Launch an interactive JIT REPL
    Repl,
    /// Start the Language Server Protocol (LSP) daemon over stdio
    Lsp,
    /// Internal interactive plot viewer invoked by `fig.show()`
    #[command(name = "__plot-viewer", hide = true)]
    PlotViewer,
}

fn load_all_packages(specs: &[String]) -> Result<Vec<PackageSource>, String> {
    let mut pkgs = stdlib_packages().to_vec();
    for spec in specs {
        pkgs.push(load_package_spec(spec)?);
    }
    Ok(pkgs)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run {
            file,
            packages,
            libs,
        } => {
            let src = match std::fs::read_to_string(&file) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: failed to read `{}`: {e}", file.display());
                    return ExitCode::FAILURE;
                }
            };
            let pkgs = match load_all_packages(&packages) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(err) =
                run_source_with_packages_and_libs(&file.display().to_string(), &src, &pkgs, &libs)
            {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Commands::Build {
            file,
            output,
            runtime,
            packages,
            libs,
        } => {
            let src = match std::fs::read_to_string(&file) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: failed to read `{}`: {e}", file.display());
                    return ExitCode::FAILURE;
                }
            };
            let pkgs = match load_all_packages(&packages) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let out_bin = output.unwrap_or_else(|| file.with_extension(""));
            let rt_lib = runtime.unwrap_or_else(find_runtime_archive);
            if !rt_lib.exists() {
                eprintln!(
                    "error: could not locate `libsciscript_stdlib.a` at `{}`. Build it with `cargo build -p sciscript-stdlib` or pass `--runtime`.",
                    rt_lib.display()
                );
                return ExitCode::FAILURE;
            }
            match build_native_executable_with_packages_and_libs(
                &file.display().to_string(),
                &src,
                &out_bin,
                &rt_lib,
                &pkgs,
                &libs,
            ) {
                Ok(path) => {
                    println!("Compiled native binary: {}", path.display());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("{err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Check { file, packages } => {
            let src = match std::fs::read_to_string(&file) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: failed to read `{}`: {e}", file.display());
                    return ExitCode::FAILURE;
                }
            };
            let pkgs = match load_all_packages(&packages) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let res = check_source_with_packages(&file.display().to_string(), &src, &pkgs);
            if res.diags.has_errors() {
                eprintln!("{}", res.diags.render_all(&res.sources));
                return ExitCode::FAILURE;
            }
            println!(
                "OK: `{}` passed static type, unit, and shape checks.",
                file.display()
            );
            ExitCode::SUCCESS
        }
        Commands::Test {
            file,
            packages,
            libs,
        } => {
            let src = match std::fs::read_to_string(&file) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: failed to read `{}`: {e}", file.display());
                    return ExitCode::FAILURE;
                }
            };
            let pkgs = match load_all_packages(&packages) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let jit = match compile_to_jit_with_packages_and_libs(
                &file.display().to_string(),
                &src,
                &pkgs,
                &libs,
            ) {
                Ok(j) => j,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::FAILURE;
                }
            };
            let results = jit.run_tests();
            let mut failed = 0;
            for (name, r) in &results {
                match r {
                    Ok(()) => println!("  PASS  {name}"),
                    Err(e) => {
                        println!("  FAIL  {name}: {e}");
                        failed += 1;
                    }
                }
            }
            println!("\n{} passed, {} failed", results.len() - failed, failed);
            if failed > 0 {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Commands::Repl => {
            run_repl();
            ExitCode::SUCCESS
        }
        Commands::Lsp => {
            if let Err(e) = sciscript_lsp::run_stdio_server() {
                eprintln!("LSP error: {e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Commands::PlotViewer => {
            let mut reader = io::BufReader::new(io::stdin());
            let mut line = String::new();
            if let Err(e) = reader.read_line(&mut line) {
                eprintln!("error: failed to read figure payload from stdin: {e}");
                return ExitCode::FAILURE;
            }
            let fig: sciscript_plot::Figure = match serde_json::from_str(&line) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("error: invalid figure JSON payload: {e}");
                    return ExitCode::FAILURE;
                }
            };
            // Watch stdin for EOF: when the parent process exits or is killed
            // (including SIGKILL), the OS closes the pipe and this viewer exits too.
            std::thread::spawn(move || {
                let mut buf = [0u8; 16];
                while let Ok(n) = reader.read(&mut buf) {
                    if n == 0 {
                        std::process::exit(0);
                    }
                }
                std::process::exit(0);
            });
            if let Err(e) = fig.show_window() {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
    }
}

fn find_runtime_archive() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("libsciscript_stdlib.a");
            if candidate.exists() {
                return candidate;
            }
        }
    }
    PathBuf::from("target/debug/libsciscript_stdlib.a")
}

fn run_repl() {
    println!(
        "SciScript v0.1 Interactive JIT REPL (type `:quit` to exit, `:type <expr>` to inspect)"
    );
    let stdin = io::stdin();
    let mut history = String::new();
    let mut line = String::new();

    loop {
        print!("sciscript> ");
        let _ = io::stdout().flush();
        line.clear();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == ":quit" || trimmed == ":q" {
            break;
        }
        if let Some(expr) = trimmed.strip_prefix(":type ") {
            let src = format!("fn main() {{\n{history}\nlet __inspect = {expr}\n}}\n");
            let res = check_source("<repl>", &src);
            if res.diags.has_errors() {
                eprintln!("{}", res.diags.render_all(&res.sources));
            } else if let Some((_, ty)) = res.checked.expr_types.iter().last() {
                println!("{ty}");
            }
            continue;
        }
        if trimmed.starts_with("let ") || trimmed.starts_with("var ") {
            let candidate = format!("{history}{trimmed}\n");
            let src = format!("fn main() {{\n{candidate}}}\n");
            let res = check_source("<repl>", &src);
            if res.diags.has_errors() {
                eprintln!("{}", res.diags.render_all(&res.sources));
            } else {
                history = candidate;
            }
        } else {
            let src = format!("fn main() {{\n{history}print({trimmed})\n}}\n");
            if let Err(err) = run_source("<repl>", &src) {
                eprintln!("{err}");
            }
        }
    }
}
