//! Umbrella standard-library crate for SciScript (`stdlib/`).
//!
//! Bundles:
//! - All embedded `.sci` package interface definitions (`stdlib/<pkg>/<pkg>.sci`)
//! - All native Rust package implementations & C ABI exports (`libsciscript_stdlib.a` for AOT)
//! - Complete JIT symbol table (`jit_symbols()`) combining core runtime + all stdlib packages.

pub use sciscript_linalg;
pub use sciscript_ode;
pub use sciscript_plot;
pub use sciscript_rt;
pub use sciscript_signal;

/// Embedded SciScript standard-library package sources `(module_path, source_text)`.
pub const STDLIB_SOURCES: &[(&[&str], &str)] = &[
    (&["std", "consts"], include_str!("../consts/consts.sci")),
    (&["std", "ode"], include_str!("../ode/ode.sci")),
    (&["std", "parallel"], include_str!("../parallel/parallel.sci")),
    (&["std", "plot"], include_str!("../plot/plot.sci")),
    (&["std", "signal"], include_str!("../signal/signal.sci")),
    (&["std", "stats"], include_str!("../signal/stats.sci")),
    (&["std", "linalg"], include_str!("../linalg/linalg.sci")),
    (&["std", "rng"], include_str!("../signal/rng.sci")),
];

/// Complete list of stdlib package C-ABI symbols for Cranelift JIT registration.
///
/// Note: core runtime symbols (`sciscript_rt::jit_symbols()`) are already registered
/// by `sciscript-codegen`; this returns all stdlib package symbols.
pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    let mut syms = Vec::new();
    syms.extend(sciscript_linalg::jit_symbols());
    syms.extend(sciscript_ode::jit_symbols());
    syms.extend(sciscript_signal::jit_symbols());
    syms.extend(sciscript_plot::jit_symbols());
    syms
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn stdlib_sources_and_jit_symbols_are_complete_and_unique() {
        assert_eq!(STDLIB_SOURCES.len(), 8);
        let mut names = HashSet::new();
        for (path, src) in STDLIB_SOURCES {
            assert!(!path.is_empty());
            assert!(!src.trim().is_empty());
            assert!(names.insert(path.join(".")), "duplicate stdlib module {:?}", path);
        }

        let syms = jit_symbols();
        assert!(!syms.is_empty());
        let mut sym_names = HashSet::new();
        for (name, ptr) in syms {
            assert!(!ptr.is_null(), "null function pointer for `{name}`");
            assert!(sym_names.insert(name), "duplicate JIT symbol `{name}`");
        }
    }
}
