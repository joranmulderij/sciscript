use sciscript_stdlib::{jit_symbols, STDLIB_SOURCES};
use std::collections::HashSet;

#[test]
fn stdlib_sources_and_jit_symbols_are_complete_and_unique() {
    assert_eq!(STDLIB_SOURCES.len(), 10);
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
