use sciscript_driver::{load_package_file, parse_package_source};

#[test]
fn parse_package_source_extracts_doc_and_rejects_invalid_syntax() {
    let pkg = parse_package_source(
        &["my", "pkg"],
        "// First doc line\n// Second doc line\npub const K: float = 1.0\n",
    )
    .expect("valid package");
    assert_eq!(pkg.path, vec!["my", "pkg"]);
    assert_eq!(pkg.name, "pkg");
    assert_eq!(pkg.doc.as_deref(), Some("First doc line\nSecond doc line"));

    let err = parse_package_source(&["bad"], "fn ( { }").unwrap_err();
    assert!(err.contains("failed to parse package `bad`"));
}

#[test]
fn load_package_file_reads_disk_and_errors_when_missing() {
    let missing = std::env::temp_dir().join("sciscript_nonexistent_pkg_12345.sci");
    let _ = std::fs::remove_file(&missing);
    assert!(load_package_file(&["missing"], &missing).is_err());

    let file = std::env::temp_dir().join(format!("sciscript_pkg_test_{}.sci", std::process::id()));
    std::fs::write(&file, "// Disk pkg\npub fn double(x: float) -> float = x * 2.0\n").unwrap();
    let pkg = load_package_file(&["diskpkg"], &file).expect("should load disk package");
    let _ = std::fs::remove_file(&file);
    assert_eq!(pkg.name, "diskpkg");
    assert_eq!(pkg.doc.as_deref(), Some("Disk pkg"));
}
