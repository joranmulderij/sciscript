use sciscript_plot::{
    reap_and_check_open_plot_limit, sci_plot_axes, sci_plot_legend, sci_plot_line, sci_plot_new,
    sci_plot_save, sci_plot_scatter, sci_plot_size, sci_plot_title, sci_plot_xlabel,
    sci_plot_ylabel, wait_for_open_plots, Figure, OpenPlotViewer, DEFAULT_HEIGHT,
    DEFAULT_MAX_OPEN_PLOTS, DEFAULT_WIDTH,
};
use sciscript_rt::SciVec;
use std::fs;
use std::io;
use std::process::Command;

fn sample_figure() -> Figure {
    let mut fig = Figure::new("Test Plot");
    fig.set_xlabel("x");
    fig.set_ylabel("y");
    let x: Vec<f64> = (0..50).map(|i| i as f64 * 6.28 / 49.0).collect();
    let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
    fig.add_line(&x, &y, "sin(x)");
    fig.add_scatter(&[0.0, 1.57, 3.14], &[0.0, 1.0, 0.0], "samples");
    fig
}

#[test]
fn svg_plot_renders_valid_svg() {
    let fig = sample_figure();
    let svg = fig.render_svg();
    assert!(svg.contains("<svg"), "expected <svg tag");
    assert!(svg.contains("</svg>"), "expected closing </svg> tag");
    assert!(svg.contains("sin(x)"));
    assert!(svg.contains("Test Plot"));
}

fn assert_valid_png(bytes: &[u8], expected_w: u32, expected_h: u32) {
    assert!(bytes.len() > 33, "PNG too small: {} bytes", bytes.len());
    assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    assert_eq!(&bytes[12..16], b"IHDR");
    let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    assert_eq!((w, h), (expected_w, expected_h));
    assert!(bytes.windows(4).any(|w| w == b"IDAT"), "PNG missing IDAT chunk");
    assert!(bytes.windows(4).any(|w| w == b"IEND"), "PNG missing IEND chunk");
}

#[test]
fn png_plot_saves_valid_png_with_expected_dimensions() {
    let mut fig = sample_figure();
    let out = std::env::temp_dir().join("sciscript_plot_test_default.png");
    fig.save(&out).expect("save png should succeed");
    let bytes = fs::read(&out).expect("png file should exist");
    let _ = fs::remove_file(&out);
    assert_valid_png(&bytes, DEFAULT_WIDTH, DEFAULT_HEIGHT);

    fig.set_size(400, 300);
    let out_upper = std::env::temp_dir().join("sciscript_plot_test_custom.PNG");
    fig.save(&out_upper).expect("save .PNG should succeed");
    let bytes = fs::read(&out_upper).expect("custom png file should exist");
    let _ = fs::remove_file(&out_upper);
    assert_valid_png(&bytes, 400, 300);
}

#[test]
fn unsupported_extension_returns_error() {
    let fig = sample_figure();
    let out = std::env::temp_dir().join("sciscript_plot_test.fff");
    let _ = fs::remove_file(&out);
    let err = fig.save(&out).expect_err("unsupported extension should fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(!out.exists(), "should not create file for unsupported extension");
}

#[test]
fn empty_and_non_finite_data_render_to_svg_and_png() {
    let mut fig = Figure::new("Edge Cases");
    fig.add_line(&[0.0, f64::NAN, 1.0], &[f64::INFINITY, 2.0, 3.0], "noisy");
    let svg = fig.render_svg();
    assert!(svg.contains("<svg"));

    let out = std::env::temp_dir().join("sciscript_plot_test_edge.png");
    fig.save(&out).expect("edge case png should succeed");
    let bytes = fs::read(&out).unwrap();
    let _ = fs::remove_file(&out);
    assert_valid_png(&bytes, DEFAULT_WIDTH, DEFAULT_HEIGHT);
}

#[test]
fn html_and_svg_save_work() {
    let fig = sample_figure();
    let svg_path = std::env::temp_dir().join("sciscript_plot_test.svg");
    let html_path = std::env::temp_dir().join("sciscript_plot_test.html");

    fig.save(&svg_path).expect("save svg should succeed");
    fig.save(&html_path).expect("save html should succeed");

    let svg = fs::read_to_string(&svg_path).unwrap();
    let html = fs::read_to_string(&html_path).unwrap();
    let _ = fs::remove_file(&svg_path);
    let _ = fs::remove_file(&html_path);

    assert!(svg.contains("<svg"));
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("<svg"));
}

#[test]
fn pdf_plot_saves_valid_pdf() {
    let fig = sample_figure();
    let out = std::env::temp_dir().join("sciscript_plot_test.pdf");
    fig.save(&out).expect("save pdf should succeed");
    let bytes = fs::read(&out).expect("pdf file should exist");
    let _ = fs::remove_file(&out);

    assert!(bytes.starts_with(b"%PDF-"), "expected PDF magic header");
    assert!(
        bytes.windows(5).any(|w| w == b"%%EOF"),
        "expected PDF %%EOF trailer"
    );
}

#[test]
fn figure_json_roundtrip_and_show_subprocess_protocol() {
    let mut fig = sample_figure();
    fig.set_size(1024, 600);

    let json = serde_json::to_string(&fig).expect("serialize figure");
    let back: Figure = serde_json::from_str(&json).expect("deserialize figure");
    assert_eq!(back.title, "Test Plot");
    assert_eq!(back.xlabel, "x");
    assert_eq!(back.ylabel, "y");
    assert_eq!((back.width, back.height), (1024, 600));
    assert_eq!(back.series.len(), 2);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let script = std::env::temp_dir().join("sciscript_mock_viewer_unit.sh");
        let dump = std::env::temp_dir().join("sciscript_mock_viewer_unit.json");
        let arg_file = std::env::temp_dir().join("sciscript_mock_viewer_unit.arg");
        let _ = fs::remove_file(&dump);
        let _ = fs::remove_file(&arg_file);

        fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '%s' \"$1\" > \"{}\"\nhead -n 1 > \"{}\"\n",
                arg_file.display(),
                dump.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        fig.show_with_bin(&script)
            .expect("show_with_bin should succeed with mock viewer");

        let subcmd = fs::read_to_string(&arg_file).unwrap();
        assert_eq!(subcmd, "__plot-viewer");
        let captured = fs::read_to_string(&dump).unwrap();
        let parsed: Figure = serde_json::from_str(&captured).unwrap();
        assert_eq!(parsed.title, "Test Plot");
        assert_eq!((parsed.width, parsed.height), (1024, 600));
        assert_eq!(parsed.series.len(), 2);

        let _ = fs::remove_file(&script);
        let _ = fs::remove_file(&dump);
        let _ = fs::remove_file(&arg_file);

        let slow_script = std::env::temp_dir().join("sciscript_mock_viewer_nonblock.sh");
        let nb_dump = std::env::temp_dir().join("sciscript_mock_viewer_nonblock.json");
        let _ = fs::remove_file(&nb_dump);
        fs::write(
            &slow_script,
            format!(
                "#!/bin/sh\nhead -n 1 > \"{}\"\nsleep 0.5\n",
                nb_dump.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&slow_script, fs::Permissions::from_mode(0o755)).unwrap();

        let start = std::time::Instant::now();
        fig.show_with_bin_and_block(&slow_script, false)
            .expect("non-blocking show should succeed");
        assert!(
            start.elapsed() < std::time::Duration::from_millis(400),
            "non-blocking show unexpectedly blocked for {:?}",
            start.elapsed()
        );

        wait_for_open_plots();
        assert!(
            start.elapsed() >= std::time::Duration::from_millis(400),
            "wait_for_open_plots returned too early: {:?}",
            start.elapsed()
        );
        let captured_nb = fs::read_to_string(&nb_dump).unwrap();
        let parsed_nb: Figure = serde_json::from_str(&captured_nb).unwrap();
        assert_eq!(parsed_nb.title, "Test Plot");

        let _ = fs::remove_file(&slow_script);
        let _ = fs::remove_file(&nb_dump);
    }
}

#[test]
fn open_plot_limit_enforces_cap_and_reaps_exited_children() {
    assert_eq!(DEFAULT_MAX_OPEN_PLOTS, 16);
    let mut open = Vec::new();

    #[cfg(unix)]
    {
        for _ in 0..2 {
            let child = Command::new("sleep")
                .arg("5")
                .spawn()
                .expect("spawn sleep");
            open.push(OpenPlotViewer {
                child,
                _stdin: None,
            });
        }

        let err = reap_and_check_open_plot_limit(&mut open, 2)
            .expect_err("should fail when open plot limit is reached");
        assert!(
            err.to_string().contains("too many open plot windows"),
            "unexpected error: {err}"
        );

        for viewer in &mut open {
            let _ = viewer.child.kill();
            let _ = viewer.child.wait();
        }
        reap_and_check_open_plot_limit(&mut open, 2)
            .expect("exited children should be reaped and free slots");
        assert!(open.is_empty());
    }
}

#[test]
fn size_clamping_palette_wrap_xml_escaping_and_c_abi() {
    let mut fig = Figure::new("A & B <test>");
    fig.set_size(10, 20);
    assert_eq!((fig.width, fig.height), (100, 100));

    for i in 0..8 {
        fig.add_line(&[0.0, 1.0], &[i as f64, (i + 1) as f64], format!("s{i}"));
    }
    assert_eq!(fig.series[0].color, fig.series[6].color);

    let html_path = std::env::temp_dir().join("sciscript_plot_escape.html");
    fig.save(&html_path).expect("save escaped html");
    let html = fs::read_to_string(&html_path).unwrap();
    let _ = fs::remove_file(&html_path);
    assert!(html.contains("<title>A &amp; B &lt;test&gt;</title>"));

    let t = sciscript_rt::sci_str_new(b"ABI".as_ptr(), 3);
    let xl = sciscript_rt::sci_str_new(b"t".as_ptr(), 1);
    let yl = sciscript_rt::sci_str_new(b"y".as_ptr(), 1);
    let lbl = sciscript_rt::sci_str_new(b"curve".as_ptr(), 5);
    let xv = SciVec::from_vec(vec![0.0, 1.0]);
    let yv = SciVec::from_vec(vec![1.0, 2.0]);
    let bad_ext = sciscript_rt::sci_str_new(b"/tmp/sciscript_bad.xyz".as_ptr(), 22);

    let f = sci_plot_new(std::ptr::null_mut());
    sci_plot_title(f, t);
    sci_plot_xlabel(f, xl);
    sci_plot_ylabel(f, yl);
    sci_plot_size(f, -10, 300);
    sci_plot_line(f, xv, yv, lbl);
    sci_plot_scatter(f, xv, yv, std::ptr::null_mut());
    sci_plot_legend(f);
    assert_eq!(sci_plot_axes(f), f);
    assert_eq!(sci_plot_save(f, bad_ext), -1);

    unsafe {
        assert_eq!((*f).title, "ABI");
        assert_eq!(((*f).width, (*f).height), (100, 300));
        assert_eq!((*f).series.len(), 2);
        drop(Box::from_raw(f));
        for s in [t, xl, yl, lbl, bad_ext] {
            drop(Box::from_raw(s));
        }
        drop(Box::from_raw(xv));
        drop(Box::from_raw(yv));
    }
}

#[test]
fn empty_figure_unlabeled_series_and_show_error_and_env_paths() {
    // 1. Completely empty figure (0 series) and all-NaN series still render valid SVG
    let empty_fig = Figure::new("");
    let svg_empty = empty_fig.render_svg();
    assert!(svg_empty.contains("<svg") && svg_empty.contains("</svg>"));

    let mut nan_fig = Figure::new("All NaN");
    nan_fig.add_line(&[f64::NAN, f64::INFINITY], &[1.0, 2.0], "");
    nan_fig.add_scatter(&[1.0, 2.0], &[3.0, 4.0], "");
    nan_fig.series[1].color = "not-a-hex-color".into();
    let svg_nan = nan_fig.render_svg();
    assert!(svg_nan.contains("<svg"));

    // 2. Non-existent viewer binary returns a clear spawn error
    let missing_bin = std::env::temp_dir().join("sciscript_definitely_missing_viewer_bin");
    let _ = fs::remove_file(&missing_bin);
    let err = empty_fig
        .show_with_bin(&missing_bin)
        .expect_err("missing viewer binary must fail");
    assert!(err.to_string().contains("failed to launch"));

    // 3. Viewer exiting non-zero returns an error, and `show()`/`sci_plot_show`/`sci_plot_wait_all` work via SCISCRIPT_BIN
    #[cfg(unix)]
    {
        use sciscript_plot::{sci_plot_show, sci_plot_wait_all};
        use std::os::unix::fs::PermissionsExt;

        let fail_viewer = std::env::temp_dir().join("sciscript_fail_viewer.sh");
        fs::write(&fail_viewer, "#!/bin/sh\nhead -n 1 >/dev/null\nexit 1\n").unwrap();
        fs::set_permissions(&fail_viewer, fs::Permissions::from_mode(0o755)).unwrap();
        let exit_err = empty_fig
            .show_with_bin(&fail_viewer)
            .expect_err("non-zero viewer exit must return Err");
        assert!(exit_err.to_string().contains("exited with status"));
        let _ = fs::remove_file(&fail_viewer);

        let ok_viewer = std::env::temp_dir().join("sciscript_env_ok_viewer.sh");
        fs::write(&ok_viewer, "#!/bin/sh\nhead -n 1 >/dev/null\n").unwrap();
        fs::set_permissions(&ok_viewer, fs::Permissions::from_mode(0o755)).unwrap();

        unsafe {
            std::env::set_var("SCISCRIPT_BIN", &ok_viewer);
            std::env::set_var("SCISCRIPT_MAX_PLOTS", "8");
        }
        empty_fig.show().expect("show() via SCISCRIPT_BIN should succeed");
        empty_fig
            .show_with_block(false)
            .expect("show_with_block(false) via SCISCRIPT_BIN should succeed");
        let raw_fig = Box::into_raw(Box::new(empty_fig.clone()));
        assert_eq!(sci_plot_show(raw_fig, 1), 0);
        assert_eq!(sci_plot_show(raw_fig, 0), 0);
        sci_plot_wait_all();

        unsafe {
            std::env::set_var("SCISCRIPT_BIN", &missing_bin);
        }
        assert_eq!(sci_plot_show(raw_fig, 1), -1);

        unsafe {
            std::env::remove_var("SCISCRIPT_BIN");
            std::env::remove_var("SCISCRIPT_MAX_PLOTS");
            drop(Box::from_raw(raw_fig));
        }
        let _ = fs::remove_file(&ok_viewer);

        // 4. Default PATH resolution when SCISCRIPT_BIN is unset
        let path_dir = std::env::temp_dir().join(format!("sciscript_plot_path_{}", std::process::id()));
        let _ = fs::remove_dir_all(&path_dir);
        fs::create_dir_all(&path_dir).unwrap();
        let path_viewer = path_dir.join("sciscript");
        fs::write(&path_viewer, "#!/bin/sh\nhead -n 1 >/dev/null\n").unwrap();
        fs::set_permissions(&path_viewer, fs::Permissions::from_mode(0o755)).unwrap();

        let prev_path = std::env::var_os("PATH");
        let new_path = match &prev_path {
            Some(p) => format!("{}:{}", path_dir.display(), p.to_string_lossy()),
            None => path_dir.display().to_string(),
        };
        unsafe {
            std::env::set_var("PATH", new_path);
        }
        empty_fig
            .show()
            .expect("show() should discover `sciscript` on PATH when SCISCRIPT_BIN is unset");
        unsafe {
            match prev_path {
                Some(p) => std::env::set_var("PATH", p),
                None => std::env::remove_var("PATH"),
            }
        }
        let _ = fs::remove_dir_all(&path_dir);
    }
}
