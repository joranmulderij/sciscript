//! Pure-Rust scientific plotting engine for SciScript (`std.plot`) powered by `ruviz`.
//!
//! Supports SVG, PNG, PDF, and standalone HTML export from a single `ruviz` plotting pipeline.

use ruviz::prelude::{Color, Plot};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Mutex;

pub const DEFAULT_WIDTH: u32 = 800;
pub const DEFAULT_HEIGHT: u32 = 500;
pub const DEFAULT_MAX_OPEN_PLOTS: usize = 16;

#[doc(hidden)]
pub struct OpenPlotViewer {
    pub child: Child,
    /// Kept open for the lifetime of the parent; EOF signals the viewer to exit
    /// if the parent is killed or crashes (including `SIGKILL`).
    pub _stdin: Option<ChildStdin>,
}

static OPEN_PLOT_VIEWERS: Mutex<Vec<OpenPlotViewer>> = Mutex::new(Vec::new());

const PALETTE: &[&str] = &[
    "#0284c7", "#e11d48", "#0d9488", "#d97706", "#7c3aed", "#16a34a",
];

#[derive(Copy, Clone, Eq, PartialEq, Debug, Serialize, Deserialize)]
pub enum PlotKind {
    Line,
    Scatter,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlotSeries {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub label: String,
    pub kind: PlotKind,
    pub color: String,
}

/// 2D scientific figure rendered via `ruviz` to SVG, PNG, PDF, standalone HTML, or an interactive window.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Figure {
    pub title: String,
    pub xlabel: String,
    pub ylabel: String,
    pub width: u32,
    pub height: u32,
    pub series: Vec<PlotSeries>,
}

impl Default for Figure {
    fn default() -> Self {
        Self {
            title: String::new(),
            xlabel: String::new(),
            ylabel: String::new(),
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            series: Vec::new(),
        }
    }
}

impl Figure {
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            ..Self::default()
        }
    }

    pub fn set_size(&mut self, width: u32, height: u32) {
        self.width = width.max(100);
        self.height = height.max(100);
    }

    pub fn set_xlabel(&mut self, label: impl Into<String>) {
        self.xlabel = label.into();
    }

    pub fn set_ylabel(&mut self, label: impl Into<String>) {
        self.ylabel = label.into();
    }

    pub fn add_line(&mut self, x: &[f64], y: &[f64], label: impl Into<String>) {
        let color = PALETTE[self.series.len() % PALETTE.len()].to_string();
        self.series.push(PlotSeries {
            x: x.to_vec(),
            y: y.to_vec(),
            label: label.into(),
            kind: PlotKind::Line,
            color,
        });
    }

    pub fn add_scatter(&mut self, x: &[f64], y: &[f64], label: impl Into<String>) {
        let color = PALETTE[self.series.len() % PALETTE.len()].to_string();
        self.series.push(PlotSeries {
            x: x.to_vec(),
            y: y.to_vec(),
            label: label.into(),
            kind: PlotKind::Scatter,
            color,
        });
    }

    fn build_plot(&self) -> Plot {
        let mut plot = Plot::new().size_px(self.width, self.height);

        if !self.title.is_empty() {
            plot = plot.title(&self.title);
        }
        if !self.xlabel.is_empty() {
            plot = plot.xlabel(&self.xlabel);
        }
        if !self.ylabel.is_empty() {
            plot = plot.ylabel(&self.ylabel);
        }

        let mut has_labels = false;
        let mut added_any = false;

        for s in &self.series {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for (&vx, &vy) in s.x.iter().zip(s.y.iter()) {
                if vx.is_finite() && vy.is_finite() {
                    xs.push(vx);
                    ys.push(vy);
                }
            }
            if xs.is_empty() {
                continue;
            }
            added_any = true;
            let color = Color::from_hex(&s.color)
                .unwrap_or_else(|_| Color::from_hex("#0284c7").unwrap());

            plot = match s.kind {
                PlotKind::Line => {
                    let mut b = plot.line(&xs, &ys).color(color);
                    if !s.label.is_empty() {
                        has_labels = true;
                        b = b.label(&s.label);
                    }
                    b.into()
                }
                PlotKind::Scatter => {
                    let mut b = plot.scatter(&xs, &ys).color(color);
                    if !s.label.is_empty() {
                        has_labels = true;
                        b = b.label(&s.label);
                    }
                    b.into()
                }
            };
        }

        // Ensure an empty/all-non-finite figure still renders a valid coordinate frame
        if !added_any {
            plot = plot.scatter(&[0.0], &[0.0]).color(Color::TRANSPARENT).into();
        }

        if has_labels {
            plot = plot.legend_best();
        }

        plot
    }

    /// Render the figure to an SVG string.
    pub fn render_svg(&self) -> String {
        self.build_plot()
            .render_to_svg()
            .unwrap_or_else(|_| String::new())
    }

    /// Save the figure as an SVG file.
    pub fn save_svg(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.build_plot()
            .export_svg(path)
            .map_err(|e| io::Error::other(format!("failed to render SVG plot: {e}")))
    }

    /// Save the figure as a PNG file.
    pub fn save_png(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.build_plot()
            .save(path)
            .map_err(|e| io::Error::other(format!("failed to render PNG plot: {e}")))
    }

    /// Save the figure as a PDF file.
    pub fn save_pdf(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.build_plot()
            .save_pdf(path)
            .map_err(|e| io::Error::other(format!("failed to render PDF plot: {e}")))
    }

    /// Open an interactive `ruviz` window directly in this process (used by `sciscript __plot-viewer`).
    #[cfg(feature = "interactive")]
    pub fn show_window(&self) -> io::Result<()> {
        let plot = self.build_plot();
        let title = if self.title.is_empty() {
            "SciScript Plot"
        } else {
            &self.title
        };
        let window = pollster::block_on(
            ruviz::interactive::InteractiveWindowBuilder::new()
                .title(title)
                .size(self.width, self.height)
                .build(plot.clone()),
        )
        .map_err(|e| io::Error::other(format!("failed to create interactive plot window: {e}")))?;

        window
            .run(plot)
            .map_err(|e| io::Error::other(format!("interactive plot window failed: {e}")))
    }

    /// Open an interactive plot window by spawning `sciscript __plot-viewer` (blocking).
    ///
    /// Resolves the `sciscript` binary from:
    /// 1. `SCISCRIPT_BIN` environment variable (if set),
    /// 2. the current executable when running inside `sciscript` (JIT/REPL/test),
    /// 3. `sciscript` on `PATH`.
    pub fn show(&self) -> io::Result<()> {
        self.show_with_block(true)
    }

    /// Open an interactive plot window by spawning `sciscript __plot-viewer`.
    ///
    /// When `block` is `true`, waits until the viewer window is closed.
    /// When `block` is `false`, returns immediately after sending the figure payload.
    /// Open viewers are tracked per process, waited on at script exit via
    /// [`wait_for_open_plots`], and receive EOF on `stdin` if the parent dies.
    pub fn show_with_block(&self, block: bool) -> io::Result<()> {
        let bin = resolve_sciscript_bin();
        self.show_with_bin_and_block(&bin, block)
    }

    /// Open an interactive plot window by spawning `<bin> __plot-viewer` and piping JSON to stdin (blocking).
    pub fn show_with_bin(&self, bin: &Path) -> io::Result<()> {
        self.show_with_bin_and_block(bin, true)
    }

    /// Open an interactive plot window by spawning `<bin> __plot-viewer` and piping a
    /// newline-terminated JSON payload to stdin.
    ///
    /// The write end of `stdin` is kept open while the viewer is alive so the viewer
    /// detects parent exit/death (including `SIGKILL`) via EOF.
    ///
    /// When `block` is `false`, skips `child.wait()` so the caller returns immediately.
    /// Non-blocking viewers are tracked per process (default cap: 16, overridable via
    /// `SCISCRIPT_MAX_PLOTS`) and exited viewers are reaped via `try_wait()`.
    pub fn show_with_bin_and_block(&self, bin: &Path, block: bool) -> io::Result<()> {
        if !block {
            let mut open = OPEN_PLOT_VIEWERS
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            reap_and_check_open_plot_limit(&mut open, max_open_plots())?;
        }

        let mut payload = serde_json::to_vec(self)
            .map_err(|e| io::Error::other(format!("failed to serialize figure: {e}")))?;
        payload.push(b'\n');

        let mut child = Command::new(bin)
            .arg("__plot-viewer")
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "failed to launch `{}` for `fig.show()`: {e} (ensure `sciscript` is on PATH or set `SCISCRIPT_BIN`)",
                        bin.display()
                    ),
                )
            })?;

        let mut stdin = child.stdin.take();
        if let Some(ref mut s) = stdin {
            s.write_all(&payload)?;
            s.flush()?;
        }

        if block {
            let status = child.wait()?;
            drop(stdin);
            if !status.success() {
                return Err(io::Error::other(format!(
                    "plot viewer exited with status {status}"
                )));
            }
        } else {
            sciscript_rt::register_exit_hook(wait_for_open_plots);
            let mut open = OPEN_PLOT_VIEWERS
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            open.push(OpenPlotViewer {
                child,
                _stdin: stdin,
            });
        }
        Ok(())
    }

    /// Save the figure, choosing format by file extension (`.png`, `.svg`, `.pdf`, or `.html`).
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());

        match ext.as_deref() {
            Some("png") => self.save_png(path),
            Some("svg") => self.save_svg(path),
            Some("pdf") => self.save_pdf(path),
            Some("html") | Some("htm") => {
                let svg = self
                    .build_plot()
                    .render_to_svg()
                    .map_err(|e| io::Error::other(format!("failed to render SVG plot: {e}")))?;
                let content = format!(
                    "<!DOCTYPE html><html><head><meta charset='utf-8'><title>{}</title></head>\
                     <body style='margin:0;display:grid;place-items:center;min-height:100vh;background:#f8fafc;'>{svg}</body></html>",
                    escape_xml(&self.title)
                );
                fs::write(path, content)
            }
            other => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "unsupported plot file extension {:?} for `{}` (supported: .svg, .png, .pdf, .html)",
                    other.unwrap_or(""),
                    path.display()
                ),
            )),
        }
    }
}

/// Wait until all open non-blocking plot viewer windows have closed.
///
/// Each viewer's `stdin` pipe stays open while waiting, so if the parent process
/// is killed (including `SIGKILL`), the OS closes the pipe and the viewer exits.
pub fn wait_for_open_plots() {
    loop {
        let viewers = {
            let mut open = OPEN_PLOT_VIEWERS
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if open.is_empty() {
                break;
            }
            std::mem::take(&mut *open)
        };
        for mut viewer in viewers {
            let _ = viewer.child.wait();
            drop(viewer._stdin);
        }
    }
}

fn max_open_plots() -> usize {
    std::env::var("SCISCRIPT_MAX_PLOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_OPEN_PLOTS)
}

#[doc(hidden)]
pub fn reap_and_check_open_plot_limit(open: &mut Vec<OpenPlotViewer>, limit: usize) -> io::Result<()> {
    open.retain_mut(|v| matches!(v.child.try_wait(), Ok(None)));
    if open.len() >= limit {
        return Err(io::Error::other(format!(
            "too many open plot windows (limit {limit}); close an existing window or set `SCISCRIPT_MAX_PLOTS`"
        )));
    }
    Ok(())
}

fn resolve_sciscript_bin() -> PathBuf {
    if let Ok(explicit) = std::env::var("SCISCRIPT_BIN") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if exe
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|stem| stem == "sciscript")
        {
            return exe;
        }
    }
    PathBuf::from("sciscript")
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

// ============================================================================
// C ABI Exports & JIT Symbol Table (`stdlib/plot/plot.sci`)
// ============================================================================

use sciscript_rt::{SciStr, SciVec};

unsafe fn sci_str_as_str<'a>(s: *mut SciStr) -> &'a str {
    if s.is_null() {
        ""
    } else {
        unsafe { (&*s).as_str() }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_new(title: *mut SciStr) -> *mut Figure {
    let title = unsafe { sci_str_as_str(title) };
    Box::into_raw(Box::new(Figure::new(title)))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_title(fig: *mut Figure, title: *mut SciStr) {
    if fig.is_null() {
        return;
    }
    let f = unsafe { &mut *fig };
    f.title = unsafe { sci_str_as_str(title) }.to_owned();
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_xlabel(fig: *mut Figure, label: *mut SciStr) {
    if fig.is_null() {
        return;
    }
    let f = unsafe { &mut *fig };
    f.set_xlabel(unsafe { sci_str_as_str(label) });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_ylabel(fig: *mut Figure, label: *mut SciStr) {
    if fig.is_null() {
        return;
    }
    let f = unsafe { &mut *fig };
    f.set_ylabel(unsafe { sci_str_as_str(label) });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_line(
    fig: *mut Figure,
    x: *mut SciVec,
    y: *mut SciVec,
    label: *mut SciStr,
) {
    if fig.is_null() || x.is_null() || y.is_null() {
        return;
    }
    let f = unsafe { &mut *fig };
    let (sx, sy) = unsafe { ((*x).as_slice(), (*y).as_slice()) };
    f.add_line(sx, sy, unsafe { sci_str_as_str(label) });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_scatter(
    fig: *mut Figure,
    x: *mut SciVec,
    y: *mut SciVec,
    label: *mut SciStr,
) {
    if fig.is_null() || x.is_null() || y.is_null() {
        return;
    }
    let f = unsafe { &mut *fig };
    let (sx, sy) = unsafe { ((*x).as_slice(), (*y).as_slice()) };
    f.add_scatter(sx, sy, unsafe { sci_str_as_str(label) });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_size(fig: *mut Figure, width: i64, height: i64) {
    if fig.is_null() {
        return;
    }
    let f = unsafe { &mut *fig };
    f.set_size(width.max(0) as u32, height.max(0) as u32);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_legend(_fig: *mut Figure) {
    // Legend is automatically rendered by `ruviz` when series carry labels.
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_axes(fig: *mut Figure) -> *mut Figure {
    fig
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_show(fig: *mut Figure, block: u8) -> i64 {
    if fig.is_null() {
        return -1;
    }
    let f = unsafe { &*fig };
    match f.show_with_block(block != 0) {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("error: failed to show plot: {e}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_wait_all() {
    wait_for_open_plots();
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_save(fig: *mut Figure, path: *mut SciStr) -> i64 {
    if fig.is_null() {
        return -1;
    }
    let f = unsafe { &*fig };
    let path = unsafe { sci_str_as_str(path) };
    match f.save(path) {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("error: failed to save plot `{path}`: {e}");
            -1
        }
    }
}

pub fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_plot_new", sci_plot_new as *const u8),
        ("sci_plot_title", sci_plot_title as *const u8),
        ("sci_plot_xlabel", sci_plot_xlabel as *const u8),
        ("sci_plot_ylabel", sci_plot_ylabel as *const u8),
        ("sci_plot_line", sci_plot_line as *const u8),
        ("sci_plot_scatter", sci_plot_scatter as *const u8),
        ("sci_plot_size", sci_plot_size as *const u8),
        ("sci_plot_legend", sci_plot_legend as *const u8),
        ("sci_plot_axes", sci_plot_axes as *const u8),
        ("sci_plot_show", sci_plot_show as *const u8),
        ("sci_plot_wait_all", sci_plot_wait_all as *const u8),
        ("sci_plot_save", sci_plot_save as *const u8),
    ]
}
