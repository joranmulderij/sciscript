// 2D scientific plotting powered by `ruviz` (`plot.figure`), supporting `.svg`, `.png`, `.pdf`, and `.html` export.

/// Opaque 2D scientific figure handle backed by `ruviz`.
pub extern type Figure

/// Opaque 2D plotting axes handle backed by `ruviz`.
pub extern type Axes

extern "C" fn sci_plot_new(title: str) -> Figure
extern "C" fn sci_plot_title(fig: Figure, title: str)
extern "C" fn sci_plot_xlabel(fig: Figure, label: str)
extern "C" fn sci_plot_ylabel(fig: Figure, label: str)
extern "C" fn sci_plot_line(fig: Figure, x: Vec<float, ?>, y: Vec<float, ?>, label: str)
extern "C" fn sci_plot_scatter(fig: Figure, x: Vec<float, ?>, y: Vec<float, ?>, label: str)
extern "C" fn sci_plot_size(fig: Figure, width: int, height: int)
extern "C" fn sci_plot_legend(fig: Figure)
extern "C" fn sci_plot_axes(fig: Figure) -> Axes
extern "C" fn sci_plot_show(fig: Figure, block: bool) -> int
extern "C" fn sci_plot_save(fig: Figure, path: str) -> int

@link_name("sci_plot_title")
extern "C" fn sci_axes_title(ax: Axes, title: str)
@link_name("sci_plot_xlabel")
extern "C" fn sci_axes_xlabel(ax: Axes, label: str)
@link_name("sci_plot_ylabel")
extern "C" fn sci_axes_ylabel(ax: Axes, label: str)
@link_name("sci_plot_line")
extern "C" fn sci_axes_line(ax: Axes, x: Vec<float, ?>, y: Vec<float, ?>, label: str)
@link_name("sci_plot_scatter")
extern "C" fn sci_axes_scatter(ax: Axes, x: Vec<float, ?>, y: Vec<float, ?>, label: str)
@link_name("sci_plot_size")
extern "C" fn sci_axes_size(ax: Axes, width: int, height: int)
@link_name("sci_plot_legend")
extern "C" fn sci_axes_legend(ax: Axes)
@link_name("sci_plot_show")
extern "C" fn sci_axes_show(ax: Axes, block: bool) -> int
@link_name("sci_plot_save")
extern "C" fn sci_axes_save(ax: Axes, path: str) -> int

/// Creates a 2D scientific figure powered by `ruviz` (exportable to `.svg`, `.png`, `.pdf`, or `.html`).
pub fn figure(title: str = "", width: int = 800, height: int = 500) -> Figure {
    let fig = sci_plot_new(title)
    sci_plot_size(fig, width, height)
    fig
}

impl Figure {
    /// Adds a 2D line series to the figure.
    pub fn line(self, x: Vec<float, ?>, y: Vec<float, ?>, label: str = "") {
        sci_plot_line(self, x, y, label)
    }

    /// Adds a 2D scatter plot series to the figure.
    pub fn scatter(self, x: Vec<float, ?>, y: Vec<float, ?>, label: str = "") {
        sci_plot_scatter(self, x, y, label)
    }

    /// Sets the x-axis label text.
    pub fn xlabel(self, label: str) {
        sci_plot_xlabel(self, label)
    }

    /// Sets the y-axis label text.
    pub fn ylabel(self, label: str) {
        sci_plot_ylabel(self, label)
    }

    /// Sets the figure title.
    pub fn title(self, title: str) {
        sci_plot_title(self, title)
    }

    /// Displays the plot legend for labeled series.
    pub fn legend(self) {
        sci_plot_legend(self)
    }

    /// Sets the output image dimensions in pixels (`width`, `height`, minimum 64×64).
    pub fn size(self, width: int, height: int) {
        sci_plot_size(self, width, height)
    }

    /// Opens an interactive plot window (zoom, pan, box-zoom, Esc reset, Cmd/Ctrl+S save PNG) using `sciscript`. Defaults to blocking (`block: true`); pass `false` to return immediately. Open windows are waited on when the script ends and close if the parent process is killed.
    pub fn show(self, block: bool = true) {
        let _ = sci_plot_show(self, block)
    }

    /// Renders and saves the figure to disk. Output format is chosen by extension: `.svg`, `.png`, `.pdf`, or `.html`.
    pub fn save(self, path: str) {
        let _ = sci_plot_save(self, path)
    }

    /// Returns the plotting axes handle for this figure.
    pub fn axes(self) -> Axes {
        sci_plot_axes(self)
    }
}

impl Axes {
    /// Adds a 2D line series to the axes.
    pub fn line(self, x: Vec<float, ?>, y: Vec<float, ?>, label: str = "") {
        sci_axes_line(self, x, y, label)
    }

    /// Adds a 2D scatter plot series to the axes.
    pub fn scatter(self, x: Vec<float, ?>, y: Vec<float, ?>, label: str = "") {
        sci_axes_scatter(self, x, y, label)
    }

    /// Sets the x-axis label text.
    pub fn xlabel(self, label: str) {
        sci_axes_xlabel(self, label)
    }

    /// Sets the y-axis label text.
    pub fn ylabel(self, label: str) {
        sci_axes_ylabel(self, label)
    }

    /// Sets the axes title.
    pub fn title(self, title: str) {
        sci_axes_title(self, title)
    }

    /// Displays the plot legend for labeled series.
    pub fn legend(self) {
        sci_axes_legend(self)
    }

    /// Sets the output image dimensions in pixels (`width`, `height`, minimum 64×64).
    pub fn size(self, width: int, height: int) {
        sci_axes_size(self, width, height)
    }

    /// Opens an interactive plot window (zoom, pan, box-zoom, Esc reset, Cmd/Ctrl+S save PNG) using `sciscript`. Defaults to blocking (`block: true`); pass `false` to return immediately. Open windows are waited on when the script ends and close if the parent process is killed.
    pub fn show(self, block: bool = true) {
        let _ = sci_axes_show(self, block)
    }

    /// Renders and saves the figure to disk. Output format is chosen by extension: `.svg`, `.png`, `.pdf`, or `.html`.
    pub fn save(self, path: str) {
        let _ = sci_axes_save(self, path)
    }
}
