//! Structured compiler diagnostics with annotated source snippets.

use sciscript_span::{SourceMap, Span};
use std::fmt::Write;

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

#[derive(Clone, Debug)]
pub struct Label {
    pub span: Span,
    pub message: String,
    pub primary: bool,
}

#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: Option<&'static str>,
    pub message: String,
    pub labels: Vec<Label>,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            code: None,
            message: message.into(),
            labels: Vec::new(),
            help: None,
        }
    }

    pub fn warning(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            code: None,
            message: message.into(),
            labels: Vec::new(),
            help: None,
        }
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    pub fn with_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(Label {
            span,
            message: message.into(),
            primary: true,
        });
        self
    }

    pub fn with_secondary(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(Label {
            span,
            message: message.into(),
            primary: false,
        });
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    /// Render the diagnostic with Unicode box-drawing and line/column pointers.
    pub fn render(&self, sources: &SourceMap) -> String {
        let mut out = String::new();
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        };
        if let Some(code) = self.code {
            let _ = writeln!(out, "{sev}[{code}]: {}", self.message);
        } else {
            let _ = writeln!(out, "{sev}: {}", self.message);
        }

        for label in &self.labels {
            let file = sources.get(label.span.file);
            let start = file.line_col(label.span.start);
            let end = file.line_col(label.span.end.max(label.span.start + 1));
            let gutter_w = start.line.to_string().len().max(2);
            let pad = " ".repeat(gutter_w);
            let _ = writeln!(out, "{pad} ┌─ {}:{}:{}", file.name, start.line, start.col);
            let _ = writeln!(out, "{pad} │");
            let line_str = file.line_text(start.line);
            let _ = writeln!(out, "{:>width$} │ {line_str}", start.line, width = gutter_w);
            let caret_pad = " ".repeat(start.col.saturating_sub(1));
            let caret_len = if start.line == end.line {
                end.col.saturating_sub(start.col).max(1)
            } else {
                1
            };
            let marker = if label.primary { "^" } else { "-" }.repeat(caret_len);
            let _ = writeln!(out, "{pad} │ {caret_pad}{marker} {}", label.message);
        }

        if let Some(help) = &self.help {
            let _ = writeln!(out, "   = help: {help}");
        }
        out
    }
}

/// Collection of diagnostics accumulated during a compilation phase.
#[derive(Clone, Debug, Default)]
pub struct DiagBag {
    items: Vec<Diagnostic>,
}

impl DiagBag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, diag: Diagnostic) {
        self.items.push(diag);
    }

    pub fn extend(&mut self, other: DiagBag) {
        self.items.extend(other.items);
    }

    pub fn has_errors(&self) -> bool {
        self.items.iter().any(|d| d.severity == Severity::Error)
    }

    pub fn items(&self) -> &[Diagnostic] {
        &self.items
    }

    pub fn render_all(&self, sources: &SourceMap) -> String {
        self.items
            .iter()
            .map(|d| d.render(sources))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_pretty_unit_error() {
        let mut sm = SourceMap::new();
        let file = sm.add_file("osc.sci", "let x = 1.0 [m] + 2.0 [s]\n");
        let diag = Diagnostic::error("incompatible physical dimensions in addition")
            .with_code("E0201")
            .with_label(Span::new(file, 8, 25), "cannot add `float[m]` and `float[s]`")
            .with_help("dimensions must match when adding quantities");
        let rendered = diag.render(&sm);
        assert!(rendered.contains("error[E0201]"));
        assert!(rendered.contains("osc.sci:1:9"));
        assert!(rendered.contains("cannot add `float[m]` and `float[s]`"));
    }
}
