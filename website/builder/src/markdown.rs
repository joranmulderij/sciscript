use std::collections::HashMap;

use crate::highlight::render_code_block;
use crate::model::{DocFrontmatter, TocEntry};
use crate::template::escape_html;

pub struct RenderedMarkdown {
    pub html: String,
    pub toc: Vec<TocEntry>,
    pub plain_text: String,
}

/// Split `--- ... ---` (or `+++ ... +++`) TOML frontmatter from a Markdown document.
pub fn parse_frontmatter(raw: &str) -> Result<(DocFrontmatter, &str), String> {
    let trimmed = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let (after_open, close_marker) = if let Some(rest) = trimmed
        .strip_prefix("---\n")
        .or_else(|| trimmed.strip_prefix("---\r\n"))
    {
        (rest, "\n---")
    } else if let Some(rest) = trimmed
        .strip_prefix("+++\n")
        .or_else(|| trimmed.strip_prefix("+++\r\n"))
    {
        (rest, "\n+++")
    } else {
        return Err("missing opening `---` frontmatter".to_string());
    };
    let Some(end_idx) = after_open.find(close_marker) else {
        return Err(format!("missing closing `{}` frontmatter", close_marker.trim()));
    };
    let toml_src = &after_open[..end_idx];
    let body = &after_open[end_idx + close_marker.len()..];
    let body = body.trim_start_matches(['\r', '\n']);

    let fm: DocFrontmatter =
        toml::from_str(toml_src).map_err(|e| format!("invalid TOML frontmatter: {e}"))?;
    Ok((fm, body))
}

pub fn render_markdown(md: &str) -> RenderedMarkdown {
    let mut ctx = MdContext::default();
    let html = ctx.render_blocks(md);
    RenderedMarkdown {
        html,
        toc: ctx.toc,
        plain_text: ctx.plain_text,
    }
}

#[derive(Default)]
struct MdContext {
    toc: Vec<TocEntry>,
    slug_counts: HashMap<String, usize>,
    plain_text: String,
}

impl MdContext {
    fn unique_slug(&mut self, text: &str) -> String {
        let base = slugify(text);
        let count = self.slug_counts.entry(base.clone()).or_insert(0);
        *count += 1;
        if *count == 1 {
            base
        } else {
            format!("{base}-{}", *count)
        }
    }

    fn push_search_text(&mut self, text: &str) {
        if !self.plain_text.is_empty() {
            self.plain_text.push(' ');
        }
        self.plain_text.push_str(text.trim());
    }

    fn render_blocks(&mut self, input: &str) -> String {
        let lines: Vec<&str> = input.lines().collect();
        let mut out = String::with_capacity(input.len() * 2);
        let mut i = 0;

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.is_empty() {
                i += 1;
                continue;
            }

            // Fenced code block: ```lang [title="..."]
            if trimmed.starts_with("```") {
                let info = trimmed.trim_start_matches('`').trim();
                let (lang, title) = parse_fence_info(info);
                i += 1;
                let mut code = String::new();
                while i < lines.len() && !lines[i].trim().starts_with("```") {
                    code.push_str(lines[i]);
                    code.push('\n');
                    i += 1;
                }
                if i < lines.len() {
                    i += 1;
                }
                out.push_str(&render_code_block(&code, lang, title.as_deref()));
                out.push('\n');
                continue;
            }

            // Semantic callout container: :::tip Title ... :::
            if let Some(rest) = trimmed.strip_prefix(":::") {
                let header = rest.trim();
                if !header.is_empty() {
                    let mut parts = header.splitn(2, char::is_whitespace);
                    let kind = parts.next().unwrap_or("info").to_lowercase();
                    let title = parts.next().map(str::trim).unwrap_or("");
                    let class = match kind.as_str() {
                        "tip" => "callout tip",
                        "warn" | "warning" => "callout warn",
                        _ => "callout",
                    };
                    let default_title = match kind.as_str() {
                        "tip" => "Tip",
                        "warn" | "warning" => "Note",
                        "note" => "Note",
                        _ => "Info",
                    };
                    let display_title = if title.is_empty() { default_title } else { title };
                    i += 1;
                    let mut inner = String::new();
                    while i < lines.len() && lines[i].trim() != ":::" {
                        inner.push_str(lines[i]);
                        inner.push('\n');
                        i += 1;
                    }
                    if i < lines.len() {
                        i += 1;
                    }
                    let body_html = self.render_blocks(&inner);
                    out.push_str(&format!(
                        "<div class=\"{class}\"><div class=\"callout-title\">{}</div>{}</div>\n",
                        escape_html(display_title),
                        body_html
                    ));
                    continue;
                }
            }

            // Horizontal rule
            if trimmed == "---" || trimmed == "***" || trimmed == "___" {
                out.push_str("<hr />\n");
                i += 1;
                continue;
            }

            // Headings
            if trimmed.starts_with('#') {
                let level = trimmed.chars().take_while(|&c| c == '#').count();
                if (1..=4).contains(&level)
                    && trimmed.as_bytes().get(level).is_some_and(|&b| b == b' ')
                {
                    let heading_raw = trimmed[level..].trim();
                    let plain = strip_inline_md(heading_raw);
                    let id = self.unique_slug(&plain);
                    if level == 2 || level == 3 {
                        self.toc.push(TocEntry {
                            level: level as u8,
                            id: id.clone(),
                            text: plain.clone(),
                        });
                    }
                    self.push_search_text(&plain);
                    let rendered = render_inline(heading_raw);
                    out.push_str(&format!(
                        "<h{level} id=\"{id}\">{rendered}<a class=\"heading-anchor\" href=\"#{id}\" aria-label=\"Link to section\">#</a></h{level}>\n"
                    ));
                    i += 1;
                    continue;
                }
            }

            // Pipe table
            if trimmed.starts_with('|')
                && i + 1 < lines.len()
                && is_table_separator(lines[i + 1].trim())
            {
                let headers = split_table_row(trimmed);
                i += 2; // skip header + separator
                let mut rows = Vec::new();
                while i < lines.len() && lines[i].trim().starts_with('|') {
                    rows.push(split_table_row(lines[i].trim()));
                    i += 1;
                }
                out.push_str("<div class=\"table-wrap\"><table><thead><tr>");
                for h in &headers {
                    self.push_search_text(&strip_inline_md(h));
                    out.push_str(&format!("<th>{}</th>", render_inline(h)));
                }
                out.push_str("</tr></thead><tbody>");
                for row in &rows {
                    out.push_str("<tr>");
                    for cell in row {
                        self.push_search_text(&strip_inline_md(cell));
                        out.push_str(&format!("<td>{}</td>", render_inline(cell)));
                    }
                    out.push_str("</tr>");
                }
                out.push_str("</tbody></table></div>\n");
                continue;
            }

            // Blockquote
            if trimmed.starts_with('>') {
                let mut quote = String::new();
                while i < lines.len() && lines[i].trim_start().starts_with('>') {
                    let s = lines[i].trim_start();
                    let stripped = s.strip_prefix("> ").or_else(|| s.strip_prefix('>')).unwrap_or("");
                    quote.push_str(stripped);
                    quote.push('\n');
                    i += 1;
                }
                let inner = self.render_blocks(&quote);
                out.push_str(&format!("<blockquote>{inner}</blockquote>\n"));
                continue;
            }

            // Unordered list
            if is_ul_item(line) {
                let (list_html, next_i) = self.render_list(&lines, i, false);
                out.push_str(&list_html);
                out.push('\n');
                i = next_i;
                continue;
            }

            // Ordered list
            if is_ol_item(line) {
                let (list_html, next_i) = self.render_list(&lines, i, true);
                out.push_str(&list_html);
                out.push('\n');
                i = next_i;
                continue;
            }

            // Paragraph
            let mut para_lines = Vec::new();
            while i < lines.len() {
                let l = lines[i];
                let t = l.trim();
                if t.is_empty()
                    || t.starts_with("```")
                    || t.starts_with(":::")
                    || t.starts_with('#')
                    || t.starts_with('>')
                    || t == "---"
                    || t == "***"
                    || (t.starts_with('|')
                        && i + 1 < lines.len()
                        && is_table_separator(lines[i + 1].trim()))
                    || is_ul_item(l)
                    || is_ol_item(l)
                {
                    break;
                }
                para_lines.push(t);
                i += 1;
            }
            let para = para_lines.join(" ");
            self.push_search_text(&strip_inline_md(&para));
            out.push_str(&format!("<p>{}</p>\n", render_inline(&para)));
        }

        out
    }

    fn render_list(&mut self, lines: &[&str], start: usize, ordered: bool) -> (String, usize) {
        let tag = if ordered { "ol" } else { "ul" };
        let base_indent = leading_spaces(lines[start]);
        let mut out = format!("<{tag}>");
        let mut i = start;

        while i < lines.len() {
            let line = lines[i];
            if line.trim().is_empty() {
                // Stop list on blank line unless the next non-blank line continues same-level list
                if i + 1 < lines.len()
                    && leading_spaces(lines[i + 1]) == base_indent
                    && ((ordered && is_ol_item(lines[i + 1]))
                        || (!ordered && is_ul_item(lines[i + 1])))
                {
                    i += 1;
                    continue;
                }
                break;
            }

            let indent = leading_spaces(line);
            if indent < base_indent {
                break;
            }
            let matches_kind = if ordered {
                is_ol_item(line)
            } else {
                is_ul_item(line)
            };
            if indent == base_indent && !matches_kind {
                break;
            }

            let content = strip_list_marker(line, ordered);
            let mut item_text = content.to_string();
            i += 1;

            let mut nested_html = String::new();
            while i < lines.len() {
                let next = lines[i];
                if next.trim().is_empty() {
                    break;
                }
                let next_indent = leading_spaces(next);
                if next_indent > base_indent {
                    if is_ul_item(next) {
                        let (sub, ni) = self.render_list(lines, i, false);
                        nested_html.push_str(&sub);
                        i = ni;
                        continue;
                    } else if is_ol_item(next) {
                        let (sub, ni) = self.render_list(lines, i, true);
                        nested_html.push_str(&sub);
                        i = ni;
                        continue;
                    } else {
                        item_text.push(' ');
                        item_text.push_str(next.trim());
                        i += 1;
                        continue;
                    }
                }
                break;
            }

            self.push_search_text(&strip_inline_md(&item_text));
            out.push_str(&format!(
                "<li>{}{}</li>",
                render_inline(&item_text),
                nested_html
            ));
        }

        out.push_str(&format!("</{tag}>"));
        (out, i)
    }
}

fn parse_fence_info(info: &str) -> (&str, Option<String>) {
    let mut parts = info.splitn(2, char::is_whitespace);
    let lang = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("").trim();
    if let Some(after) = rest.strip_prefix("title=\"") {
        if let Some(end) = after.find('"') {
            return (lang, Some(after[..end].to_string()));
        }
    }
    if !rest.is_empty() {
        return (lang, Some(rest.trim_matches('"').to_string()));
    }
    (lang, None)
}

fn leading_spaces(line: &str) -> usize {
    line.chars().take_while(|&c| c == ' ').count()
}

fn is_ul_item(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("- ") || t.starts_with("* ")
}

fn is_ol_item(line: &str) -> bool {
    let t = line.trim_start();
    let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
    digits > 0 && t[digits..].starts_with(". ")
}

fn strip_list_marker(line: &str, ordered: bool) -> &str {
    let t = line.trim_start();
    if ordered {
        let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
        t[digits + 2..].trim()
    } else {
        t[2..].trim()
    }
}

fn is_table_separator(line: &str) -> bool {
    if !line.starts_with('|') {
        return false;
    }
    let cells = split_table_row(line);
    !cells.is_empty()
        && cells.iter().all(|c| {
            let s = c.trim();
            !s.is_empty() && s.chars().all(|ch| ch == '-' || ch == ':' || ch == ' ')
        })
}

fn split_table_row(line: &str) -> Vec<String> {
    let trimmed = line.trim().trim_start_matches('|').trim_end_matches('|');
    let mut cells = Vec::new();
    let mut current = String::new();
    let mut in_code = false;
    let mut chars = trimmed.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&'|') = chars.peek() {
                chars.next();
                current.push('|');
                continue;
            }
            current.push(c);
        } else if c == '`' {
            in_code = !in_code;
            current.push(c);
        } else if c == '|' && !in_code {
            cells.push(current.trim().to_string());
            current.clear();
        } else {
            current.push(c);
        }
    }
    cells.push(current.trim().to_string());
    cells
}

/// Render inline Markdown (`code`, `**bold**`, `*italic*`, `[link](url)`, `![alt](src)`).
pub fn render_inline(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 32);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        // Backslash escape
        if chars[i] == '\\' && i + 1 < chars.len() {
            let next = chars[i + 1];
            if matches!(next, '\\' | '`' | '*' | '_' | '[' | ']' | '(' | ')' | '|' | '~') {
                out.push_str(&escape_html(&next.to_string()));
                i += 2;
                continue;
            }
        }

        // Inline code: `...` (or ``...``)
        if chars[i] == '`' {
            let mut ticks = 0;
            while i + ticks < chars.len() && chars[i + ticks] == '`' {
                ticks += 1;
            }
            let content_start = i + ticks;
            if let Some(end_pos) = find_closing_ticks(&chars, content_start, ticks) {
                let raw: String = chars[content_start..end_pos].iter().collect();
                let cleaned = if ticks > 1 && raw.starts_with(' ') && raw.ends_with(' ') {
                    &raw[1..raw.len() - 1]
                } else {
                    raw.as_str()
                };
                out.push_str("<code>");
                out.push_str(&escape_html(cleaned));
                out.push_str("</code>");
                i = end_pos + ticks;
                continue;
            }
        }

        // Image: ![alt](src)
        if chars[i] == '!' && i + 1 < chars.len() && chars[i + 1] == '[' {
            if let Some((alt, src, next_i)) = parse_link(&chars, i + 1) {
                out.push_str(&format!(
                    "<img src=\"{}\" alt=\"{}\" />",
                    escape_html(&src),
                    escape_html(&alt)
                ));
                i = next_i;
                continue;
            }
        }

        // Link: [label](href)
        if chars[i] == '[' {
            if let Some((label, href, next_i)) = parse_link(&chars, i) {
                out.push_str(&format!(
                    "<a href=\"{}\">{}</a>",
                    escape_html(&href),
                    render_inline(&label)
                ));
                i = next_i;
                continue;
            }
        }

        // Bold: **...**
        if chars[i] == '*' && i + 1 < chars.len() && chars[i + 1] == '*' {
            if let Some(end_pos) = find_double_delim(&chars, i + 2, '*') {
                let inner: String = chars[i + 2..end_pos].iter().collect();
                out.push_str("<strong>");
                out.push_str(&render_inline(&inner));
                out.push_str("</strong>");
                i = end_pos + 2;
                continue;
            }
        }

        // Italic: *...*
        if chars[i] == '*' {
            if let Some(end_pos) = find_single_delim(&chars, i + 1, '*') {
                let inner: String = chars[i + 1..end_pos].iter().collect();
                out.push_str("<em>");
                out.push_str(&render_inline(&inner));
                out.push_str("</em>");
                i = end_pos + 1;
                continue;
            }
        }

        out.push_str(&escape_html(&chars[i].to_string()));
        i += 1;
    }

    out
}

fn find_closing_ticks(chars: &[char], start: usize, ticks: usize) -> Option<usize> {
    let mut i = start;
    while i + ticks <= chars.len() {
        if chars[i..i + ticks].iter().all(|&c| c == '`') {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_double_delim(chars: &[char], start: usize, delim: char) -> Option<usize> {
    let mut i = start;
    while i + 1 < chars.len() {
        if chars[i] == '`' {
            i += 1;
            while i < chars.len() && chars[i] != '`' {
                i += 1;
            }
        } else if chars[i] == delim && chars[i + 1] == delim {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_single_delim(chars: &[char], start: usize, delim: char) -> Option<usize> {
    if start < chars.len() && chars[start].is_whitespace() {
        return None;
    }
    let mut i = start;
    while i < chars.len() {
        if chars[i] == '`' {
            i += 1;
            while i < chars.len() && chars[i] != '`' {
                i += 1;
            }
        } else if chars[i] == delim && i > start && !chars[i - 1].is_whitespace() {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn parse_link(chars: &[char], start: usize) -> Option<(String, String, usize)> {
    let mut i = start + 1;
    let mut bracket_depth = 1;
    while i < chars.len() && bracket_depth > 0 {
        match chars[i] {
            '[' => bracket_depth += 1,
            ']' => bracket_depth -= 1,
            _ => {}
        }
        if bracket_depth > 0 {
            i += 1;
        }
    }
    if i >= chars.len() || chars[i] != ']' {
        return None;
    }
    let label: String = chars[start + 1..i].iter().collect();
    if i + 1 >= chars.len() || chars[i + 1] != '(' {
        return None;
    }
    let mut j = i + 2;
    let mut paren_depth = 1;
    while j < chars.len() && paren_depth > 0 {
        match chars[j] {
            '(' => paren_depth += 1,
            ')' => paren_depth -= 1,
            _ => {}
        }
        if paren_depth > 0 {
            j += 1;
        }
    }
    if j >= chars.len() || chars[j] != ')' {
        return None;
    }
    let href: String = chars[i + 2..j].iter().collect();
    Some((label, href, j + 1))
}

pub fn strip_inline_md(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '`' | '*' => i += 1,
            '[' => {
                if let Some((label, _href, next_i)) = parse_link(&chars, i) {
                    out.push_str(&strip_inline_md(&label));
                    i = next_i;
                } else {
                    out.push('[');
                    i += 1;
                }
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

pub fn slugify(text: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_end_matches('-');
    if trimmed.is_empty() {
        "section".to_string()
    } else {
        trimmed.to_string()
    }
}
