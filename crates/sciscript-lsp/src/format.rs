//! SciScript document formatter and folding-range extractor.
//!
//! Preserves all comments (`//`, `///`, nested `/* ... */`), strings (including
//! escaped backslashes like `"C:\\"`), and blank lines while normalizing
//! 4-space brace indentation, brace spacing, and trailing newlines.

use serde_json::{json, Value};

fn is_escaped_byte(bytes: &[u8], idx: usize) -> bool {
    let mut bs = 0usize;
    let mut k = idx;
    while k > 0 && bytes[k - 1] == b'\\' {
        bs += 1;
        k -= 1;
    }
    bs % 2 == 1
}

fn is_escaped_char(chars: &[char], idx: usize) -> bool {
    let mut bs = 0usize;
    let mut k = idx;
    while k > 0 && chars[k - 1] == '\\' {
        bs += 1;
        k -= 1;
    }
    bs % 2 == 1
}

/// Format a `.sci` source string with clean 4-space brace indentation.
pub fn format_document(src: &str, tab_size: usize) -> String {
    let indent_unit = " ".repeat(tab_size.max(2));
    let mut out = String::with_capacity(src.len() + 32);
    let mut indent_level: usize = 0;
    let mut comment_depth: usize = 0;
    let mut prev_blank = false;

    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !out.is_empty() && !prev_blank {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        if comment_depth > 0 {
            out.push_str(&indent_unit.repeat(indent_level));
            out.push_str(trimmed);
            out.push('\n');
            let (_, _, next_depth) = scan_delimiters(trimmed, comment_depth);
            comment_depth = next_depth;
            continue;
        }

        // Count leading closing braces/brackets/parens to dedent BEFORE printing this line
        let leading_closes = trimmed
            .chars()
            .take_while(|&c| matches!(c, '}' | ']' | ')'))
            .count();
        let line_indent = indent_level.saturating_sub(leading_closes);

        // Normalize clean spacing before `{` (e.g., `fn main(){` -> `fn main() {`)
        let normalized = normalize_line_spacing(trimmed);

        out.push_str(&indent_unit.repeat(line_indent));
        out.push_str(&normalized);
        out.push('\n');

        // Update indent depth for following lines by scanning non-string/non-comment delimiters
        let (opens, closes, next_depth) = scan_delimiters(trimmed, 0);
        comment_depth = next_depth;
        let net_closes = closes.saturating_sub(leading_closes);
        indent_level = line_indent + opens;
        indent_level = indent_level.saturating_sub(net_closes);
    }

    // Ensure single trailing newline
    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn normalize_line_spacing(line: &str) -> String {
    if line.starts_with("//") || line.starts_with("/*") {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len() + 4);
    let chars: Vec<char> = line.chars().collect();
    let mut in_str: Option<char> = None;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = in_str {
            if c == q && !is_escaped_char(&chars, i) {
                in_str = None;
            }
            out.push(c);
            i += 1;
            continue;
        }
        if (c == '"' || c == '\'') && !is_escaped_char(&chars, i) {
            in_str = Some(c);
            out.push(c);
            i += 1;
            continue;
        }
        if c == '/' && chars.get(i + 1) == Some(&'/') {
            // Preserve rest of line comment verbatim
            for &rc in &chars[i..] {
                out.push(rc);
            }
            break;
        }
        if c == '{' {
            if let Some(prev) = out.chars().last() {
                if !prev.is_whitespace() && !matches!(prev, '(' | '[' | '{' | '.' | '$') {
                    out.push(' ');
                }
            }
            out.push('{');
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out.trim_end().to_string()
}

fn scan_delimiters(line: &str, mut comment_depth: usize) -> (usize, usize, usize) {
    let mut opens = 0usize;
    let mut closes = 0usize;
    let mut in_str: Option<u8> = None;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if comment_depth > 0 {
            if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                comment_depth += 1;
                i += 2;
                continue;
            }
            if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                comment_depth -= 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(q) = in_str {
            if b == q && !is_escaped_byte(bytes, i) {
                in_str = None;
            }
            i += 1;
            continue;
        }
        if (b == b'"' || b == b'\'') && !is_escaped_byte(bytes, i) {
            in_str = Some(b);
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            break;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            comment_depth = 1;
            i += 2;
            continue;
        }
        match b {
            b'{' | b'[' | b'(' => opens += 1,
            b'}' | b']' | b')' => closes += 1,
            _ => {}
        }
        i += 1;
    }
    (opens, closes, comment_depth)
}

/// Extract LSP `FoldingRange` entries for all multi-line `{ ... }` blocks,
/// `[ ... ]` matrix literals, and nested `/* ... */` block comments.
pub fn compute_folding_ranges(src: &str) -> Vec<Value> {
    let mut ranges = Vec::new();
    let mut brace_stack: Vec<usize> = Vec::new();
    let mut bracket_stack: Vec<usize> = Vec::new();
    let mut comment_stack: Vec<usize> = Vec::new();

    let mut line = 0usize;
    let mut in_str: Option<u8> = None;
    let bytes = src.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if !comment_stack.is_empty() {
            if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                comment_stack.push(line);
                i += 2;
                continue;
            }
            if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                let start_line = comment_stack.pop().unwrap();
                if comment_stack.is_empty() && line > start_line {
                    ranges.push(json!({
                        "startLine": start_line,
                        "endLine": line,
                        "kind": "comment"
                    }));
                }
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(q) = in_str {
            if b == q && !is_escaped_byte(bytes, i) {
                in_str = None;
            }
            i += 1;
            continue;
        }
        if (b == b'"' || b == b'\'') && !is_escaped_byte(bytes, i) {
            in_str = Some(b);
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            comment_stack.push(line);
            i += 2;
            continue;
        }
        match b {
            b'{' => brace_stack.push(line),
            b'}' => {
                if let Some(start_line) = brace_stack.pop() {
                    if line > start_line {
                        ranges.push(json!({
                            "startLine": start_line,
                            "endLine": line,
                            "kind": "region"
                        }));
                    }
                }
            }
            b'[' => bracket_stack.push(line),
            b']' => {
                if let Some(start_line) = bracket_stack.pop() {
                    if line > start_line {
                        ranges.push(json!({
                            "startLine": start_line,
                            "endLine": line,
                            "kind": "region"
                        }));
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    ranges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_braces_and_indentation_cleanly() {
        let ugly = "fn main(){\nlet x = 1\nif x > 0{\nprint(\"hi\")\n}\n}\n";
        let expected = "fn main() {\n    let x = 1\n    if x > 0 {\n        print(\"hi\")\n    }\n}\n";
        assert_eq!(format_document(ugly, 4), expected);
    }

    #[test]
    fn extracts_block_and_comment_folding_ranges() {
        let src = "/* multi\nline\ncomment */\nfn main() {\n    let K = [\n        1.0, 2.0;\n        3.0, 4.0\n    ]\n}\n";
        let ranges = compute_folding_ranges(src);
        assert_eq!(ranges.len(), 3);
        assert_eq!(ranges[0]["kind"], "comment");
        assert_eq!(ranges[0]["startLine"], 0);
        assert_eq!(ranges[0]["endLine"], 2);
    }
}
