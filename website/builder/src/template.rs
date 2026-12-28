use std::collections::HashMap;

/// Escape text for safe insertion into HTML text nodes or double-quoted attributes.
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Minimal, strict template engine:
/// - `{{{key}}}` inserts raw HTML without escaping.
/// - `{{key}}` inserts HTML-escaped text.
pub fn render_template(template: &str, vars: &HashMap<&str, String>) -> Result<String, String> {
    let mut out = String::with_capacity(template.len() + 256);
    let bytes = template.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'{' && i + 2 < bytes.len() && bytes[i + 1] == b'{' && bytes[i + 2] == b'{' {
            let start = i + 3;
            let Some(rel_end) = template[start..].find("}}}") else {
                return Err(format!("unclosed raw template tag starting at byte {i}"));
            };
            let key = template[start..start + rel_end].trim();
            let val = vars
                .get(key)
                .ok_or_else(|| format!("missing template variable `{{{key}}}`"))?;
            out.push_str(val);
            i = start + rel_end + 3;
        } else if bytes[i] == b'{' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            let start = i + 2;
            let Some(rel_end) = template[start..].find("}}") else {
                return Err(format!("unclosed template tag starting at byte {i}"));
            };
            let key = template[start..start + rel_end].trim();
            let val = vars
                .get(key)
                .ok_or_else(|| format!("missing template variable `{{{{{key}}}}}`"))?;
            out.push_str(&escape_html(val));
            i = start + rel_end + 2;
        } else {
            let ch = template[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    Ok(out)
}
