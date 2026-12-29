use sciscript_lexer::{Token, TokenKind, lex};
use sciscript_span::FileId;

use crate::template::escape_html;

const BUILTIN_TYPES: &[&str] = &[
    "int",
    "float",
    "complex",
    "bool",
    "str",
    "bytes",
    "Vec",
    "Mat",
    "Tensor",
    "Option",
    "Result",
    "OdeSolution",
    "Figure",
    "Axes",
    "Rng",
    "Self",
];

const BUILTIN_CONSTS: &[&str] = &["PI", "TAU", "E"];

/// Render a fenced code block with build-time syntax highlighting and copy button header.
pub fn render_code_block(code: &str, lang: &str, title: Option<&str>) -> String {
    let raw = code.trim_matches('\n');
    let norm_lang = if lang.is_empty() { "text" } else { lang };

    let highlighted = match norm_lang {
        "sci" | "sciscript" => highlight_sciscript(raw),
        "bash" | "sh" | "shell" => highlight_shell(raw),
        "toml" => highlight_toml(raw),
        "rust" | "rs" => highlight_rust(raw),
        "diag" | "diagnostic" => highlight_diagnostic(raw),
        _ => escape_html(raw),
    };

    let display_label = match title {
        Some(t) if !t.is_empty() => t.to_string(),
        _ => match norm_lang {
            "sci" => "sciscript".to_string(),
            "diag" | "diagnostic" => "sciscript check".to_string(),
            other => other.to_string(),
        },
    };

    format!(
        "<div class=\"code-block\"><div class=\"code-header\"><span>{}</span><button class=\"copy-btn\" type=\"button\">Copy</button></div><pre><code class=\"language-{}\">{}</code></pre></div>",
        escape_html(&display_label),
        escape_html(norm_lang),
        highlighted
    )
}

/// Render inline highlighted SciScript without the outer `.code-block` wrapper (used by custom showcase components).
pub fn highlight_code(code: &str, lang: &str) -> String {
    let raw = code.trim_matches('\n');
    match lang {
        "sci" | "sciscript" => highlight_sciscript(raw),
        "bash" | "sh" | "shell" => highlight_shell(raw),
        "toml" => highlight_toml(raw),
        "rust" | "rs" => highlight_rust(raw),
        "diag" | "diagnostic" => highlight_diagnostic(raw),
        _ => escape_html(raw),
    }
}

/// Lexer-backed build-time syntax highlighter using `sciscript-lexer`.
fn highlight_sciscript(code: &str) -> String {
    let (tokens, _diags) = lex(FileId(0), code);
    let mut out = String::with_capacity(code.len() * 2);
    let mut cursor: usize = 0;
    let mut idx: usize = 0;

    while idx < tokens.len() {
        let tok = &tokens[idx];
        if matches!(tok.kind, TokenKind::Eof) {
            break;
        }

        let start = tok.span.start as usize;
        let end = tok.span.end as usize;

        if start > cursor && start <= code.len() {
            emit_gap(&code[cursor..start], &mut out);
        }

        // Attribute: `@name`
        if matches!(tok.kind, TokenKind::At)
            && idx + 1 < tokens.len()
            && matches!(tokens[idx + 1].kind, TokenKind::Ident(_))
            && !tokens[idx + 1].had_whitespace_before
        {
            let attr_end = tokens[idx + 1].span.end as usize;
            out.push_str("<span class=\"tok-attr\">");
            out.push_str(&escape_html(&code[start..attr_end]));
            out.push_str("</span>");
            cursor = attr_end;
            idx += 2;
            continue;
        }

        // Unit bracket: `9.81 [m/s^2]`, `float[m/s^2]`, `sol.t in [s]`
        if matches!(tok.kind, TokenKind::LBracket) {
            if let Some(close_idx) = detect_unit_bracket(&tokens, idx, code) {
                let unit_end = tokens[close_idx].span.end as usize;
                out.push_str("<span class=\"tok-unit\">");
                out.push_str(&escape_html(&code[start..unit_end]));
                out.push_str("</span>");
                cursor = unit_end;
                idx = close_idx + 1;
                continue;
            }
        }

        let slice = if end <= code.len() && start <= end {
            &code[start..end]
        } else {
            ""
        };

        let class = classify_token(&tokens, idx);
        if let Some(cls) = class {
            out.push_str("<span class=\"");
            out.push_str(cls);
            out.push_str("\">");
            out.push_str(&escape_html(slice));
            out.push_str("</span>");
        } else {
            out.push_str(&escape_html(slice));
        }

        cursor = end;
        idx += 1;
    }

    if cursor < code.len() {
        emit_gap(&code[cursor..], &mut out);
    }

    out
}

/// Emit whitespace and comments (`// ...` and `/* ... */`) found in gaps between lexer tokens.
fn emit_gap(gap: &str, out: &mut String) {
    let bytes = gap.as_bytes();
    let mut i = 0;
    let mut plain_start = 0;

    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            if i > plain_start {
                out.push_str(&escape_html(&gap[plain_start..i]));
            }
            let com_start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str("<span class=\"tok-com\">");
            out.push_str(&escape_html(&gap[com_start..i]));
            out.push_str("</span>");
            plain_start = i;
        } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            if i > plain_start {
                out.push_str(&escape_html(&gap[plain_start..i]));
            }
            let com_start = i;
            i += 2;
            let mut depth = 1u32;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push_str("<span class=\"tok-com\">");
            out.push_str(&escape_html(&gap[com_start..i]));
            out.push_str("</span>");
            plain_start = i;
        } else {
            i += 1;
        }
    }

    if plain_start < gap.len() {
        out.push_str(&escape_html(&gap[plain_start..]));
    }
}

fn prev_significant_token(tokens: &[Token], idx: usize) -> Option<&Token> {
    let mut j = idx;
    while j > 0 {
        j -= 1;
        if !matches!(tokens[j].kind, TokenKind::Newline | TokenKind::DocComment(_)) {
            return Some(&tokens[j]);
        }
    }
    None
}

fn next_significant_token(tokens: &[Token], idx: usize) -> Option<&Token> {
    let mut j = idx + 1;
    while j < tokens.len() {
        if !matches!(tokens[j].kind, TokenKind::Newline | TokenKind::DocComment(_)) {
            return Some(&tokens[j]);
        }
        j += 1;
    }
    None
}

/// Detect whether `[` at `idx` opens a physical unit bracket rather than indexing or a vector/matrix literal.
fn detect_unit_bracket(tokens: &[Token], idx: usize, code: &str) -> Option<usize> {
    let tok = &tokens[idx];
    let prev = prev_significant_token(tokens, idx)?;

    let after_float_type =
        !tok.had_whitespace_before && matches!(&prev.kind, TokenKind::Ident(s) if s == "float");

    let after_in_kw = matches!(prev.kind, TokenKind::KwIn);

    let after_numeric_lit = matches!(
        prev.kind,
        TokenKind::Int(_) | TokenKind::Float(_) | TokenKind::Imag(_)
    );

    let after_value_with_ws = tok.had_whitespace_before
        && matches!(
            prev.kind,
            TokenKind::Ident(_) | TokenKind::RParen | TokenKind::RBracket
        );

    if !(after_float_type || after_in_kw || after_numeric_lit || after_value_with_ws) {
        return None;
    }

    // Find matching `]` on the same line and verify interior only contains unit-expression tokens.
    let mut j = idx + 1;
    let mut saw_unit_atom = false;
    while j < tokens.len() {
        match &tokens[j].kind {
            TokenKind::RBracket => {
                if saw_unit_atom {
                    return Some(j);
                }
                return None;
            }
            TokenKind::Ident(_) => {
                saw_unit_atom = true;
            }
            TokenKind::Int(1) if j == idx + 1 => {
                saw_unit_atom = true;
            }
            TokenKind::Int(_)
            | TokenKind::Star
            | TokenKind::Slash
            | TokenKind::Caret
            | TokenKind::Minus
            | TokenKind::LParen
            | TokenKind::RParen => {}
            _ => return None,
        }
        // Reject newlines inside unit brackets.
        let s = tokens[j].span.start as usize;
        let e = tokens[j].span.end as usize;
        if s < code.len() && e <= code.len() && code[s..e].contains('\n') {
            return None;
        }
        j += 1;
    }

    None
}

fn classify_token(tokens: &[Token], idx: usize) -> Option<&'static str> {
    let tok = &tokens[idx];
    match &tok.kind {
        TokenKind::KwAs
        | TokenKind::KwAssert
        | TokenKind::KwBreak
        | TokenKind::KwConst
        | TokenKind::KwContinue
        | TokenKind::KwDim
        | TokenKind::KwElse
        | TokenKind::KwEnum
        | TokenKind::KwExtern
        | TokenKind::KwFalse
        | TokenKind::KwFn
        | TokenKind::KwFor
        | TokenKind::KwIf
        | TokenKind::KwImpl
        | TokenKind::KwIn
        | TokenKind::KwLet
        | TokenKind::KwMatch
        | TokenKind::KwMod
        | TokenKind::KwMut
        | TokenKind::KwPub
        | TokenKind::KwReturn
        | TokenKind::KwStruct
        | TokenKind::KwTrait
        | TokenKind::KwTrue
        | TokenKind::KwType
        | TokenKind::KwUnit
        | TokenKind::KwUse
        | TokenKind::KwVar
        | TokenKind::KwWhere
        | TokenKind::KwWhile => Some("tok-kw"),

        TokenKind::Int(_) | TokenKind::Float(_) | TokenKind::Imag(_) => Some("tok-num"),
        TokenKind::Str(_) | TokenKind::InterpStr(_) | TokenKind::Bytes(_) => Some("tok-str"),
        TokenKind::DocComment(_) => Some("tok-com"),

        TokenKind::PipeGt
        | TokenKind::Backslash
        | TokenKind::DotPlus
        | TokenKind::DotMinus
        | TokenKind::DotStar
        | TokenKind::DotSlash
        | TokenKind::DotCaret
        | TokenKind::DotEqEq
        | TokenKind::DotBangEq
        | TokenKind::DotLt
        | TokenKind::DotLtEq
        | TokenKind::DotGt
        | TokenKind::DotGtEq
        | TokenKind::DotPlusEq
        | TokenKind::DotMinusEq
        | TokenKind::DotStarEq
        | TokenKind::DotSlashEq
        | TokenKind::Arrow
        | TokenKind::FatArrow => Some("tok-op"),

        TokenKind::Ident(name) => {
            if BUILTIN_TYPES.contains(&name.as_str()) {
                return Some("tok-ty");
            }
            if BUILTIN_CONSTS.contains(&name.as_str()) {
                return Some("tok-num");
            }
            if name == "self" {
                return Some("tok-kw");
            }
            // Function declaration or call: `fn foo`, `foo(...)`, `sin.(...)`
            if let Some(prev) = prev_significant_token(tokens, idx) {
                if matches!(prev.kind, TokenKind::KwFn) {
                    return Some("tok-fn");
                }
                if matches!(prev.kind, TokenKind::KwStruct | TokenKind::KwEnum | TokenKind::KwTrait | TokenKind::KwType | TokenKind::KwDim) {
                    return Some("tok-ty");
                }
                if matches!(prev.kind, TokenKind::KwUnit) {
                    return Some("tok-unit");
                }
            }
            if let Some(next) = next_significant_token(tokens, idx) {
                if matches!(next.kind, TokenKind::LParen) && !next.had_whitespace_before {
                    return Some("tok-fn");
                }
                if matches!(next.kind, TokenKind::Dot)
                    && idx + 2 < tokens.len()
                    && matches!(tokens[idx + 2].kind, TokenKind::LParen)
                {
                    return Some("tok-fn");
                }
            }
            if name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && name.chars().any(|c| c.is_ascii_lowercase())
            {
                return Some("tok-ty");
            }
            None
        }

        _ => None,
    }
}

fn highlight_shell(code: &str) -> String {
    let mut out = String::with_capacity(code.len() * 2);
    for (i, line) in code.lines().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            out.push_str("<span class=\"tok-com\">");
            out.push_str(&escape_html(line));
            out.push_str("</span>");
            continue;
        }
        let mut rest = line;
        if let Some(stripped) = rest.strip_prefix("$ ") {
            out.push_str("<span class=\"tok-op\">$ </span>");
            rest = stripped;
        }
        // Highlight first command word and flags
        let mut first_word = true;
        for part in split_preserving_ws(rest) {
            if part.trim().is_empty() {
                out.push_str(&escape_html(part));
            } else if first_word {
                first_word = false;
                out.push_str("<span class=\"tok-fn\">");
                out.push_str(&escape_html(part));
                out.push_str("</span>");
            } else if part.starts_with("--") || (part.starts_with('-') && part.len() == 2) {
                out.push_str("<span class=\"tok-attr\">");
                out.push_str(&escape_html(part));
                out.push_str("</span>");
            } else if (part.starts_with('"') && part.ends_with('"'))
                || (part.starts_with('\'') && part.ends_with('\''))
            {
                out.push_str("<span class=\"tok-str\">");
                out.push_str(&escape_html(part));
                out.push_str("</span>");
            } else if matches!(part, "run" | "build" | "check" | "test" | "repl" | "lsp") {
                out.push_str("<span class=\"tok-kw\">");
                out.push_str(&escape_html(part));
                out.push_str("</span>");
            } else {
                out.push_str(&escape_html(part));
            }
        }
    }
    out
}

fn highlight_toml(code: &str) -> String {
    let mut out = String::with_capacity(code.len() * 2);
    for (i, line) in code.lines().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            out.push_str("<span class=\"tok-com\">");
            out.push_str(&escape_html(line));
            out.push_str("</span>");
        } else if trimmed.starts_with('[') && trimmed.ends_with(']') {
            out.push_str("<span class=\"tok-ty\">");
            out.push_str(&escape_html(line));
            out.push_str("</span>");
        } else if let Some(eq) = line.find('=') {
            let key = &line[..eq];
            let val = &line[eq + 1..];
            out.push_str("<span class=\"tok-fn\">");
            out.push_str(&escape_html(key));
            out.push_str("</span>=");
            let vtrim = val.trim();
            if vtrim.starts_with('"') || vtrim.starts_with('[') {
                out.push_str("<span class=\"tok-str\">");
                out.push_str(&escape_html(val));
                out.push_str("</span>");
            } else if vtrim == "true" || vtrim == "false" {
                out.push_str("<span class=\"tok-kw\">");
                out.push_str(&escape_html(val));
                out.push_str("</span>");
            } else {
                out.push_str(&escape_html(val));
            }
        } else {
            out.push_str(&escape_html(line));
        }
    }
    out
}

fn highlight_rust(code: &str) -> String {
    let keywords = [
        "pub", "fn", "let", "mut", "struct", "enum", "impl", "use", "return", "if", "else",
        "match", "for", "in", "while", "unsafe", "extern", "const", "type", "as", "self", "Self",
        "true", "false",
    ];
    let types = [
        "f64", "f32", "i64", "i32", "u64", "usize", "bool", "Box", "Vec", "Option", "Result",
        "String", "str",
    ];

    let mut out = String::with_capacity(code.len() * 2);
    for (li, line) in code.lines().enumerate() {
        if li > 0 {
            out.push('\n');
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            out.push_str("<span class=\"tok-com\">");
            out.push_str(&escape_html(line));
            out.push_str("</span>");
            continue;
        }
        if trimmed.starts_with("#[") {
            out.push_str("<span class=\"tok-attr\">");
            out.push_str(&escape_html(line));
            out.push_str("</span>");
            continue;
        }
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c == '"' {
                let start = i;
                i += 1;
                while i < chars.len() {
                    if chars[i] == '\\' && i + 1 < chars.len() {
                        i += 2;
                    } else if chars[i] == '"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
                let s: String = chars[start..i].iter().collect();
                out.push_str("<span class=\"tok-str\">");
                out.push_str(&escape_html(&s));
                out.push_str("</span>");
            } else if c.is_ascii_alphabetic() || c == '_' {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                if keywords.contains(&word.as_str()) {
                    out.push_str("<span class=\"tok-kw\">");
                    out.push_str(&escape_html(&word));
                    out.push_str("</span>");
                } else if types.contains(&word.as_str())
                    || word.chars().next().is_some_and(|ch| ch.is_ascii_uppercase())
                {
                    out.push_str("<span class=\"tok-ty\">");
                    out.push_str(&escape_html(&word));
                    out.push_str("</span>");
                } else if i < chars.len() && chars[i] == '(' {
                    out.push_str("<span class=\"tok-fn\">");
                    out.push_str(&escape_html(&word));
                    out.push_str("</span>");
                } else {
                    out.push_str(&escape_html(&word));
                }
            } else if c.is_ascii_digit() {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_')
                {
                    i += 1;
                }
                let num: String = chars[start..i].iter().collect();
                out.push_str("<span class=\"tok-num\">");
                out.push_str(&escape_html(&num));
                out.push_str("</span>");
            } else {
                out.push_str(&escape_html(&c.to_string()));
                i += 1;
            }
        }
    }
    out
}

fn highlight_diagnostic(code: &str) -> String {
    let mut out = String::with_capacity(code.len() * 2);
    for (i, line) in code.lines().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with("error") {
            out.push_str("<span class=\"tok-err\">");
            out.push_str(&escape_html(line));
            out.push_str("</span>");
        } else if trimmed.starts_with("help:")
            || trimmed.starts_with("note:")
            || trimmed.starts_with("= help:")
            || trimmed.starts_with("= note:")
        {
            out.push_str("<span class=\"tok-unit\">");
            out.push_str(&escape_html(line));
            out.push_str("</span>");
        } else if trimmed.starts_with("-->") || trimmed.starts_with("┌─") {
            out.push_str("<span class=\"tok-ty\">");
            out.push_str(&escape_html(line));
            out.push_str("</span>");
        } else if trimmed.contains("^^^") {
            if let Some(caret) = line.find('^') {
                out.push_str("<span class=\"tok-com\">");
                out.push_str(&escape_html(&line[..caret]));
                out.push_str("</span><span class=\"tok-err\">");
                out.push_str(&escape_html(&line[caret..]));
                out.push_str("</span>");
            } else {
                out.push_str(&escape_html(line));
            }
        } else {
            out.push_str(&escape_html(line));
        }
    }
    out
}

fn split_preserving_ws(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_ws = false;
    for (idx, ch) in s.char_indices() {
        let ws = ch.is_whitespace();
        if idx == 0 {
            in_ws = ws;
        } else if ws != in_ws {
            parts.push(&s[start..idx]);
            start = idx;
            in_ws = ws;
        }
    }
    if start < s.len() {
        parts.push(&s[start..]);
    }
    parts
}
