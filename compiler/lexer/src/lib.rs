//! Hand-crafted, high-speed lexer for SciScript.
//!
//! Features:
//! - Brace-delimited layout (no significant indentation)
//! - `//`, `///` doc comments, and nestable `/* ... */` block comments
//! - Unicode math identifiers (`ω_n`, `Δt`, `θ`, `Ω`, `µ`)
//! - Exact whitespace tracking (`had_whitespace_before`) to disambiguate
//!   `a[i]` indexing from `9.81 [m/s^2]` unit attachment
//! - Broadcast dotted operators (`.+`, `.*`, `.^`, `.==`, ...)
//! - Interpolated strings (`"v = ${v:.2f} m/s"`) and raw byte strings (`b"..."`)

use sciscript_diag::{DiagBag, Diagnostic};
use sciscript_span::{FileId, Span};

#[derive(Clone, PartialEq, Debug)]
pub enum TokenKind {
    // Literals
    Int(i64),
    Float(f64),
    Imag(f64),
    Str(String),
    /// String containing `${...}` interpolations (raw contents preserved for parser).
    InterpStr(String),
    Bytes(Vec<u8>),
    Ident(String),

    // Keywords
    KwAs,
    KwAssert,
    KwBreak,
    KwConst,
    KwContinue,
    KwDim,
    KwElse,
    KwEnum,
    KwExtern,
    KwFalse,
    KwFn,
    KwFor,
    KwIf,
    KwImpl,
    KwIn,
    KwLet,
    KwMatch,
    KwMod,
    KwMut,
    KwPub,
    KwReturn,
    KwStruct,
    KwTrait,
    KwTrue,
    KwType,
    KwUnit,
    KwUse,
    KwVar,
    KwWhere,
    KwWhile,

    // Delimiters
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,

    // Punctuation
    Comma,
    Semi,
    Colon,
    Dot,
    DotDot,
    DotDotEq,
    Arrow,    // ->
    FatArrow, // =>
    PipeGt,   // |>
    Pipe,     // |
    At,       // @
    Question, // ?
    Backslash, // \ (linear solve)

    // Standard operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    Bang,
    Tilde,
    Eq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AmpAmp,
    PipePipe,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,

    // Broadcasted (elementwise) operators
    DotPlus,
    DotMinus,
    DotStar,
    DotSlash,
    DotCaret,
    DotEqEq,
    DotBangEq,
    DotLt,
    DotLtEq,
    DotGt,
    DotGtEq,
    DotPlusEq,
    DotMinusEq,
    DotStarEq,
    DotSlashEq,

    // Layout & EOF
    DocComment(String),
    Newline,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
    /// True if horizontal whitespace or a newline/comment preceded this token.
    pub had_whitespace_before: bool,
}

pub fn lex(file: FileId, src: &str) -> (Vec<Token>, DiagBag) {
    let mut lexer = Lexer::new(file, src);
    lexer.run();
    (lexer.tokens, lexer.diags)
}

struct Lexer<'a> {
    file: FileId,
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    tokens: Vec<Token>,
    diags: DiagBag,
}

impl<'a> Lexer<'a> {
    fn new(file: FileId, src: &'a str) -> Self {
        Self {
            file,
            src,
            bytes: src.as_bytes(),
            pos: 0,
            tokens: Vec::new(),
            diags: DiagBag::new(),
        }
    }

    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_byte_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn bump_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn run(&mut self) {
        let mut had_ws = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];

            // Horizontal whitespace
            if b == b' ' || b == b'\t' || b == b'\r' {
                had_ws = true;
                self.pos += 1;
                continue;
            }

            // Newlines
            if b == b'\n' {
                let start = self.pos as u32;
                self.pos += 1;
                self.tokens.push(Token {
                    kind: TokenKind::Newline,
                    span: Span::new(self.file, start, self.pos as u32),
                    had_whitespace_before: had_ws,
                });
                had_ws = true;
                continue;
            }

            // Comments: /// doc comment, // line comment, or /* ... */ (nestable)
            if b == b'/' && self.peek_byte_at(1) == Some(b'/') {
                // `///` (but not `////`) is a doc comment!
                if self.peek_byte_at(2) == Some(b'/') && self.peek_byte_at(3) != Some(b'/') {
                    let start = self.pos as u32;
                    let tok_ws = had_ws;
                    self.pos += 3;
                    let text_start = self.pos;
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                    let raw = self.src[text_start..self.pos].trim_end_matches('\r');
                    let cleaned = raw.strip_prefix(' ').unwrap_or(raw).to_string();
                    self.push(TokenKind::DocComment(cleaned), start, tok_ws);
                    had_ws = true;
                    continue;
                }
                had_ws = true;
                self.pos += 2;
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
                continue;
            }
            if b == b'/' && self.peek_byte_at(1) == Some(b'*') {
                had_ws = true;
                let start = self.pos as u32;
                self.pos += 2;
                let mut depth = 1u32;
                while self.pos < self.bytes.len() && depth > 0 {
                    if self.bytes[self.pos] == b'/' && self.peek_byte_at(1) == Some(b'*') {
                        depth += 1;
                        self.pos += 2;
                    } else if self.bytes[self.pos] == b'*' && self.peek_byte_at(1) == Some(b'/') {
                        depth -= 1;
                        self.pos += 2;
                    } else {
                        self.pos += 1;
                    }
                }
                if depth > 0 {
                    self.diags.push(
                        Diagnostic::error("unterminated block comment")
                            .with_code("E0001")
                            .with_label(Span::new(self.file, start, self.pos as u32), "missing `*/`"),
                    );
                }
                continue;
            }

            let start = self.pos as u32;
            let tok_ws = had_ws;
            had_ws = false;

            // Raw string r"..." / r'...', byte string b"..." / b'...', c-string c"..." / c'...'
            if (b == b'r' || b == b'b' || b == b'c')
                && matches!(self.peek_byte_at(1), Some(b'"' | b'\''))
            {
                let quote = self.peek_byte_at(1).unwrap();
                self.pos += 1;
                let kind = match b {
                    b'r' => self.lex_raw_string(start, quote),
                    b'b' | b'c' => self.lex_byte_string(start, quote),
                    _ => unreachable!(),
                };
                self.push(kind, start, tok_ws);
                continue;
            }

            // String literal ("..." or '...')
            if b == b'"' || b == b'\'' {
                let kind = self.lex_string(start, b as char);
                self.push(kind, start, tok_ws);
                continue;
            }

            // Number literal
            if b.is_ascii_digit() {
                let kind = self.lex_number(start);
                self.push(kind, start, tok_ws);
                continue;
            }

            // Identifier / keyword (Unicode-aware, supports Greek letters like ω, Δ, θ, Ω, µ)
            if let Some(ch) = self.peek_char() {
                if is_ident_start(ch) {
                    let kind = self.lex_ident();
                    self.push(kind, start, tok_ws);
                    continue;
                }
            }

            // Operators and punctuation
            if let Some(kind) = self.lex_punct() {
                self.push(kind, start, tok_ws);
                continue;
            }

            // Unknown character
            let ch = self.bump_char().unwrap();
            self.diags.push(
                Diagnostic::error(format!("unexpected character `{ch}`"))
                    .with_code("E0002")
                    .with_label(Span::new(self.file, start, self.pos as u32), "unexpected character"),
            );
        }

        let eof_pos = self.pos as u32;
        self.tokens.push(Token {
            kind: TokenKind::Eof,
            span: Span::new(self.file, eof_pos, eof_pos),
            had_whitespace_before: had_ws,
        });
    }

    fn push(&mut self, kind: TokenKind, start: u32, had_whitespace_before: bool) {
        self.tokens.push(Token {
            kind,
            span: Span::new(self.file, start, self.pos as u32),
            had_whitespace_before,
        });
    }

    fn lex_ident(&mut self) -> TokenKind {
        let start = self.pos;
        while let Some(ch) = self.peek_char() {
            if is_ident_continue(ch) {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        let text = &self.src[start..self.pos];
        match text {
            "as" => TokenKind::KwAs,
            "assert" => TokenKind::KwAssert,
            "break" => TokenKind::KwBreak,
            "const" => TokenKind::KwConst,
            "continue" => TokenKind::KwContinue,
            "dim" => TokenKind::KwDim,
            "else" => TokenKind::KwElse,
            "enum" => TokenKind::KwEnum,
            "extern" => TokenKind::KwExtern,
            "false" => TokenKind::KwFalse,
            "fn" => TokenKind::KwFn,
            "for" => TokenKind::KwFor,
            "if" => TokenKind::KwIf,
            "impl" => TokenKind::KwImpl,
            "in" => TokenKind::KwIn,
            "let" => TokenKind::KwLet,
            "match" => TokenKind::KwMatch,
            "mod" => TokenKind::KwMod,
            "mut" => TokenKind::KwMut,
            "pub" => TokenKind::KwPub,
            "return" => TokenKind::KwReturn,
            "struct" => TokenKind::KwStruct,
            "trait" => TokenKind::KwTrait,
            "true" => TokenKind::KwTrue,
            "type" => TokenKind::KwType,
            "unit" => TokenKind::KwUnit,
            "use" => TokenKind::KwUse,
            "var" => TokenKind::KwVar,
            "where" => TokenKind::KwWhere,
            "while" => TokenKind::KwWhile,
            _ => TokenKind::Ident(text.to_string()),
        }
    }

    fn lex_number(&mut self, start: u32) -> TokenKind {
        // Hex / binary / octal integers
        if self.bytes[self.pos] == b'0' {
            if let Some(prefix) = self.peek_byte_at(1) {
                if matches!(prefix, b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
                    self.pos += 2;
                    let radix = match prefix {
                        b'x' | b'X' => 16,
                        b'b' | b'B' => 2,
                        _ => 8,
                    };
                    let digits_start = self.pos;
                    while let Some(b) = self.peek_byte() {
                        if b.is_ascii_hexdigit() || b == b'_' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    let clean: String = self.src[digits_start..self.pos]
                        .chars()
                        .filter(|&c| c != '_')
                        .collect();
                    return match i64::from_str_radix(&clean, radix) {
                        Ok(v) => TokenKind::Int(v),
                        Err(_) => {
                            self.diags.push(
                                Diagnostic::error("invalid integer literal")
                                    .with_code("E0003")
                                    .with_label(Span::new(self.file, start, self.pos as u32), "invalid digits"),
                            );
                            TokenKind::Int(0)
                        }
                    };
                }
            }
        }

        let num_start = self.pos;
        let mut is_float = false;

        while let Some(b) = self.peek_byte() {
            if b.is_ascii_digit() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }

        // Fractional part: only if '.' followed by a digit (not '..' or '.+' or method call)
        if self.peek_byte() == Some(b'.')
            && self.peek_byte_at(1).is_some_and(|b| b.is_ascii_digit())
        {
            is_float = true;
            self.pos += 1;
            while let Some(b) = self.peek_byte() {
                if b.is_ascii_digit() || b == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        // Scientific notation: e/E [+-]? digits
        if matches!(self.peek_byte(), Some(b'e' | b'E')) {
            let next = self.peek_byte_at(1);
            let valid_exp = next.is_some_and(|b| b.is_ascii_digit())
                || (matches!(next, Some(b'+' | b'-'))
                    && self.peek_byte_at(2).is_some_and(|b| b.is_ascii_digit()));
            if valid_exp {
                is_float = true;
                self.pos += 1;
                if matches!(self.peek_byte(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                while let Some(b) = self.peek_byte() {
                    if b.is_ascii_digit() || b == b'_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
            }
        }

        let clean: String = self.src[num_start..self.pos]
            .chars()
            .filter(|&c| c != '_')
            .collect();

        // Imaginary suffix `i` (e.g. `3.0i`, `2i`)
        if self.peek_byte() == Some(b'i')
            && !self
                .src
                .get(self.pos + 1..)
                .and_then(|s| s.chars().next())
                .is_some_and(is_ident_continue)
        {
            self.pos += 1;
            let v = clean.parse::<f64>().unwrap_or(0.0);
            return TokenKind::Imag(v);
        }

        if is_float {
            match clean.parse::<f64>() {
                Ok(v) => TokenKind::Float(v),
                Err(_) => {
                    self.diags.push(
                        Diagnostic::error("invalid float literal")
                            .with_code("E0004")
                            .with_label(Span::new(self.file, start, self.pos as u32), "could not parse float"),
                    );
                    TokenKind::Float(0.0)
                }
            }
        } else {
            match clean.parse::<i64>() {
                Ok(v) => TokenKind::Int(v),
                Err(_) => {
                    self.diags.push(
                        Diagnostic::error("integer literal out of 64-bit signed range")
                            .with_code("E0003")
                            .with_label(Span::new(self.file, start, self.pos as u32), "overflows `int`"),
                    );
                    TokenKind::Int(0)
                }
            }
        }
    }

    fn lex_string(&mut self, start: u32, quote: char) -> TokenKind {
        self.pos += 1; // consume opening quote (`"` or `'`)
        let mut out = String::new();
        let mut has_interp = false;
        let mut closed = false;

        while self.pos < self.bytes.len() {
            let ch = self.bump_char().unwrap();
            if ch == quote {
                closed = true;
                break;
            }
            if ch == '\\' {
                match self.bump_char() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('\'') => out.push('\''),
                    Some('$') => {
                        // Escaped dollar stays literal; represent as literal `$`
                        out.push('$');
                    }
                    Some('0') => out.push('\0'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => break,
                }
            } else if ch == '$' && self.peek_byte() == Some(b'{') {
                has_interp = true;
                out.push('$');
                out.push('{');
                self.pos += 1; // consume '{'
                let mut depth = 1u32;
                let mut nested_quote: Option<char> = None;
                while self.pos < self.bytes.len() && depth > 0 {
                    let c = self.bump_char().unwrap();
                    if let Some(nq) = nested_quote {
                        out.push(c);
                        if c == '\\' {
                            if let Some(esc) = self.bump_char() {
                                out.push(esc);
                            }
                        } else if c == nq {
                            nested_quote = None;
                        }
                        continue;
                    }
                    if c == '"' || c == '\'' {
                        nested_quote = Some(c);
                    } else if c == '{' {
                        depth += 1;
                    } else if c == '}' {
                        depth -= 1;
                    }
                    out.push(c);
                }
            } else {
                out.push(ch);
            }
        }

        if !closed {
            self.diags.push(
                Diagnostic::error("unterminated string literal")
                    .with_code("E0005")
                    .with_label(
                        Span::new(self.file, start, self.pos as u32),
                        format!("missing closing `{quote}`"),
                    ),
            );
        }

        if has_interp {
            TokenKind::InterpStr(out)
        } else {
            TokenKind::Str(out)
        }
    }

    fn lex_raw_string(&mut self, start: u32, quote: u8) -> TokenKind {
        self.pos += 1; // opening quote
        let content_start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos] != quote {
            self.pos += 1;
        }
        let s = self.src[content_start..self.pos].to_string();
        if self.peek_byte() == Some(quote) {
            self.pos += 1;
        } else {
            self.diags.push(
                Diagnostic::error("unterminated raw string literal")
                    .with_code("E0005")
                    .with_label(
                        Span::new(self.file, start, self.pos as u32),
                        format!("missing closing `{}`", quote as char),
                    ),
            );
        }
        TokenKind::Str(s)
    }

    fn lex_byte_string(&mut self, start: u32, quote: u8) -> TokenKind {
        self.pos += 1; // opening quote
        let mut out = Vec::new();
        let mut closed = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == quote {
                closed = true;
                break;
            }
            if b == b'\\' && self.pos < self.bytes.len() {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'\\' => out.push(b'\\'),
                    b'"' => out.push(b'"'),
                    b'\'' => out.push(b'\''),
                    b'0' => out.push(0),
                    b'x' if self.pos + 2 <= self.bytes.len() => {
                        let hex = &self.src[self.pos..self.pos + 2];
                        if let Ok(v) = u8::from_str_radix(hex, 16) {
                            out.push(v);
                            self.pos += 2;
                        }
                    }
                    other => out.push(other),
                }
            } else {
                out.push(b);
            }
        }
        if !closed {
            self.diags.push(
                Diagnostic::error("unterminated byte literal")
                    .with_code("E0005")
                    .with_label(
                        Span::new(self.file, start, self.pos as u32),
                        format!("missing closing `{}`", quote as char),
                    ),
            );
        }
        TokenKind::Bytes(out)
    }

    fn lex_punct(&mut self) -> Option<TokenKind> {
        let rest = &self.src[self.pos..];

        // 3-char operators first
        let three = [
            ("..=", TokenKind::DotDotEq),
            (".==", TokenKind::DotEqEq),
            (".!=", TokenKind::DotBangEq),
            (".<=", TokenKind::DotLtEq),
            (".>=", TokenKind::DotGtEq),
            (".+=", TokenKind::DotPlusEq),
            (".-=", TokenKind::DotMinusEq),
            (".*=", TokenKind::DotStarEq),
            ("./=", TokenKind::DotSlashEq),
        ];
        for (pat, kind) in three {
            if rest.starts_with(pat) {
                self.pos += pat.len();
                return Some(kind);
            }
        }

        // 2-char operators
        let two = [
            ("..", TokenKind::DotDot),
            ("->", TokenKind::Arrow),
            ("=>", TokenKind::FatArrow),
            ("|>", TokenKind::PipeGt),
            ("==", TokenKind::EqEq),
            ("!=", TokenKind::BangEq),
            ("<=", TokenKind::LtEq),
            (">=", TokenKind::GtEq),
            ("&&", TokenKind::AmpAmp),
            ("||", TokenKind::PipePipe),
            ("+=", TokenKind::PlusEq),
            ("-=", TokenKind::MinusEq),
            ("*=", TokenKind::StarEq),
            ("/=", TokenKind::SlashEq),
            (".+", TokenKind::DotPlus),
            (".-", TokenKind::DotMinus),
            (".*", TokenKind::DotStar),
            ("./", TokenKind::DotSlash),
            (".^", TokenKind::DotCaret),
            (".<", TokenKind::DotLt),
            (".>", TokenKind::DotGt),
        ];
        for (pat, kind) in two {
            if rest.starts_with(pat) {
                self.pos += pat.len();
                return Some(kind);
            }
        }

        // 1-char tokens
        let single = match self.bytes[self.pos] {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semi,
            b':' => TokenKind::Colon,
            b'.' => TokenKind::Dot,
            b'|' => TokenKind::Pipe,
            b'@' => TokenKind::At,
            b'?' => TokenKind::Question,
            b'\\' => TokenKind::Backslash,
            b'+' => TokenKind::Plus,
            b'-' => TokenKind::Minus,
            b'*' => TokenKind::Star,
            b'/' => TokenKind::Slash,
            b'%' => TokenKind::Percent,
            b'^' => TokenKind::Caret,
            b'!' => TokenKind::Bang,
            b'~' => TokenKind::Tilde,
            b'=' => TokenKind::Eq,
            b'<' => TokenKind::Lt,
            b'>' => TokenKind::Gt,
            _ => return None,
        };
        self.pos += 1;
        Some(single)
    }
}

fn is_ident_start(ch: char) -> bool {
    ch == '_' || ch.is_alphabetic()
}

fn is_ident_continue(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_units_broadcast_and_unicode() {
        let (toks, diags) = lex(
            FileId(0),
            "let ω_n = 9.81 [m/s^2]\nlet y = a[0] .+ 2.0i\n",
        );
        assert!(!diags.has_errors(), "{:?}", diags);
        // Check whitespace tracking before `[`
        let lbrackets: Vec<_> = toks
            .iter()
            .filter(|t| t.kind == TokenKind::LBracket)
            .collect();
        assert_eq!(lbrackets.len(), 2);
        assert!(lbrackets[0].had_whitespace_before); // `9.81 [m/s^2]` -> unit!
        assert!(!lbrackets[1].had_whitespace_before); // `a[0]` -> index!
        assert!(toks.iter().any(|t| t.kind == TokenKind::DotPlus));
        assert!(toks.iter().any(|t| matches!(t.kind, TokenKind::Imag(v) if (v - 2.0).abs() < 1e-12)));
    }

    #[test]
    fn nested_block_comments() {
        let (toks, diags) = lex(FileId(0), "/* outer /* inner */ still comment */ let x = 1");
        assert!(!diags.has_errors());
        assert_eq!(toks[0].kind, TokenKind::KwLet);
    }

    #[test]
    fn lexes_single_quoted_strings_raw_bytes_and_interp() {
        let (toks, diags) = lex(
            FileId(0),
            r#"let a = 'hello \'world\''
let b = 'val = ${x:.2f} "quoted"'
let c = r'C:\raw\npath'
let d = b'hi\''
"#,
        );
        assert!(!diags.has_errors(), "{:?}", diags);
        assert!(toks.iter().any(|t| t.kind == TokenKind::Str("hello 'world'".into())));
        assert!(toks
            .iter()
            .any(|t| t.kind == TokenKind::InterpStr("val = ${x:.2f} \"quoted\"".into())));
        assert!(toks.iter().any(|t| t.kind == TokenKind::Str(r"C:\raw\npath".into())));
        assert!(toks.iter().any(|t| t.kind == TokenKind::Bytes(b"hi'".to_vec())));
    }
}
