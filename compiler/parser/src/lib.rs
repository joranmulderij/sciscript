//! Hand-written recursive descent + Pratt parser for SciScript.

use sciscript_ast::*;
use sciscript_diag::{DiagBag, Diagnostic};
use sciscript_lexer::{lex, Token, TokenKind};
use sciscript_span::{FileId, Span};

pub fn parse(file: FileId, src: &str) -> (Program, DiagBag) {
    let (tokens, mut diags) = lex(file, src);
    let mut parser = Parser::new(file, tokens);
    let program = parser.parse_program();
    diags.extend(parser.diags);
    (program, diags)
}

pub fn parse_expr_str(file: FileId, src: &str) -> (Option<Expr>, DiagBag) {
    let (tokens, mut diags) = lex(file, src);
    let mut parser = Parser::new(file, tokens);
    parser.skip_newlines();
    let expr = if parser.at(&TokenKind::Eof) {
        None
    } else {
        Some(parser.parse_expr())
    };
    diags.extend(parser.diags);
    (expr, diags)
}

struct Parser {
    file: FileId,
    tokens: Vec<Token>,
    pos: usize,
    diags: DiagBag,
    /// Disallow `Ident { ... }` struct literals in `if`/`while`/`for`/`match` headers.
    disallow_struct_lit: bool,
}

impl Parser {
    fn new(file: FileId, tokens: Vec<Token>) -> Self {
        Self {
            file,
            tokens,
            pos: 0,
            diags: DiagBag::new(),
            disallow_struct_lit: false,
        }
    }

    fn cur(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_kind(&self, offset: usize) -> &TokenKind {
        let mut idx = self.pos;
        let mut seen = 0;
        while idx < self.tokens.len() {
            if self.tokens[idx].kind == TokenKind::Newline {
                idx += 1;
                continue;
            }
            if seen == offset {
                return &self.tokens[idx].kind;
            }
            seen += 1;
            idx += 1;
        }
        &TokenKind::Eof
    }

    fn at(&self, kind: &TokenKind) -> bool {
        &self.cur().kind == kind
    }

    fn at_ignore_nl(&self, kind: &TokenKind) -> bool {
        self.peek_kind(0) == kind
    }

    fn bump(&mut self) -> Token {
        let tok = self.cur().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn skip_newlines(&mut self) {
        while matches!(self.cur().kind, TokenKind::Newline) {
            self.bump();
        }
    }

    fn skip_separators(&mut self) {
        while matches!(self.cur().kind, TokenKind::Newline | TokenKind::Semi) {
            self.bump();
        }
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if &self.cur().kind == kind {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, expected_desc: &str) -> Token {
        self.skip_newlines();
        if &self.cur().kind == kind {
            self.bump()
        } else {
            let tok = self.cur().clone();
            self.diags.push(
                Diagnostic::error(format!("expected {expected_desc}, found `{:?}`", tok.kind))
                    .with_code("E0100")
                    .with_label(tok.span, format!("expected {expected_desc}")),
            );
            tok
        }
    }

    fn expect_ident(&mut self) -> (String, Span) {
        self.skip_newlines();
        let tok = self.cur().clone();
        if let TokenKind::Ident(s) = tok.kind {
            self.bump();
            (s, tok.span)
        } else {
            self.diags.push(
                Diagnostic::error(format!("expected identifier, found `{:?}`", tok.kind))
                    .with_code("E0101")
                    .with_label(tok.span, "expected identifier"),
            );
            ("<error>".to_string(), tok.span)
        }
    }

    // ---------- Top-Level Items ----------

    fn parse_program(&mut self) -> Program {
        let mut items = Vec::new();
        self.skip_separators();
        while !self.at(&TokenKind::Eof) {
            if let Some(item) = self.parse_item() {
                items.push(item);
            } else {
                // Error recovery: advance to next item or separator
                self.bump();
            }
            self.skip_separators();
        }
        Program { items }
    }

    fn collect_doc_comments(&mut self) -> Option<String> {
        let mut lines = Vec::new();
        loop {
            self.skip_newlines();
            if let TokenKind::DocComment(text) = &self.cur().kind {
                lines.push(text.clone());
                self.bump();
            } else {
                break;
            }
        }
        if lines.is_empty() {
            None
        } else {
            Some(lines.join("\n"))
        }
    }

    fn parse_item(&mut self) -> Option<Item> {
        self.skip_separators();
        let doc = self.collect_doc_comments();
        self.skip_newlines();
        if self.at(&TokenKind::Eof) {
            return None;
        }
        let start = self.cur().span;
        let attrs = self.parse_attributes();
        // Also allow doc comments placed after `@derive(...)` attributes
        let doc2 = self.collect_doc_comments();
        let doc = match (doc, doc2) {
            (Some(a), Some(b)) => Some(format!("{a}\n{b}")),
            (a, b) => a.or(b),
        };
        self.skip_newlines();
        let is_pub = self.eat(&TokenKind::KwPub);
        self.skip_newlines();

        let kind = match self.cur().kind {
            TokenKind::KwUse => ItemKind::Use(self.parse_use()),
            TokenKind::KwFn => {
                let mut f = self.parse_fn();
                f.doc = doc.clone();
                f.attrs = attrs.clone();
                f.is_pub = is_pub;
                ItemKind::Fn(f)
            }
            TokenKind::KwExtern => self.parse_extern(&attrs),
            TokenKind::KwStruct => ItemKind::Struct(self.parse_struct()),
            TokenKind::KwEnum => ItemKind::Enum(self.parse_enum()),
            TokenKind::KwTrait => ItemKind::Trait(self.parse_trait()),
            TokenKind::KwImpl => ItemKind::Impl(self.parse_impl()),
            TokenKind::KwType => ItemKind::TypeAlias(self.parse_type_alias()),
            TokenKind::KwUnit => ItemKind::UnitDecl(self.parse_unit_decl()),
            TokenKind::KwDim => ItemKind::DimDecl(self.parse_dim_decl()),
            TokenKind::KwConst => ItemKind::Const(self.parse_const_decl()),
            _ => {
                let tok = self.cur().clone();
                self.diags.push(
                    Diagnostic::error(format!("unexpected token at top level: `{:?}`", tok.kind))
                        .with_code("E0102")
                        .with_label(tok.span, "expected item declaration (`fn`, `struct`, `use`, `unit`, ...)"),
                );
                return None;
            }
        };

        let end = self.tokens[self.pos.saturating_sub(1)].span;
        Some(Item {
            doc,
            attrs,
            is_pub,
            kind,
            span: start.merge(end),
        })
    }

    fn parse_attributes(&mut self) -> Vec<Attribute> {
        let mut attrs = Vec::new();
        while self.at_ignore_nl(&TokenKind::At) {
            self.skip_newlines();
            let start = self.bump().span;
            let (name, mut end) = self.expect_ident();
            let mut args = Vec::new();
            if self.eat(&TokenKind::LParen) {
                self.skip_newlines();
                while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                    match self.cur().kind.clone() {
                        TokenKind::Ident(s) | TokenKind::Str(s) => {
                            self.bump();
                            args.push(s);
                        }
                        _ => {
                            self.bump();
                        }
                    }
                    self.skip_newlines();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    self.skip_newlines();
                }
                end = self.expect(&TokenKind::RParen, "`)`").span;
            }
            attrs.push(Attribute {
                name,
                args,
                span: start.merge(end),
            });
        }
        attrs
    }

    fn parse_use(&mut self) -> UseDecl {
        self.bump(); // `use`
        let mut path = Vec::new();
        let mut path_spans = Vec::new();
        let (first, first_span) = self.expect_ident();
        path.push(first);
        path_spans.push(first_span);
        let mut imports = None;
        let mut import_spans = Vec::new();
        let mut alias = None;
        let mut alias_span = None;

        while self.eat(&TokenKind::Dot) {
            if self.eat(&TokenKind::LBrace) {
                let mut list = Vec::new();
                self.skip_newlines();
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    let (id, id_span) = self.expect_ident();
                    list.push(id);
                    import_spans.push(id_span);
                    self.skip_newlines();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    self.skip_newlines();
                }
                self.expect(&TokenKind::RBrace, "`}`");
                imports = Some(list);
                break;
            } else {
                let (seg, seg_span) = self.expect_ident();
                path.push(seg);
                path_spans.push(seg_span);
            }
        }

        if self.eat(&TokenKind::KwAs) {
            let (a, a_span) = self.expect_ident();
            alias = Some(a);
            alias_span = Some(a_span);
        }

        UseDecl {
            path,
            path_spans,
            alias,
            alias_span,
            imports,
            import_spans,
        }
    }

    fn parse_generic_params(&mut self) -> Vec<GenericParam> {
        let mut params = Vec::new();
        if !self.eat(&TokenKind::Lt) {
            return params;
        }
        self.skip_newlines();
        while !self.at(&TokenKind::Gt) && !self.at(&TokenKind::Eof) {
            let start = self.cur().span;
            let kind = if self.eat(&TokenKind::KwConst) {
                GenericParamKind::ConstInt
            } else if self.eat(&TokenKind::KwDim) {
                GenericParamKind::Dim
            } else {
                GenericParamKind::Type
            };
            let (name, end) = self.expect_ident();
            let mut bound = None;
            if self.eat(&TokenKind::Colon) {
                let (b, _) = self.expect_ident();
                bound = Some(b);
            }
            params.push(GenericParam {
                kind,
                name,
                bound,
                span: start.merge(end),
            });
            self.skip_newlines();
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            self.skip_newlines();
        }
        self.expect(&TokenKind::Gt, "`>`");
        params
    }

    fn parse_fn(&mut self) -> FnDecl {
        self.bump(); // `fn`
        let (name, name_span) = self.expect_ident();
        let generics = self.parse_generic_params();
        self.expect(&TokenKind::LParen, "`(`");
        let params = self.parse_params();
        self.expect(&TokenKind::RParen, "`)`");

        let ret_ty = if self.at_ignore_nl(&TokenKind::Arrow) {
            self.skip_newlines();
            self.bump();
            Some(self.parse_type())
        } else {
            None
        };

        self.skip_newlines();
        let body = if self.eat(&TokenKind::Eq) {
            self.skip_newlines();
            let expr = self.parse_expr();
            let span = expr.span;
            Block {
                stmts: Vec::new(),
                tail: Some(Box::new(expr)),
                span,
            }
        } else {
            self.parse_block()
        };

        FnDecl {
            doc: None,
            attrs: Vec::new(),
            is_pub: false,
            name,
            name_span,
            generics,
            params,
            ret_ty,
            body,
        }
    }

    fn parse_extern(&mut self, item_attrs: &[Attribute]) -> ItemKind {
        self.bump(); // `extern`
        let abi = if let TokenKind::Str(s) = self.cur().kind.clone() {
            self.bump();
            s
        } else {
            "C".to_string()
        };
        self.skip_newlines();
        if self.eat(&TokenKind::KwType) {
            let (name, name_span) = self.expect_ident();
            let mut fields = Vec::new();
            if self.eat(&TokenKind::LBrace) {
                fields = self.parse_struct_fields();
            }
            return ItemKind::ExternType(ExternTypeDecl {
                name,
                name_span,
                fields,
            });
        }
        self.expect(&TokenKind::KwFn, "`fn` or `type` after `extern`");
        let (name, name_span) = self.expect_ident();
        let generics = self.parse_generic_params();
        self.expect(&TokenKind::LParen, "`(`");
        let params = self.parse_params();
        self.expect(&TokenKind::RParen, "`)`");
        let ret_ty = if self.at_ignore_nl(&TokenKind::Arrow) {
            self.skip_newlines();
            self.bump();
            Some(self.parse_type())
        } else {
            None
        };
        let symbol = item_attrs
            .iter()
            .find(|a| a.name == "link_name")
            .and_then(|a| a.args.first().cloned())
            .unwrap_or_else(|| name.clone());
        ItemKind::ExternFn(ExternFnDecl {
            abi,
            symbol,
            name,
            name_span,
            generics,
            params,
            ret_ty,
        })
    }

    fn parse_params(&mut self) -> Vec<Param> {
        let mut params = Vec::new();
        self.skip_newlines();
        while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
            let start = self.cur().span;
            let is_mut = self.eat(&TokenKind::KwMut);
            let (name, name_span) = self.expect_ident();
            let ty = if name == "self" && !self.at(&TokenKind::Colon) {
                TypeExpr {
                    kind: TypeKind::Path {
                        name: "Self".to_string(),
                        args: Vec::new(),
                    },
                    span: Span::DUMMY,
                }
            } else {
                self.expect(&TokenKind::Colon, "`:`");
                self.parse_type()
            };
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr())
            } else {
                None
            };
            let end = self.tokens[self.pos.saturating_sub(1)].span;
            params.push(Param {
                is_mut,
                name,
                name_span,
                ty,
                default,
                span: start.merge(end),
            });
            self.skip_newlines();
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            self.skip_newlines();
        }
        params
    }

    fn parse_struct(&mut self) -> StructDecl {
        self.bump(); // `struct`
        let (name, name_span) = self.expect_ident();
        let generics = self.parse_generic_params();
        self.expect(&TokenKind::LBrace, "`{`");
        let fields = self.parse_struct_fields();
        StructDecl {
            name,
            name_span,
            generics,
            fields,
        }
    }

    fn parse_struct_fields(&mut self) -> Vec<StructField> {
        let mut fields = Vec::new();
        self.skip_separators();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let before = self.pos;
            let doc = self.collect_doc_comments();
            self.skip_newlines();
            if self.at(&TokenKind::RBrace) || self.at(&TokenKind::Eof) {
                break;
            }
            let start = self.cur().span;
            let attrs = self.parse_attributes();
            let doc2 = self.collect_doc_comments();
            let doc = match (doc, doc2) {
                (Some(a), Some(b)) => Some(format!("{a}\n{b}")),
                (a, b) => a.or(b),
            };
            self.skip_newlines();
            let is_pub = self.eat(&TokenKind::KwPub);
            let (fname, fname_span) = self.expect_ident();
            self.expect(&TokenKind::Colon, "`:`");
            let ty = self.parse_type();
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr())
            } else {
                None
            };
            let end = self.tokens[self.pos.saturating_sub(1)].span;
            fields.push(StructField {
                doc,
                attrs,
                is_pub,
                name: fname,
                name_span: fname_span,
                ty,
                default,
                span: start.merge(end),
            });
            self.eat(&TokenKind::Comma);
            self.skip_separators();
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&TokenKind::RBrace, "`}`");
        fields
    }

    fn parse_enum(&mut self) -> EnumDecl {
        self.bump(); // `enum`
        let (name, name_span) = self.expect_ident();
        let generics = self.parse_generic_params();
        self.expect(&TokenKind::LBrace, "`{`");
        let mut variants = Vec::new();
        self.skip_separators();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let before = self.pos;
            let doc = self.collect_doc_comments();
            self.skip_newlines();
            if self.at(&TokenKind::RBrace) || self.at(&TokenKind::Eof) {
                break;
            }
            let (vname, name_span) = self.expect_ident();
            let start = name_span;
            let mut fields = Vec::new();
            if self.eat(&TokenKind::LParen) {
                self.skip_newlines();
                while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                    let f_before = self.pos;
                    if matches!(self.cur().kind, TokenKind::Ident(_))
                        && self.peek_kind(1) == &TokenKind::Colon
                    {
                        let (fname, _) = self.expect_ident();
                        self.bump(); // `:`
                        let ty = self.parse_type();
                        fields.push((Some(fname), ty));
                    } else {
                        let ty = self.parse_type();
                        fields.push((None, ty));
                    }
                    self.skip_newlines();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    self.skip_newlines();
                    if self.pos == f_before {
                        self.bump();
                    }
                }
                self.expect(&TokenKind::RParen, "`)`");
            } else if self.eat(&TokenKind::LBrace) {
                self.skip_newlines();
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    let f_before = self.pos;
                    let (fname, _) = self.expect_ident();
                    self.expect(&TokenKind::Colon, "`:`");
                    let ty = self.parse_type();
                    fields.push((Some(fname), ty));
                    self.skip_newlines();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    self.skip_newlines();
                    if self.pos == f_before {
                        self.bump();
                    }
                }
                self.expect(&TokenKind::RBrace, "`}`");
            }
            let end = self.tokens[self.pos.saturating_sub(1)].span;
            variants.push(EnumVariant {
                doc,
                name: vname,
                name_span,
                fields,
                span: start.merge(end),
            });
            self.eat(&TokenKind::Comma);
            self.skip_separators();
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&TokenKind::RBrace, "`}`");
        EnumDecl {
            name,
            name_span,
            generics,
            variants,
        }
    }

    fn parse_trait(&mut self) -> TraitDecl {
        self.bump(); // `trait`
        let (name, _) = self.expect_ident();
        let generics = self.parse_generic_params();
        self.expect(&TokenKind::LBrace, "`{`");
        let mut methods = Vec::new();
        self.skip_separators();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let before = self.pos;
            let _doc = self.collect_doc_comments();
            self.skip_newlines();
            if self.at(&TokenKind::RBrace) || self.at(&TokenKind::Eof) {
                break;
            }
            let start = self.cur().span;
            self.expect(&TokenKind::KwFn, "`fn`");
            let (mname, _) = self.expect_ident();
            self.expect(&TokenKind::LParen, "`(`");
            let params = self.parse_params();
            self.expect(&TokenKind::RParen, "`)`");
            let ret_ty = if self.eat(&TokenKind::Arrow) {
                Some(self.parse_type())
            } else {
                None
            };
            let end = self.tokens[self.pos.saturating_sub(1)].span;
            methods.push(FnSignature {
                name: mname,
                params,
                ret_ty,
                span: start.merge(end),
            });
            self.skip_separators();
            if self.pos == before {
                self.bump();
            }
        }
        self.expect(&TokenKind::RBrace, "`}`");
        TraitDecl {
            name,
            generics,
            methods,
        }
    }

    fn parse_impl(&mut self) -> ImplDecl {
        self.bump(); // `impl`
        let generics = self.parse_generic_params();
        let first_ty = self.parse_type();
        let (trait_name, target_ty) = if self.eat(&TokenKind::KwFor) {
            let tname = match first_ty.kind {
                TypeKind::Path { name, .. } => Some(name),
                _ => None,
            };
            (tname, self.parse_type())
        } else {
            (None, first_ty)
        };
        self.expect(&TokenKind::LBrace, "`{`");
        let mut methods = Vec::new();
        self.skip_separators();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let doc = self.collect_doc_comments();
            self.skip_newlines();
            if self.at(&TokenKind::RBrace) || self.at(&TokenKind::Eof) {
                break;
            }
            let attrs = self.parse_attributes();
            let doc2 = self.collect_doc_comments();
            let doc = match (doc, doc2) {
                (Some(a), Some(b)) => Some(format!("{a}\n{b}")),
                (a, b) => a.or(b),
            };
            self.skip_newlines();
            let is_pub = self.eat(&TokenKind::KwPub);
            if self.at(&TokenKind::KwFn) {
                let mut f = self.parse_fn();
                f.doc = doc;
                f.attrs = attrs;
                f.is_pub = is_pub;
                methods.push(f);
            } else {
                self.bump();
            }
            self.skip_separators();
        }
        self.expect(&TokenKind::RBrace, "`}`");
        ImplDecl {
            generics,
            trait_name,
            target_ty,
            methods,
        }
    }

    fn parse_type_alias(&mut self) -> TypeAliasDecl {
        self.bump(); // `type`
        let (name, name_span) = self.expect_ident();
        self.expect(&TokenKind::Eq, "`=`");
        let ty = self.parse_type();
        TypeAliasDecl {
            name,
            name_span,
            ty,
        }
    }

    fn parse_unit_decl(&mut self) -> UnitDecl {
        self.bump(); // `unit`
        let (name, name_span) = self.expect_ident();
        self.expect(&TokenKind::Eq, "`=`");
        let expr = self.parse_expr();
        UnitDecl {
            name,
            name_span,
            expr,
        }
    }

    fn parse_dim_decl(&mut self) -> DimDecl {
        self.bump(); // `dim`
        let (name, name_span) = self.expect_ident();
        self.expect(&TokenKind::Eq, "`=`");
        let unit_expr = self.parse_unit_expr();
        DimDecl {
            name,
            name_span,
            unit_expr,
        }
    }

    fn parse_const_decl(&mut self) -> ConstDecl {
        self.bump(); // `const`
        let (name, name_span) = self.expect_ident();
        self.expect(&TokenKind::Colon, "`:`");
        let ty = self.parse_type();
        self.expect(&TokenKind::Eq, "`=`");
        let value = self.parse_expr();
        ConstDecl {
            name,
            name_span,
            ty,
            value,
        }
    }

    // ---------- Types & Unit Expressions ----------

    fn parse_type(&mut self) -> TypeExpr {
        self.skip_newlines();
        let start = self.cur().span;

        let mut base = if self.eat(&TokenKind::LParen) {
            let mut elems = Vec::new();
            self.skip_newlines();
            while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                elems.push(self.parse_type());
                self.skip_newlines();
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                self.skip_newlines();
            }
            let end = self.expect(&TokenKind::RParen, "`)`").span;
            TypeExpr {
                kind: TypeKind::Tuple(elems),
                span: start.merge(end),
            }
        } else if self.eat(&TokenKind::KwFn) {
            self.expect(&TokenKind::LParen, "`(`");
            let mut params = Vec::new();
            self.skip_newlines();
            while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                params.push(self.parse_type());
                self.skip_newlines();
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                self.skip_newlines();
            }
            self.expect(&TokenKind::RParen, "`)`");
            let ret = if self.eat(&TokenKind::Arrow) {
                self.parse_type()
            } else {
                TypeExpr {
                    kind: TypeKind::Tuple(Vec::new()),
                    span: self.cur().span,
                }
            };
            let end = ret.span;
            TypeExpr {
                kind: TypeKind::Fn {
                    params,
                    ret: Box::new(ret),
                },
                span: start.merge(end),
            }
        } else {
            let (mut name, mut end) = self.expect_ident();
            while self.eat(&TokenKind::Dot) {
                let (seg, seg_end) = self.expect_ident();
                name.push('.');
                name.push_str(&seg);
                end = seg_end;
            }
            let mut args = Vec::new();
            if self.eat(&TokenKind::Lt) {
                self.skip_newlines();
                while !self.at(&TokenKind::Gt) && !self.at(&TokenKind::Eof) {
                    if self.eat(&TokenKind::Question) {
                        args.push(TypeArg::Dynamic);
                    } else if let TokenKind::Int(n) = self.cur().kind {
                        self.bump();
                        args.push(TypeArg::ConstInt(n));
                    } else if self.eat(&TokenKind::LBracket) {
                        // Support `Tensor<float, [?, ?, 3]>` shape list
                        self.skip_newlines();
                        while !self.at(&TokenKind::RBracket) && !self.at(&TokenKind::Eof) {
                            if self.eat(&TokenKind::Question) {
                                args.push(TypeArg::Dynamic);
                            } else if let TokenKind::Int(n) = self.cur().kind {
                                self.bump();
                                args.push(TypeArg::ConstInt(n));
                            } else {
                                args.push(TypeArg::Type(self.parse_type()));
                            }
                            self.skip_newlines();
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                            self.skip_newlines();
                        }
                        self.expect(&TokenKind::RBracket, "`]`");
                    } else {
                        args.push(TypeArg::Type(self.parse_type()));
                    }
                    self.skip_newlines();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    self.skip_newlines();
                }
                end = self.expect(&TokenKind::Gt, "`>`").span;
            }
            TypeExpr {
                kind: TypeKind::Path { name, args },
                span: start.merge(end),
            }
        };

        // Optional unit attachment on type: `float[m/s^2]`
        if self.at(&TokenKind::LBracket) {
            self.bump();
            let unit = self.parse_unit_expr();
            let end = self.expect(&TokenKind::RBracket, "`]`").span;
            base = TypeExpr {
                span: start.merge(end),
                kind: TypeKind::Unit {
                    inner: Box::new(base),
                    unit,
                },
            };
        }

        base
    }

    fn parse_unit_expr(&mut self) -> UnitExpr {
        let mut lhs = self.parse_unit_term();
        loop {
            if self.eat(&TokenKind::Star) {
                let rhs = self.parse_unit_term();
                lhs = UnitExpr::Mul(Box::new(lhs), Box::new(rhs));
            } else if self.eat(&TokenKind::Slash) {
                let rhs = self.parse_unit_term();
                lhs = UnitExpr::Div(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_unit_term(&mut self) -> UnitExpr {
        let atom = if self.eat(&TokenKind::LParen) {
            let inner = self.parse_unit_expr();
            self.expect(&TokenKind::RParen, "`)`");
            inner
        } else if let TokenKind::Int(1) = self.cur().kind {
            self.bump();
            UnitExpr::Atom("1".to_string())
        } else {
            let (name, _) = self.expect_ident();
            UnitExpr::Atom(name)
        };

        if self.eat(&TokenKind::Caret) {
            let (num, den) = self.parse_unit_exponent();
            UnitExpr::Pow(Box::new(atom), num, den)
        } else {
            atom
        }
    }

    fn parse_unit_exponent(&mut self) -> (i16, i16) {
        let paren = self.eat(&TokenKind::LParen);
        let neg = self.eat(&TokenKind::Minus);
        let num = match self.cur().kind {
            TokenKind::Int(n) => {
                self.bump();
                if neg { -(n as i16) } else { n as i16 }
            }
            _ => {
                self.diags.push(
                    Diagnostic::error("expected integer exponent in unit expression")
                        .with_code("E0103")
                        .with_label(self.cur().span, "expected integer"),
                );
                1
            }
        };
        let den = if self.eat(&TokenKind::Slash) {
            match self.cur().kind {
                TokenKind::Int(d) if d > 0 => {
                    self.bump();
                    d as i16
                }
                _ => {
                    self.diags.push(
                        Diagnostic::error("expected positive denominator in unit exponent")
                            .with_code("E0103")
                            .with_label(self.cur().span, "expected positive integer"),
                    );
                    1
                }
            }
        } else {
            1
        };
        if paren {
            self.expect(&TokenKind::RParen, "`)`");
        }
        (num, den)
    }

    // ---------- Blocks & Statements ----------

    fn parse_block(&mut self) -> Block {
        let start = self.expect(&TokenKind::LBrace, "`{`").span;
        let mut stmts = Vec::new();
        let mut tail = None;
        self.skip_separators();

        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            // Skip stray doc comments inside blocks gracefully
            if matches!(self.cur().kind, TokenKind::DocComment(_)) {
                self.bump();
                self.skip_separators();
                continue;
            }
            let stmt_start = self.cur().span;
            match self.cur().kind {
                TokenKind::KwLet => {
                    stmts.push(self.parse_let_stmt());
                }
                TokenKind::KwVar => {
                    stmts.push(self.parse_var_stmt());
                }
                TokenKind::KwReturn => {
                    self.bump();
                    let val = if matches!(
                        self.cur().kind,
                        TokenKind::Newline | TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
                    ) {
                        None
                    } else {
                        Some(self.parse_expr())
                    };
                    let end = self.tokens[self.pos.saturating_sub(1)].span;
                    stmts.push(Stmt {
                        kind: StmtKind::Return(val),
                        span: stmt_start.merge(end),
                    });
                }
                TokenKind::KwBreak => {
                    let s = self.bump().span;
                    stmts.push(Stmt {
                        kind: StmtKind::Break,
                        span: s,
                    });
                }
                TokenKind::KwContinue => {
                    let s = self.bump().span;
                    stmts.push(Stmt {
                        kind: StmtKind::Continue,
                        span: s,
                    });
                }
                TokenKind::KwAssert => {
                    self.bump();
                    let cond = self.parse_expr();
                    let msg = if self.eat(&TokenKind::Comma) {
                        Some(self.parse_expr())
                    } else {
                        None
                    };
                    let end = self.tokens[self.pos.saturating_sub(1)].span;
                    stmts.push(Stmt {
                        kind: StmtKind::Assert { cond, message: msg },
                        span: stmt_start.merge(end),
                    });
                }
                TokenKind::KwFor => {
                    stmts.push(self.parse_for_stmt());
                }
                TokenKind::KwWhile => {
                    stmts.push(self.parse_while_stmt());
                }
                _ => {
                    let expr = self.parse_expr();
                    let had_semi = self.eat(&TokenKind::Semi);
                    self.skip_newlines();
                    if !had_semi && self.at(&TokenKind::RBrace) {
                        tail = Some(Box::new(expr));
                        break;
                    } else {
                        let span = expr.span;
                        stmts.push(Stmt {
                            kind: StmtKind::Expr(expr),
                            span,
                        });
                    }
                }
            }
            self.skip_separators();
        }

        let end = self.expect(&TokenKind::RBrace, "`}`").span;
        Block {
            stmts,
            tail,
            span: start.merge(end),
        }
    }

    fn parse_let_stmt(&mut self) -> Stmt {
        let start = self.bump().span; // `let`
        let pat = self.parse_pattern();
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type())
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "`=`");
        let value = self.parse_expr();
        let span = start.merge(value.span);
        Stmt {
            kind: StmtKind::Let { pat, ty, value },
            span,
        }
    }

    fn parse_var_stmt(&mut self) -> Stmt {
        let start = self.bump().span; // `var`
        let (name, name_span) = self.expect_ident();
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type())
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "`=`");
        let value = self.parse_expr();
        let span = start.merge(value.span);
        Stmt {
            kind: StmtKind::Var {
                name,
                name_span,
                ty,
                value,
            },
            span,
        }
    }

    fn parse_for_stmt(&mut self) -> Stmt {
        let start = self.bump().span; // `for`
        let pat = self.parse_pattern();
        self.expect(&TokenKind::KwIn, "`in`");
        let prev = self.disallow_struct_lit;
        self.disallow_struct_lit = true;
        let iter = self.parse_expr();
        self.disallow_struct_lit = prev;
        let body = self.parse_block();
        let span = start.merge(body.span);
        Stmt {
            kind: StmtKind::For { pat, iter, body },
            span,
        }
    }

    fn parse_while_stmt(&mut self) -> Stmt {
        let start = self.bump().span; // `while`
        let prev = self.disallow_struct_lit;
        self.disallow_struct_lit = true;
        let cond = self.parse_expr();
        self.disallow_struct_lit = prev;
        let body = self.parse_block();
        let span = start.merge(body.span);
        Stmt {
            kind: StmtKind::While { cond, body },
            span,
        }
    }

    fn parse_pattern(&mut self) -> Pattern {
        self.skip_newlines();
        // Allow optional leading `|` (e.g. multi-line match arms)
        let _ = self.eat(&TokenKind::Pipe);
        let first = self.parse_single_pattern();
        if !self.at(&TokenKind::Pipe) {
            return first;
        }
        let start = first.span();
        let mut alts = vec![first];
        while self.eat(&TokenKind::Pipe) {
            self.skip_newlines();
            alts.push(self.parse_single_pattern());
        }
        let end = alts.last().map(|p| p.span()).unwrap_or(start);
        Pattern::Or(alts, start.merge(end))
    }

    fn try_parse_pattern_bound(&mut self) -> Option<PatternBound> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.bump();
                Some(PatternBound::Int(n, tok.span))
            }
            TokenKind::Float(f) => {
                self.bump();
                Some(PatternBound::Float(f, tok.span))
            }
            TokenKind::Minus => {
                let next = self.peek_kind(1).clone();
                match next {
                    TokenKind::Int(n) => {
                        self.bump();
                        let end = self.bump().span;
                        Some(PatternBound::Int(-n, tok.span.merge(end)))
                    }
                    TokenKind::Float(f) => {
                        self.bump();
                        let end = self.bump().span;
                        Some(PatternBound::Float(-f, tok.span.merge(end)))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn parse_single_pattern(&mut self) -> Pattern {
        self.skip_newlines();
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::LParen => {
                self.bump();
                self.skip_newlines();
                let mut elems = Vec::new();
                let mut rest_pos: Option<usize> = None;
                let mut saw_comma = false;
                while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                    if self.eat(&TokenKind::DotDot) {
                        if rest_pos.is_some() {
                            self.diags.push(
                                Diagnostic::error("`..` can only be used once in a tuple pattern")
                                    .with_code("E0104")
                                    .with_label(self.cur().span, "duplicate `..`"),
                            );
                        } else {
                            rest_pos = Some(elems.len());
                        }
                    } else {
                        elems.push(self.parse_pattern());
                    }
                    self.skip_newlines();
                    if self.eat(&TokenKind::Comma) {
                        saw_comma = true;
                        self.skip_newlines();
                    } else {
                        break;
                    }
                }
                let end = self.expect(&TokenKind::RParen, "`)`").span;
                // Parenthesized grouping `(1 | 2)` vs tuple `(a, b)` / `()` / `(a,)` / `(..)`
                if elems.len() == 1 && !saw_comma && rest_pos.is_none() {
                    elems.into_iter().next().unwrap()
                } else {
                    Pattern::Tuple {
                        elems,
                        rest_pos,
                        span: tok.span.merge(end),
                    }
                }
            }
            TokenKind::LBracket => {
                self.bump();
                self.skip_newlines();
                let mut elems = Vec::new();
                let mut rest_pos: Option<usize> = None;
                let mut rest_binding: Option<(String, Span)> = None;
                while !self.at(&TokenKind::RBracket) && !self.at(&TokenKind::Eof) {
                    if self.eat(&TokenKind::DotDot) {
                        if rest_pos.is_some() {
                            self.diags.push(
                                Diagnostic::error("`..` can only be used once in a slice pattern")
                                    .with_code("E0104")
                                    .with_label(self.cur().span, "duplicate `..`"),
                            );
                        } else {
                            rest_pos = Some(elems.len());
                            if let TokenKind::Ident(ref rname) = self.cur().kind {
                                let rname_owned = rname.clone();
                                let rspan = self.bump().span;
                                if rname_owned != "_" {
                                    rest_binding = Some((rname_owned, rspan));
                                }
                            }
                        }
                    } else {
                        elems.push(self.parse_pattern());
                    }
                    self.skip_newlines();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    self.skip_newlines();
                }
                let end = self.expect(&TokenKind::RBracket, "`]`").span;
                Pattern::Slice {
                    elems,
                    rest_pos,
                    rest_binding,
                    span: tok.span.merge(end),
                }
            }
            TokenKind::DotDot | TokenKind::DotDotEq => {
                let inclusive = tok.kind == TokenKind::DotDotEq;
                self.bump();
                if let Some(end_bound) = self.try_parse_pattern_bound() {
                    let end_span = end_bound.span();
                    Pattern::Range {
                        start: None,
                        end: Some(end_bound),
                        inclusive,
                        span: tok.span.merge(end_span),
                    }
                } else {
                    self.diags.push(
                        Diagnostic::error("expected upper bound in range pattern")
                            .with_code("E0104")
                            .with_label(tok.span, "expected numeric bound after `..`"),
                    );
                    Pattern::Wildcard(tok.span)
                }
            }
            TokenKind::Int(_) | TokenKind::Float(_) | TokenKind::Minus => {
                let Some(start_bound) = self.try_parse_pattern_bound() else {
                    self.diags.push(
                        Diagnostic::error("expected numeric literal after `-` in pattern")
                            .with_code("E0104")
                            .with_label(tok.span, "expected number"),
                    );
                    self.bump();
                    return Pattern::Wildcard(tok.span);
                };
                let start_span = start_bound.span();
                if self.at(&TokenKind::DotDot) || self.at(&TokenKind::DotDotEq) {
                    let inclusive = self.cur().kind == TokenKind::DotDotEq;
                    let op_span = self.bump().span;
                    let end_bound = self.try_parse_pattern_bound();
                    if inclusive && end_bound.is_none() {
                        self.diags.push(
                            Diagnostic::error("inclusive range pattern `..=` requires an upper bound")
                                .with_code("E0104")
                                .with_label(op_span, "expected upper bound"),
                        );
                    }
                    let end_span = end_bound
                        .as_ref()
                        .map(|b| b.span())
                        .unwrap_or(op_span);
                    Pattern::Range {
                        start: Some(start_bound),
                        end: end_bound,
                        inclusive,
                        span: start_span.merge(end_span),
                    }
                } else {
                    match start_bound {
                        PatternBound::Int(n, sp) => Pattern::IntLit(n, sp),
                        PatternBound::Float(f, sp) => Pattern::FloatLit(f, sp),
                    }
                }
            }
            TokenKind::Ident(ref s) if s == "_" => {
                self.bump();
                Pattern::Wildcard(tok.span)
            }
            TokenKind::Ident(mut s) => {
                self.bump();
                // Binding `@` pattern: `x @ subpat`
                if self.eat(&TokenKind::At) {
                    let subpat = self.parse_single_pattern();
                    let end = subpat.span();
                    return Pattern::Binding {
                        name: s,
                        name_span: tok.span,
                        subpat: Box::new(subpat),
                        span: tok.span.merge(end),
                    };
                }
                let mut path = vec![s.clone()];
                let mut path_spans = vec![tok.span];
                let mut end = tok.span;
                while self.eat(&TokenKind::Dot) {
                    let (seg, seg_span) = self.expect_ident();
                    s.push('.');
                    s.push_str(&seg);
                    path.push(seg);
                    path_spans.push(seg_span);
                    end = seg_span;
                }
                let name_span = tok.span.merge(end);
                if self.eat(&TokenKind::LBrace) {
                    // Struct pattern: `Node { x, y: py, .. }`
                    self.skip_newlines();
                    let mut fields = Vec::new();
                    let mut has_rest = false;
                    while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                        if self.eat(&TokenKind::DotDot) {
                            has_rest = true;
                            self.skip_newlines();
                            self.eat(&TokenKind::Comma);
                            self.skip_newlines();
                            break;
                        }
                        let (fname, fspan) = self.expect_ident();
                        let (fpat, full_fspan) = if self.eat(&TokenKind::Colon) {
                            let p = self.parse_pattern();
                            let sp = fspan.merge(p.span());
                            (p, sp)
                        } else {
                            (Pattern::Ident(fname.clone(), fspan), fspan)
                        };
                        fields.push(StructFieldPat {
                            name: fname,
                            name_span: fspan,
                            pat: fpat,
                            span: full_fspan,
                        });
                        self.skip_newlines();
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                        self.skip_newlines();
                    }
                    let close = self.expect(&TokenKind::RBrace, "`}`").span;
                    Pattern::Struct {
                        path,
                        path_spans,
                        fields,
                        has_rest,
                        span: tok.span.merge(close),
                    }
                } else if self.eat(&TokenKind::LParen) {
                    // Enum variant pattern: positional `V(a, b, ..)` or named `V(width: w, ..)`
                    self.skip_newlines();
                    let mut args = Vec::new();
                    let mut named_args = Vec::new();
                    let mut has_rest = false;
                    while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                        if self.eat(&TokenKind::DotDot) {
                            has_rest = true;
                            self.skip_newlines();
                            self.eat(&TokenKind::Comma);
                            self.skip_newlines();
                            break;
                        }
                        if matches!(self.cur().kind, TokenKind::Ident(_))
                            && self.peek_kind(1) == &TokenKind::Colon
                        {
                            let (fname, fspan) = self.expect_ident();
                            self.bump(); // `:`
                            let fpat = self.parse_pattern();
                            let full_fspan = fspan.merge(fpat.span());
                            named_args.push(StructFieldPat {
                                name: fname,
                                name_span: fspan,
                                pat: fpat,
                                span: full_fspan,
                            });
                        } else {
                            args.push(self.parse_pattern());
                        }
                        self.skip_newlines();
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                        self.skip_newlines();
                    }
                    end = self.expect(&TokenKind::RParen, "`)`").span;
                    Pattern::Variant {
                        name: s,
                        name_span,
                        args,
                        named_args,
                        has_rest,
                        span: tok.span.merge(end),
                    }
                } else {
                    Pattern::Ident(s, name_span)
                }
            }
            TokenKind::KwTrue => {
                self.bump();
                Pattern::BoolLit(true, tok.span)
            }
            TokenKind::KwFalse => {
                self.bump();
                Pattern::BoolLit(false, tok.span)
            }
            TokenKind::Str(s) => {
                self.bump();
                Pattern::StrLit(s, tok.span)
            }
            _ => {
                self.diags.push(
                    Diagnostic::error(format!("expected pattern, found `{:?}`", tok.kind))
                        .with_code("E0104")
                        .with_label(tok.span, "expected pattern"),
                );
                self.bump();
                Pattern::Wildcard(tok.span)
            }
        }
    }

    // ---------- Pratt Expression Parser ----------

    fn parse_expr(&mut self) -> Expr {
        self.parse_bp(1)
    }

    fn parse_bp(&mut self, min_bp: u8) -> Expr {
        let mut lhs = self.parse_prefix();

        loop {
            // Allow line continuation for binary operators that start the next line (like `|>`, `.+`, etc.)
            let saved = self.pos;
            let mut crossed_nl = false;
            while self.at(&TokenKind::Newline) {
                self.bump();
                crossed_nl = true;
            }

            // If we crossed a newline, only continue for explicit line-continuation operators
            if crossed_nl {
                let is_cont = matches!(
                    self.cur().kind,
                    TokenKind::PipeGt
                        | TokenKind::DotPlus
                        | TokenKind::DotMinus
                        | TokenKind::DotStar
                        | TokenKind::DotSlash
                        | TokenKind::AmpAmp
                        | TokenKind::PipePipe
                );
                if !is_cont {
                    self.pos = saved;
                    break;
                }
            }

            // Assignment operators (lowest precedence, right-assoc: bp 2, 1)
            if let Some(assign_op) = self.peek_assign_op() {
                if 2 < min_bp {
                    self.pos = saved;
                    break;
                }
                self.bump();
                self.skip_newlines();
                let rhs = self.parse_bp(2);
                let span = lhs.span.merge(rhs.span);
                lhs = Expr {
                    kind: ExprKind::Assign {
                        op: assign_op,
                        target: Box::new(lhs),
                        value: Box::new(rhs),
                    },
                    span,
                };
                continue;
            }

            // `as Type` and `in [unit]` (bp 21, 22)
            if self.cur().kind == TokenKind::KwAs && 21 >= min_bp {
                self.bump();
                let ty = self.parse_type();
                let span = lhs.span.merge(ty.span);
                lhs = Expr {
                    kind: ExprKind::Cast {
                        expr: Box::new(lhs),
                        ty,
                    },
                    span,
                };
                continue;
            }
            if self.cur().kind == TokenKind::KwIn && 21 >= min_bp {
                self.bump();
                self.expect(&TokenKind::LBracket, "`[`");
                let unit = self.parse_unit_expr();
                let end = self.expect(&TokenKind::RBracket, "`]`").span;
                lhs = Expr {
                    span: lhs.span.merge(end),
                    kind: ExprKind::UnitConvert {
                        expr: Box::new(lhs),
                        unit,
                    },
                };
                continue;
            }

            // Range operators `..` and `..=` (bp 14)
            if matches!(self.cur().kind, TokenKind::DotDot | TokenKind::DotDotEq) && 14 >= min_bp {
                let inclusive = self.cur().kind == TokenKind::DotDotEq;
                if !inclusive && matches!(self.peek_kind(1), TokenKind::RBracket | TokenKind::Comma) {
                    self.pos = saved;
                    break;
                }
                self.bump();
                let rhs = self.parse_bp(15);
                let span = lhs.span.merge(rhs.span);
                lhs = Expr {
                    kind: ExprKind::Range {
                        start: Box::new(lhs),
                        end: Box::new(rhs),
                        inclusive,
                    },
                    span,
                };
                continue;
            }

            // Binary operators
            if let Some((op, l_bp, r_bp)) = infix_bp(&self.cur().kind) {
                if l_bp < min_bp {
                    self.pos = saved;
                    break;
                }
                self.bump();
                self.skip_newlines();
                let rhs = self.parse_bp(r_bp);
                let span = lhs.span.merge(rhs.span);
                lhs = Expr {
                    kind: ExprKind::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    span,
                };
                continue;
            }

            self.pos = saved;
            break;
        }

        lhs
    }

    fn peek_assign_op(&self) -> Option<AssignOp> {
        Some(match self.cur().kind {
            TokenKind::Eq => AssignOp::Assign,
            TokenKind::PlusEq => AssignOp::AddAssign,
            TokenKind::MinusEq => AssignOp::SubAssign,
            TokenKind::StarEq => AssignOp::MulAssign,
            TokenKind::SlashEq => AssignOp::DivAssign,
            TokenKind::DotPlusEq => AssignOp::DotAddAssign,
            TokenKind::DotMinusEq => AssignOp::DotSubAssign,
            TokenKind::DotStarEq => AssignOp::DotMulAssign,
            TokenKind::DotSlashEq => AssignOp::DotDivAssign,
            _ => return None,
        })
    }

    fn parse_prefix(&mut self) -> Expr {
        // Unary prefix operators: bp 23 (LOWER than `^` which is 26 on left,
        // so `-x^2` parses as `-(x^2)`, while `2^-3` calls `parse_bp(25)` -> calls `parse_prefix()` -> `2^(-3)`!)
        let start = self.cur().span;
        let unary = match self.cur().kind {
            TokenKind::Minus => Some(UnaryOp::Neg),
            TokenKind::Plus => Some(UnaryOp::Pos),
            TokenKind::Bang => Some(UnaryOp::Not),
            TokenKind::Tilde => Some(UnaryOp::BitNot),
            _ => None,
        };
        if let Some(op) = unary {
            self.bump();
            let expr = self.parse_bp(23);
            let span = start.merge(expr.span);
            return Expr {
                kind: ExprKind::Unary {
                    op,
                    expr: Box::new(expr),
                },
                span,
            };
        }

        let primary = self.parse_primary();
        self.parse_postfix(primary)
    }

    fn parse_postfix(&mut self, mut expr: Expr) -> Expr {
        loop {
            match self.cur().kind {
                TokenKind::Question => {
                    let end = self.bump().span;
                    expr = Expr {
                        span: expr.span.merge(end),
                        kind: ExprKind::Try(Box::new(expr)),
                    };
                }
                TokenKind::LParen if !self.cur().had_whitespace_before || matches!(expr.kind, ExprKind::Ident(_) | ExprKind::Field { .. }) => {
                    let (args, end) = self.parse_call_args();
                    expr = Expr {
                        span: expr.span.merge(end),
                        kind: ExprKind::Call {
                            callee: Box::new(expr),
                            args,
                            broadcast: false,
                        },
                    };
                }
                TokenKind::Dot => {
                    // Check for broadcasted call: `sin.(x)`
                    if self.peek_kind(1) == &TokenKind::LParen {
                        self.bump(); // `.`
                        let (args, end) = self.parse_call_args();
                        expr = Expr {
                            span: expr.span.merge(end),
                            kind: ExprKind::Call {
                                callee: Box::new(expr),
                                args,
                                broadcast: true,
                            },
                        };
                    } else {
                        let dot_span = self.bump().span; // `.`
                        let (field, end) = if let TokenKind::Ident(s) = self.cur().kind.clone() {
                            let sp = self.bump().span;
                            (s, sp)
                        } else {
                            let tok = self.cur().clone();
                            self.diags.push(
                                Diagnostic::error(format!(
                                    "expected identifier after `.`, found `{:?}`",
                                    tok.kind
                                ))
                                .with_code("E0101")
                                .with_label(dot_span, "expected field or method name"),
                            );
                            ("<error>".to_string(), dot_span)
                        };
                        expr = Expr {
                            span: expr.span.merge(end),
                            kind: ExprKind::Field {
                                target: Box::new(expr),
                                name: field,
                                name_span: end,
                            },
                        };
                    }
                }
                TokenKind::LBracket => {
                    // Disambiguate `a[i]` (no whitespace before `[`) vs `9.81 [m/s^2]` / `9.81[m/s^2]`
                    // Number literals cannot be indexed, so `[unit]` is valid with or without a space
                    // whenever the bracket opens a unit expression (`[N]`, `[m/s^2]`, `[1/s]`, `[(m/s)^2]`).
                    let numeric_unit_attach = matches!(
                        expr.kind,
                        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Imag(_)
                    ) && (matches!(
                        self.peek_kind(1),
                        TokenKind::Ident(_) | TokenKind::LParen
                    ) || (matches!(self.peek_kind(1), TokenKind::Int(1))
                        && matches!(self.peek_kind(2), TokenKind::Slash | TokenKind::Caret)));
                    if self.cur().had_whitespace_before || numeric_unit_attach {
                        self.bump(); // `[`
                        let unit = self.parse_unit_expr();
                        let end = self.expect(&TokenKind::RBracket, "`]`").span;
                        expr = Expr {
                            span: expr.span.merge(end),
                            kind: ExprKind::UnitAttach {
                                expr: Box::new(expr),
                                unit,
                            },
                        };
                    } else {
                        self.bump(); // `[`
                        let mut indices = Vec::new();
                        self.skip_newlines();
                        while !self.at(&TokenKind::RBracket) && !self.at(&TokenKind::Eof) {
                            indices.push(self.parse_index_arg());
                            self.skip_newlines();
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                            self.skip_newlines();
                        }
                        let end = self.expect(&TokenKind::RBracket, "`]`").span;
                        expr = Expr {
                            span: expr.span.merge(end),
                            kind: ExprKind::Index {
                                target: Box::new(expr),
                                indices,
                            },
                        };
                    }
                }
                // Struct literal on path: `RlcState { i: 0.0 [A], v_c: 0.0 [V] }` or `RlcState.deriv { ... }`
                TokenKind::LBrace if !self.disallow_struct_lit && is_struct_lit_path(&expr) => {
                    let (path, path_spans) = extract_path(&expr);
                    let (fields, field_spans, end) = self.parse_struct_init_fields();
                    expr = Expr {
                        span: expr.span.merge(end),
                        kind: ExprKind::StructInit {
                            path,
                            path_spans,
                            fields,
                            field_spans,
                        },
                    };
                }
                _ => break,
            }
        }
        expr
    }

    fn parse_call_args(&mut self) -> (Vec<CallArg>, Span) {
        self.bump(); // `(`
        let mut args = Vec::new();
        self.skip_newlines();
        while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
            if matches!(self.cur().kind, TokenKind::Ident(_))
                && self.peek_kind(1) == &TokenKind::Colon
            {
                let (name, nspan) = self.expect_ident();
                self.bump(); // `:`
                let value = self.parse_expr();
                args.push(CallArg {
                    name: Some(name),
                    name_span: Some(nspan),
                    value,
                });
            } else {
                let value = self.parse_expr();
                args.push(CallArg {
                    name: None,
                    name_span: None,
                    value,
                });
            }
            self.skip_newlines();
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            self.skip_newlines();
        }
        let end = self.expect(&TokenKind::RParen, "`)`").span;
        (args, end)
    }

    fn parse_index_arg(&mut self) -> IndexArg {
        if self.eat(&TokenKind::DotDot) {
            if self.at(&TokenKind::Comma) || self.at(&TokenKind::RBracket) {
                IndexArg::FullRange
            } else {
                let end = self.parse_expr();
                IndexArg::Range {
                    start: None,
                    end: Some(end),
                    inclusive: false,
                }
            }
        } else if self.eat(&TokenKind::DotDotEq) {
            let end = self.parse_expr();
            IndexArg::Range {
                start: None,
                end: Some(end),
                inclusive: true,
            }
        } else {
            let e = self.parse_expr();
            match e.kind {
                ExprKind::Range {
                    start,
                    end,
                    inclusive,
                } => IndexArg::Range {
                    start: Some(*start),
                    end: Some(*end),
                    inclusive,
                },
                _ => {
                    if self.eat(&TokenKind::DotDot) {
                        IndexArg::Range {
                            start: Some(e),
                            end: None,
                            inclusive: false,
                        }
                    } else {
                        IndexArg::Expr(e)
                    }
                }
            }
        }
    }

    fn parse_struct_init_fields(&mut self) -> (Vec<(String, Expr)>, Vec<Span>, Span) {
        self.bump(); // `{`
        let mut fields = Vec::new();
        let mut field_spans = Vec::new();
        self.skip_separators();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let before = self.pos;
            let (name, name_span) = self.expect_ident();
            self.expect(&TokenKind::Colon, "`:`");
            let val = self.parse_expr();
            fields.push((name, val));
            field_spans.push(name_span);
            self.eat(&TokenKind::Comma);
            self.skip_separators();
            if self.pos == before {
                self.bump();
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}`").span;
        (fields, field_spans, end)
    }

    fn parse_primary(&mut self) -> Expr {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.bump();
                Expr {
                    kind: ExprKind::Int(n),
                    span: tok.span,
                }
            }
            TokenKind::Float(x) => {
                self.bump();
                Expr {
                    kind: ExprKind::Float(x),
                    span: tok.span,
                }
            }
            TokenKind::Imag(y) => {
                self.bump();
                Expr {
                    kind: ExprKind::Imag(y),
                    span: tok.span,
                }
            }
            TokenKind::KwTrue => {
                self.bump();
                Expr {
                    kind: ExprKind::Bool(true),
                    span: tok.span,
                }
            }
            TokenKind::KwFalse => {
                self.bump();
                Expr {
                    kind: ExprKind::Bool(false),
                    span: tok.span,
                }
            }
            TokenKind::Str(s) => {
                self.bump();
                Expr {
                    kind: ExprKind::Str(s),
                    span: tok.span,
                }
            }
            TokenKind::InterpStr(raw) => {
                self.bump();
                let parts = self.parse_interp_parts(&raw, tok.span);
                Expr {
                    kind: ExprKind::InterpStr(parts),
                    span: tok.span,
                }
            }
            TokenKind::Bytes(b) => {
                self.bump();
                Expr {
                    kind: ExprKind::Bytes(b),
                    span: tok.span,
                }
            }
            TokenKind::Ident(s) => {
                self.bump();
                Expr {
                    kind: ExprKind::Ident(s),
                    span: tok.span,
                }
            }
            TokenKind::LParen => {
                self.bump();
                self.skip_newlines();
                if self.at(&TokenKind::RParen) {
                    let end = self.bump().span;
                    return Expr {
                        kind: ExprKind::Tuple(Vec::new()),
                        span: tok.span.merge(end),
                    };
                }
                let first = self.parse_expr();
                self.skip_newlines();
                if self.eat(&TokenKind::Comma) {
                    let mut elems = vec![first];
                    self.skip_newlines();
                    while !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                        elems.push(self.parse_expr());
                        self.skip_newlines();
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                        self.skip_newlines();
                    }
                    let end = self.expect(&TokenKind::RParen, "`)`").span;
                    Expr {
                        kind: ExprKind::Tuple(elems),
                        span: tok.span.merge(end),
                    }
                } else {
                    let end = self.expect(&TokenKind::RParen, "`)`").span;
                    Expr {
                        kind: first.kind,
                        span: tok.span.merge(end),
                    }
                }
            }
            TokenKind::LBracket => self.parse_array_or_set_builder(),
            TokenKind::Pipe | TokenKind::PipePipe => self.parse_closure(),
            TokenKind::LBrace => {
                let blk = self.parse_block();
                let span = blk.span;
                Expr {
                    kind: ExprKind::Block(blk),
                    span,
                }
            }
            TokenKind::KwIf => self.parse_if(),
            TokenKind::KwMatch => self.parse_match(),
            _ => {
                self.diags.push(
                    Diagnostic::error(format!("expected expression, found `{:?}`", tok.kind))
                        .with_code("E0105")
                        .with_label(tok.span, "expected expression"),
                );
                self.bump();
                Expr {
                    kind: ExprKind::Int(0),
                    span: tok.span,
                }
            }
        }
    }

    fn parse_array_or_set_builder(&mut self) -> Expr {
        let start = self.bump().span; // `[`
        self.skip_newlines();
        if self.at(&TokenKind::RBracket) {
            let end = self.bump().span;
            return Expr {
                kind: ExprKind::Array { rows: Vec::new() },
                span: start.merge(end),
            };
        }

        // Comprehension: `[for pat in iter [if cond] { body }]`
        if self.at(&TokenKind::KwFor) {
            self.bump(); // `for`
            let pat = self.parse_pattern();
            self.expect(&TokenKind::KwIn, "`in`");
            let prev = self.disallow_struct_lit;
            self.disallow_struct_lit = true;
            let iter = self.parse_expr();
            self.disallow_struct_lit = prev;
            self.skip_newlines();
            let filter = if self.eat(&TokenKind::KwIf) {
                let prev = self.disallow_struct_lit;
                self.disallow_struct_lit = true;
                let cond = self.parse_expr();
                self.disallow_struct_lit = prev;
                Some(Box::new(cond))
            } else {
                None
            };
            self.skip_newlines();
            let blk = self.parse_block();
            let body_span = blk.span;
            self.skip_newlines();
            let end = self.expect(&TokenKind::RBracket, "`]`").span;
            return Expr {
                kind: ExprKind::SetBuilder {
                    body: Box::new(Expr {
                        kind: ExprKind::Block(blk),
                        span: body_span,
                    }),
                    generators: vec![(pat, iter)],
                    filter,
                },
                span: start.merge(end),
            };
        }

        let first = self.parse_expr();
        self.skip_newlines();

        if self.at(&TokenKind::Pipe) {
            let pipe_span = self.cur().span;
            self.diags.push(
                Diagnostic::error(
                    "unexpected `|` in array literal; use `[for pat in iter { expr }]` for comprehensions",
                )
                .with_code("E0102")
                .with_label(pipe_span, "old set-builder `|` syntax is not supported"),
            );
            let mut depth = 1usize;
            while !self.at(&TokenKind::Eof) && depth > 0 {
                match self.cur().kind {
                    TokenKind::LBracket => depth += 1,
                    TokenKind::RBracket => depth -= 1,
                    _ => {}
                }
                self.bump();
            }
            let end = self.tokens[self.pos.saturating_sub(1)].span;
            return Expr {
                kind: ExprKind::Array { rows: vec![vec![first]] },
                span: start.merge(end),
            };
        }

        // Vector or 2D Matrix literal (`;` separates rows)
        let mut rows = Vec::new();
        let mut cur_row = vec![first];
        while !self.at(&TokenKind::RBracket) && !self.at(&TokenKind::Eof) {
            if self.eat(&TokenKind::Semi) {
                rows.push(cur_row);
                cur_row = Vec::new();
                self.skip_newlines();
                if self.at(&TokenKind::RBracket) {
                    break;
                }
                cur_row.push(self.parse_expr());
            } else if self.eat(&TokenKind::Comma) {
                self.skip_newlines();
                if self.at(&TokenKind::RBracket) {
                    break;
                }
                cur_row.push(self.parse_expr());
            } else {
                self.skip_newlines();
                break;
            }
            self.skip_newlines();
        }
        if !cur_row.is_empty() {
            rows.push(cur_row);
        }
        let end = self.expect(&TokenKind::RBracket, "`]`").span;
        Expr {
            kind: ExprKind::Array { rows },
            span: start.merge(end),
        }
    }

    fn parse_closure(&mut self) -> Expr {
        let start = self.cur().span;
        let mut params = Vec::new();
        if self.eat(&TokenKind::PipePipe) {
            // zero-arg closure `|| expr`
        } else {
            self.bump(); // `|`
            while !self.at(&TokenKind::Pipe) && !self.at(&TokenKind::Eof) {
                let is_mut = self.eat(&TokenKind::KwMut);
                let (name, name_span) = self.expect_ident();
                let ty = if self.eat(&TokenKind::Colon) {
                    Some(self.parse_type())
                } else {
                    None
                };
                params.push((is_mut, name, name_span, ty));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::Pipe, "`|`");
        }
        let ret_ty = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_type())
        } else {
            None
        };
        let body = self.parse_expr();
        let span = start.merge(body.span);
        Expr {
            kind: ExprKind::Closure {
                params,
                ret_ty,
                body: Box::new(body),
            },
            span,
        }
    }

    fn parse_if(&mut self) -> Expr {
        let start = self.bump().span; // `if`
        let prev = self.disallow_struct_lit;
        self.disallow_struct_lit = true;
        let cond = self.parse_expr();
        self.disallow_struct_lit = prev;

        let then_branch = self.parse_block();
        let mut end = then_branch.span;
        let else_branch = if self.at_ignore_nl(&TokenKind::KwElse) {
            self.skip_newlines();
            self.bump(); // `else`
            self.skip_newlines();
            let e = if self.at(&TokenKind::KwIf) {
                self.parse_if()
            } else {
                let b = self.parse_block();
                let sp = b.span;
                Expr {
                    kind: ExprKind::Block(b),
                    span: sp,
                }
            };
            end = e.span;
            Some(Box::new(e))
        } else {
            None
        };
        Expr {
            kind: ExprKind::If {
                cond: Box::new(cond),
                then_branch,
                else_branch,
            },
            span: start.merge(end),
        }
    }

    fn parse_match(&mut self) -> Expr {
        let start = self.bump().span; // `match`
        let prev = self.disallow_struct_lit;
        self.disallow_struct_lit = true;
        let scrutinee = self.parse_expr();
        self.disallow_struct_lit = prev;

        self.expect(&TokenKind::LBrace, "`{`");
        let mut arms = Vec::new();
        self.skip_separators();
        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let before = self.pos;
            let arm_start = self.cur().span;
            let pat = self.parse_pattern();
            let guard = if self.eat(&TokenKind::KwIf) {
                Some(self.parse_expr())
            } else {
                None
            };
            self.expect(&TokenKind::FatArrow, "`=>`");
            self.skip_newlines();
            let body = self.parse_expr();
            let span = arm_start.merge(body.span);
            arms.push(MatchArm {
                pat,
                guard,
                body,
                span,
            });
            self.eat(&TokenKind::Comma);
            self.skip_separators();
            if self.pos == before {
                self.bump();
            }
        }
        let end = self.expect(&TokenKind::RBrace, "`}`").span;
        Expr {
            kind: ExprKind::Match {
                scrutinee: Box::new(scrutinee),
                arms,
            },
            span: start.merge(end),
        }
    }

    fn parse_interp_parts(&mut self, raw: &str, span: Span) -> Vec<InterpPart> {
        let mut parts = Vec::new();
        let mut i = 0;
        let bytes = raw.as_bytes();
        let mut lit = String::new();

        while i < bytes.len() {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                match bytes[i + 1] {
                    b'$' => {
                        lit.push('$');
                        i += 2;
                        continue;
                    }
                    b'\\' => {
                        lit.push('\\');
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
            if bytes[i] == b'$' && bytes.get(i + 1) == Some(&b'{') {
                if !lit.is_empty() {
                    parts.push(InterpPart::Literal(std::mem::take(&mut lit)));
                }
                i += 2;
                let expr_start = i;
                let mut depth = 1u32;
                let mut nested_quote: Option<u8> = None;
                while i < bytes.len() && depth > 0 {
                    let b = bytes[i];
                    if let Some(nq) = nested_quote {
                        if b == b'\\' && i + 1 < bytes.len() {
                            i += 2;
                            continue;
                        }
                        if b == nq {
                            nested_quote = None;
                        }
                        i += 1;
                        continue;
                    }
                    if b == b'"' || b == b'\'' {
                        nested_quote = Some(b);
                    } else if b == b'{' {
                        depth += 1;
                    } else if b == b'}' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    i += 1;
                }
                let inner = &raw[expr_start..i];
                if i < bytes.len() {
                    i += 1; // skip '}'
                }
                // Split optional format specifier `:spec` outside brackets/parens
                let (expr_src, fmt_spec) = split_format_spec(inner);
                let (parsed, d) = parse_expr_str(self.file, expr_src);
                let base_offset = span.start.saturating_add(1 + expr_start as u32);
                self.diags.extend(d);
                if let Some(mut expr) = parsed {
                    shift_expr_spans(&mut expr, base_offset);
                    parts.push(InterpPart::Expr {
                        expr,
                        format_spec: fmt_spec.map(|s| s.to_string()),
                    });
                } else {
                    parts.push(InterpPart::Expr {
                        expr: Expr {
                            kind: ExprKind::Str(String::new()),
                            span,
                        },
                        format_spec: None,
                    });
                }
            } else {
                let ch = raw[i..].chars().next().unwrap();
                lit.push(ch);
                i += ch.len_utf8();
            }
        }
        if !lit.is_empty() {
            parts.push(InterpPart::Literal(lit));
        }
        parts
    }
}

fn shift_span(span: &mut Span, delta: u32) {
    span.start = span.start.saturating_add(delta);
    span.end = span.end.saturating_add(delta);
}

fn shift_expr_spans(expr: &mut Expr, delta: u32) {
    shift_span(&mut expr.span, delta);
    match &mut expr.kind {
        ExprKind::Unary { expr: e, .. }
        | ExprKind::UnitAttach { expr: e, .. }
        | ExprKind::UnitConvert { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Try(e) => shift_expr_spans(e, delta),
        ExprKind::Binary { lhs, rhs, .. } => {
            shift_expr_spans(lhs, delta);
            shift_expr_spans(rhs, delta);
        }
        ExprKind::Assign { target, value, .. } => {
            shift_expr_spans(target, delta);
            shift_expr_spans(value, delta);
        }
        ExprKind::Call { callee, args, .. } => {
            shift_expr_spans(callee, delta);
            for a in args {
                shift_expr_spans(&mut a.value, delta);
            }
        }
        ExprKind::Field {
            target, name_span, ..
        } => {
            shift_expr_spans(target, delta);
            shift_span(name_span, delta);
        }
        ExprKind::Index { target, indices } => {
            shift_expr_spans(target, delta);
            for idx in indices {
                match idx {
                    IndexArg::Expr(e) => shift_expr_spans(e, delta),
                    IndexArg::Range { start, end, .. } => {
                        if let Some(s) = start {
                            shift_expr_spans(s, delta);
                        }
                        if let Some(e) = end {
                            shift_expr_spans(e, delta);
                        }
                    }
                    IndexArg::FullRange => {}
                }
            }
        }
        ExprKind::Tuple(es) => {
            for e in es {
                shift_expr_spans(e, delta);
            }
        }
        ExprKind::Array { rows } => {
            for r in rows {
                for e in r {
                    shift_expr_spans(e, delta);
                }
            }
        }
        ExprKind::Range { start, end, .. } => {
            shift_expr_spans(start, delta);
            shift_expr_spans(end, delta);
        }
        _ => {}
    }
}

fn split_format_spec(s: &str) -> (&str, Option<&str>) {
    let mut depth = 0i32;
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_quote = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ':' if depth == 0 => return (&s[..idx], Some(&s[idx + 1..])),
            _ => {}
        }
    }
    (s, None)
}

fn is_ident_path(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Ident(_) => true,
        ExprKind::Field { target, .. } => is_ident_path(target),
        _ => false,
    }
}

fn is_struct_lit_path(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Ident(name) => name.chars().next().is_some_and(|c| c.is_uppercase()),
        ExprKind::Field { target, name, .. } => {
            is_ident_path(target)
                && (name.chars().next().is_some_and(|c| c.is_uppercase())
                    || is_struct_lit_path(target))
        }
        _ => false,
    }
}

fn extract_path(expr: &Expr) -> (Vec<String>, Vec<Span>) {
    match &expr.kind {
        ExprKind::Ident(s) => (vec![s.clone()], vec![expr.span]),
        ExprKind::Field {
            target,
            name,
            name_span,
        } => {
            let (mut p, mut s) = extract_path(target);
            p.push(name.clone());
            s.push(*name_span);
            (p, s)
        }
        _ => (Vec::new(), Vec::new()),
    }
}

/// Returns `(BinaryOp, left_bp, right_bp)` for infix operators.
fn infix_bp(kind: &TokenKind) -> Option<(BinaryOp, u8, u8)> {
    Some(match kind {
        TokenKind::PipePipe => (BinaryOp::Or, 5, 6),
        TokenKind::AmpAmp => (BinaryOp::And, 7, 8),
        TokenKind::EqEq => (BinaryOp::Eq, 9, 10),
        TokenKind::BangEq => (BinaryOp::Ne, 9, 10),
        TokenKind::Lt => (BinaryOp::Lt, 9, 10),
        TokenKind::LtEq => (BinaryOp::Le, 9, 10),
        TokenKind::Gt => (BinaryOp::Gt, 9, 10),
        TokenKind::GtEq => (BinaryOp::Ge, 9, 10),
        TokenKind::DotEqEq => (BinaryOp::DotEq, 9, 10),
        TokenKind::DotBangEq => (BinaryOp::DotNe, 9, 10),
        TokenKind::DotLt => (BinaryOp::DotLt, 9, 10),
        TokenKind::DotLtEq => (BinaryOp::DotLe, 9, 10),
        TokenKind::DotGt => (BinaryOp::DotGt, 9, 10),
        TokenKind::DotGtEq => (BinaryOp::DotGe, 9, 10),
        TokenKind::PipeGt => (BinaryOp::Pipe, 11, 12),
        TokenKind::Plus => (BinaryOp::Add, 16, 17),
        TokenKind::Minus => (BinaryOp::Sub, 16, 17),
        TokenKind::DotPlus => (BinaryOp::DotAdd, 16, 17),
        TokenKind::DotMinus => (BinaryOp::DotSub, 16, 17),
        TokenKind::Star => (BinaryOp::Mul, 18, 19),
        TokenKind::Slash => (BinaryOp::Div, 18, 19),
        TokenKind::Backslash => (BinaryOp::Solve, 18, 19),
        TokenKind::Percent => (BinaryOp::Rem, 18, 19),
        TokenKind::DotStar => (BinaryOp::DotMul, 18, 19),
        TokenKind::DotSlash => (BinaryOp::DotDiv, 18, 19),
        // Power is right-associative and tighter than unary `-` (23)!
        TokenKind::Caret => (BinaryOp::Pow, 26, 25),
        TokenKind::DotCaret => (BinaryOp::DotPow, 26, 25),
        _ => return None,
    })
}
