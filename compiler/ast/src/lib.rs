//! Typed Abstract Syntax Tree for SciScript.

use sciscript_span::Span;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct Program {
    pub items: Vec<Item>,
}

/// A parsed SciScript package/module source (e.g. `std.plot` or a user package).
///
/// Packages are defined in regular SciScript `.sci` files (using `extern type` and
/// `extern "C" fn` to bind to native C ABI symbols) so the type checker and MIR
/// lowerer never need hardcoded knowledge of standard-library or third-party packages.
#[derive(Clone, Debug)]
pub struct PackageSource {
    /// Full module path segments, e.g. `["std", "plot"]` or `["mypkg"]`.
    pub path: Vec<String>,
    /// Short module name exposed when imported (typically the last segment, e.g. `"plot"`).
    pub name: String,
    /// Optional module-level documentation comment.
    pub doc: Option<String>,
    /// Filesystem path of the package `.sci` file when loaded from disk (None for embedded stdlib).
    pub source_path: Option<PathBuf>,
    /// Parsed AST of the package `.sci` file.
    pub program: Program,
}

#[derive(Clone, Debug)]
pub struct Attribute {
    pub name: String,
    pub args: Vec<String>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub doc: Option<String>,
    pub attrs: Vec<Attribute>,
    pub is_pub: bool,
    pub kind: ItemKind,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum ItemKind {
    Use(UseDecl),
    Fn(FnDecl),
    ExternFn(ExternFnDecl),
    ExternType(ExternTypeDecl),
    Struct(StructDecl),
    Enum(EnumDecl),
    Trait(TraitDecl),
    Impl(ImplDecl),
    TypeAlias(TypeAliasDecl),
    UnitDecl(UnitDecl),
    DimDecl(DimDecl),
    Const(ConstDecl),
}

#[derive(Clone, Debug)]
pub struct ExternFnDecl {
    pub abi: String,
    pub symbol: String,
    pub name: String,
    pub name_span: Span,
    pub generics: Vec<GenericParam>,
    pub params: Vec<Param>,
    pub ret_ty: Option<TypeExpr>,
}

#[derive(Clone, Debug)]
pub struct ExternTypeDecl {
    pub name: String,
    pub name_span: Span,
    pub fields: Vec<StructField>,
}

#[derive(Clone, Debug)]
pub struct UseDecl {
    pub path: Vec<String>,
    pub path_spans: Vec<Span>,
    pub alias: Option<String>,
    pub alias_span: Option<Span>,
    pub imports: Option<Vec<String>>,
    pub import_spans: Vec<Span>,
}

#[derive(Clone, Debug)]
pub struct GenericParam {
    pub kind: GenericParamKind,
    pub name: String,
    pub bound: Option<String>,
    pub span: Span,
}

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum GenericParamKind {
    Type,
    ConstInt,
    Dim,
}

#[derive(Clone, Debug)]
pub struct Param {
    pub is_mut: bool,
    pub name: String,
    pub name_span: Span,
    pub ty: TypeExpr,
    pub default: Option<Expr>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct FnDecl {
    pub doc: Option<String>,
    pub attrs: Vec<Attribute>,
    pub is_pub: bool,
    pub name: String,
    pub name_span: Span,
    pub generics: Vec<GenericParam>,
    pub params: Vec<Param>,
    pub ret_ty: Option<TypeExpr>,
    pub body: Block,
}

#[derive(Clone, Debug)]
pub struct StructField {
    pub doc: Option<String>,
    pub attrs: Vec<Attribute>,
    pub is_pub: bool,
    pub name: String,
    pub name_span: Span,
    pub ty: TypeExpr,
    pub default: Option<Expr>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct StructDecl {
    pub name: String,
    pub name_span: Span,
    pub generics: Vec<GenericParam>,
    pub fields: Vec<StructField>,
}

#[derive(Clone, Debug)]
pub struct EnumVariant {
    pub doc: Option<String>,
    pub name: String,
    pub name_span: Span,
    pub fields: Vec<(Option<String>, TypeExpr)>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct EnumDecl {
    pub name: String,
    pub name_span: Span,
    pub generics: Vec<GenericParam>,
    pub variants: Vec<EnumVariant>,
}

#[derive(Clone, Debug)]
pub struct TraitDecl {
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub methods: Vec<FnSignature>,
}

#[derive(Clone, Debug)]
pub struct FnSignature {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: Option<TypeExpr>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct ImplDecl {
    pub generics: Vec<GenericParam>,
    pub trait_name: Option<String>,
    pub target_ty: TypeExpr,
    pub methods: Vec<FnDecl>,
}

#[derive(Clone, Debug)]
pub struct TypeAliasDecl {
    pub name: String,
    pub name_span: Span,
    pub ty: TypeExpr,
}

#[derive(Clone, Debug)]
pub struct UnitDecl {
    pub name: String,
    pub name_span: Span,
    pub expr: Expr,
}

#[derive(Clone, Debug)]
pub struct DimDecl {
    pub name: String,
    pub name_span: Span,
    pub unit_expr: UnitExpr,
}

#[derive(Clone, Debug)]
pub struct ConstDecl {
    pub name: String,
    pub name_span: Span,
    pub ty: TypeExpr,
    pub value: Expr,
}

// ---------- Types & Unit Expressions ----------

#[derive(Clone, Debug)]
pub struct TypeExpr {
    pub kind: TypeKind,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum TypeKind {
    Path {
        name: String,
        args: Vec<TypeArg>,
    },
    Unit {
        inner: Box<TypeExpr>,
        unit: UnitExpr,
    },
    Tuple(Vec<TypeExpr>),
    Fn {
        params: Vec<TypeExpr>,
        ret: Box<TypeExpr>,
    },
}

#[derive(Clone, Debug)]
pub enum TypeArg {
    Type(TypeExpr),
    ConstInt(i64),
    Dynamic, // `?`
}

#[derive(Clone, Debug, PartialEq)]
pub enum UnitExpr {
    Atom(String),
    Mul(Box<UnitExpr>, Box<UnitExpr>),
    Div(Box<UnitExpr>, Box<UnitExpr>),
    Pow(Box<UnitExpr>, i16, i16), // numerator, denominator
}

// ---------- Statements & Blocks ----------

#[derive(Clone, Debug)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum StmtKind {
    Let {
        pat: Pattern,
        ty: Option<TypeExpr>,
        value: Expr,
    },
    Var {
        name: String,
        name_span: Span,
        ty: Option<TypeExpr>,
        value: Expr,
    },
    Return(Option<Expr>),
    Break,
    Continue,
    Assert {
        cond: Expr,
        message: Option<Expr>,
    },
    For {
        pat: Pattern,
        iter: Expr,
        body: Block,
    },
    While {
        cond: Expr,
        body: Block,
    },
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub enum PatternBound {
    Int(i64, Span),
    Float(f64, Span),
}

impl PatternBound {
    pub fn span(&self) -> Span {
        match self {
            PatternBound::Int(_, s) | PatternBound::Float(_, s) => *s,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StructFieldPat {
    pub name: String,
    pub name_span: Span,
    pub pat: Pattern,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum Pattern {
    Ident(String, Span),
    Wildcard(Span),
    Tuple {
        elems: Vec<Pattern>,
        rest_pos: Option<usize>,
        span: Span,
    },
    Variant {
        name: String,
        name_span: Span,
        args: Vec<Pattern>,
        named_args: Vec<StructFieldPat>,
        has_rest: bool,
        span: Span,
    },
    Struct {
        path: Vec<String>,
        path_spans: Vec<Span>,
        fields: Vec<StructFieldPat>,
        has_rest: bool,
        span: Span,
    },
    Slice {
        elems: Vec<Pattern>,
        rest_pos: Option<usize>,
        rest_binding: Option<(String, Span)>,
        span: Span,
    },
    Or(Vec<Pattern>, Span),
    Binding {
        name: String,
        name_span: Span,
        subpat: Box<Pattern>,
        span: Span,
    },
    Range {
        start: Option<PatternBound>,
        end: Option<PatternBound>,
        inclusive: bool,
        span: Span,
    },
    IntLit(i64, Span),
    FloatLit(f64, Span),
    BoolLit(bool, Span),
    StrLit(String, Span),
}

impl Pattern {
    pub fn span(&self) -> Span {
        match self {
            Pattern::Ident(_, s)
            | Pattern::Wildcard(s)
            | Pattern::Tuple { span: s, .. }
            | Pattern::Variant { span: s, .. }
            | Pattern::Struct { span: s, .. }
            | Pattern::Slice { span: s, .. }
            | Pattern::Or(_, s)
            | Pattern::Binding { span: s, .. }
            | Pattern::Range { span: s, .. }
            | Pattern::IntLit(_, s)
            | Pattern::FloatLit(_, s)
            | Pattern::BoolLit(_, s)
            | Pattern::StrLit(_, s) => *s,
        }
    }
}

// ---------- Expressions ----------

#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum UnaryOp {
    Neg,
    Pos,
    Not,
    BitNot,
}

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Solve, // `\`
    Rem,
    Pow,
    // Broadcast elementwise
    DotAdd,
    DotSub,
    DotMul,
    DotDiv,
    DotPow,
    DotEq,
    DotNe,
    DotLt,
    DotLe,
    DotGt,
    DotGe,
    // Comparison & logical
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Pipe,
}

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    DotAddAssign,
    DotSubAssign,
    DotMulAssign,
    DotDivAssign,
}

#[derive(Clone, Debug)]
pub struct CallArg {
    pub name: Option<String>,
    pub name_span: Option<Span>,
    pub value: Expr,
}

#[derive(Clone, Debug)]
pub enum IndexArg {
    Expr(Expr),
    FullRange, // `..`
    Range {
        start: Option<Expr>,
        end: Option<Expr>,
        inclusive: bool,
    },
}

#[derive(Clone, Debug)]
pub struct MatchArm {
    pub pat: Pattern,
    pub guard: Option<Expr>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum InterpPart {
    Literal(String),
    Expr { expr: Expr, format_spec: Option<String> },
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Imag(f64),
    Bool(bool),
    Str(String),
    InterpStr(Vec<InterpPart>),
    Bytes(Vec<u8>),
    Ident(String),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        target: Box<Expr>,
        value: Box<Expr>,
    },
    UnitAttach {
        expr: Box<Expr>,
        unit: UnitExpr,
    },
    UnitConvert {
        expr: Box<Expr>,
        unit: UnitExpr,
    },
    Cast {
        expr: Box<Expr>,
        ty: TypeExpr,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<CallArg>,
        broadcast: bool,
    },
    Field {
        target: Box<Expr>,
        name: String,
        name_span: Span,
    },
    Index {
        target: Box<Expr>,
        indices: Vec<IndexArg>,
    },
    Try(Box<Expr>),
    Tuple(Vec<Expr>),
    /// 1D vector `[a, b, c]` or 2D matrix `[a, b; c, d]`
    Array {
        rows: Vec<Vec<Expr>>,
    },
    /// Comprehension `[for pat in iter [if filter] { body }]`
    SetBuilder {
        body: Box<Expr>,
        generators: Vec<(Pattern, Expr)>,
        filter: Option<Box<Expr>>,
    },
    Closure {
        params: Vec<(bool, String, Span, Option<TypeExpr>)>,
        ret_ty: Option<TypeExpr>,
        body: Box<Expr>,
    },
    Block(Block),
    If {
        cond: Box<Expr>,
        then_branch: Block,
        else_branch: Option<Box<Expr>>,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    StructInit {
        path: Vec<String>,
        path_spans: Vec<Span>,
        fields: Vec<(String, Expr)>,
        field_spans: Vec<Span>,
    },
    Range {
        start: Box<Expr>,
        end: Box<Expr>,
        inclusive: bool,
    },
}
