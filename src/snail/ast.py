"""Immutable syntax nodes for Snail.

Grammar list wrappers become tuples, identifiers become strings, and literal
values are decoded. Parentheses are retained; an empty pair represents unit.
A list keeps whether it was written with a trailing comma, so that a formatter
can write it back as it was laid out. A comment block is kept, as its lines,
by the node whose line it is written above. All nodes carry their own source
location. No parsing or type checking lives here.
Precedence levels of the grammar are not classes here: an operand is any Expr.
A node is equal only to itself, so a declaration keys what is made of it.

A type is an expression too: `Box(i32)` is a call and `&T` a unary `&`. Every
name is one kind of identifier, so whether a name stands for a type, a
function or a value is the checker's to say.
"""

from dataclasses import dataclass

from . import vocab
from .tree import Node, format_tree

__all__ = [
    "ArrayExpr",
    "BaseNode",
    "BinaryExpr",
    "BindPattern",
    "Block",
    "BoolExpr",
    "CallExpr",
    "CaseExpr",
    "CasePattern",
    "Constant",
    "ConstructionExpr",
    "Def",
    "DerefExpr",
    "DotExpr",
    "Enum",
    "EnumCase",
    "Export",
    "Expr",
    "ExprStatement",
    "Field",
    "FieldPattern",
    "FloatExpr",
    "FmtExpr",
    "FnType",
    "Formal",
    "IfExpr",
    "Impl",
    "Import",
    "IndexExpr",
    "IntExpr",
    "Item",
    "LambdaExpr",
    "LambdaParam",
    "LetStatement",
    "LiteralPattern",
    "MatchArm",
    "MatchExpr",
    "MethodCallExpr",
    "Module",
    "NameExpr",
    "Param",
    "ParenExpr",
    "Pattern",
    "RecordExpr",
    "RecordField",
    "RecordType",
    "StringExpr",
    "Struct",
    "StructPattern",
    "Trait",
    "UnaryExpr",
    "WildcardPattern",
    "format_ast",
]


#
# Public API
#


def format_ast(modules: tuple[Module, ...]) -> str:
    """Each node on a line of its own, with where it is, and its fields
    indented below it by a tab. A field left at its default is left out."""
    lines: list[str] = []
    for module in modules:
        format_tree(module, 0, lines)
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, kw_only=True, eq=False)
class BaseNode(Node):
    pass


#
# Module
#


type Item = Struct | Enum | Trait | Impl | Def | Constant


@dataclass(frozen=True, kw_only=True, eq=False)
class Module(BaseNode):
    """A module's syntax: what it exports, what it imports, and what it
    declares, in the order it is written: types, traits and impls,
    functions, and consts."""

    comments: tuple[str, ...] = ()
    exports: tuple[Export, ...] = ()
    imports: tuple[Import, ...] = ()
    items: tuple[Item, ...] = ()

    @property
    def definitions(self) -> tuple[Struct | Enum | Trait | Impl, ...]:
        return tuple(
            i for i in self.items if isinstance(i, Struct | Enum | Trait | Impl)
        )

    @property
    def functions(self) -> tuple[Def, ...]:
        return tuple(i for i in self.items if isinstance(i, Def))

    @property
    def constants(self) -> tuple[Constant, ...]:
        return tuple(i for i in self.items if isinstance(i, Constant))


@dataclass(frozen=True, kw_only=True, eq=False)
class Export(BaseNode):
    names: tuple[NameExpr, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class Import(BaseNode):
    """Names from one module: `geo.points { Point }`."""

    module: str
    names: tuple[str, ...] = ()
    trailing_comma: bool = False


#
# Definitions
#


@dataclass(frozen=True, kw_only=True, eq=False)
class Constant(BaseNode):
    """`def name: T = value;`: a value named for the whole module, worked
    out when the program is compiled."""

    comments: tuple[str, ...] = ()
    name: str
    type: Expr
    value: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class Struct(BaseNode):
    """`def Name(T: Type) := struct { .. };`: a record type, named. Its
    methods are in impl blocks."""

    comments: tuple[str, ...] = ()
    name: str
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    field_list: tuple[Field, ...] = ()
    field_list_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class Enum(BaseNode):
    """`def Name := enum { .. };`: a value that is one of its cases, each with
    fields of its own."""

    comments: tuple[str, ...] = ()
    name: str
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    cases: tuple[EnumCase, ...]
    cases_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class EnumCase(BaseNode):
    """`Rgb { r: u8, g: u8, b: u8 }`, or `Red` with no fields."""

    comments: tuple[str, ...] = ()
    name: str
    fields: tuple[Field, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class Trait(BaseNode):
    """`def Name := trait { .. };`: methods; those without a body are
    required of each impl.

    A trait's supertraits must be implemented by every type that implements it.
    """

    comments: tuple[str, ...] = ()
    name: str
    supers: tuple[Expr, ...] = ()
    body: tuple[Def, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class Impl(BaseNode):
    """Methods for a type: its own, or with `trait`, a trait's for it."""

    comments: tuple[str, ...] = ()
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    type: Expr
    trait: Expr | None = None
    def_list: tuple[Def, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class Formal(BaseNode):
    """A type parameter and the traits its argument must implement, or a
    const parameter, `n: usize`, which has a type and no bounds."""

    name: str
    bounds: tuple[Expr, ...] = ()
    type: Expr | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class Field(BaseNode):
    comments: tuple[str, ...] = ()
    declaration: Param


@dataclass(frozen=True, kw_only=True, eq=False)
class Def(BaseNode):
    """A method or a function, an extern (with a link name), or an abstract
    method (neither). An extern with no result type answers unit."""

    comments: tuple[str, ...] = ()
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    name: str
    link_name: str | None = None
    has_self: bool = False
    params: tuple[Param, ...] = ()
    params_trailing_comma: bool = False
    return_type: Expr | None = None
    body: Expr | None = None


#
# Expressions
#


@dataclass(frozen=True, kw_only=True, eq=False)
class Expr(BaseNode):
    comments: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class BoolExpr(Expr):
    value: bool


@dataclass(frozen=True, kw_only=True, eq=False)
class ArrayExpr(Expr):
    elements: tuple[Expr, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class RecordExpr(Expr):
    fields: tuple[RecordField, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class RecordField(BaseNode):
    name: str
    value: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class IntExpr(Expr):
    value: int


@dataclass(frozen=True, kw_only=True, eq=False)
class FloatExpr(Expr):
    value: float


@dataclass(frozen=True, kw_only=True, eq=False)
class StringExpr(Expr):
    value: str


@dataclass(frozen=True, kw_only=True, eq=False)
class NameExpr(Expr):
    """A name: of a value, a function, a type or a trait."""

    name: str


@dataclass(frozen=True, kw_only=True, eq=False)
class ParenExpr(Expr):
    value: Expr | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class Block(Expr):
    """`{ let a = f(); g(a); a }`: statements, then the value, which is unit
    when there is none. Each `let` binds over the statements after it."""

    statements: tuple[LetStatement | ExprStatement, ...] = ()
    value: Expr | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class LetStatement(BaseNode):
    """`let pattern = init;`; the pattern matches every value."""

    comments: tuple[str, ...] = ()
    pattern: Pattern
    type: Expr | None = None
    init: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class ExprStatement(BaseNode):
    """`expr;`: an expression run for its effect, which is unit."""

    comments: tuple[str, ...] = ()
    expr: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class IfExpr(Expr):
    """With no alternative, the consequence is unit, and so is the `if`."""

    condition: Expr
    consequence: Block
    alternative: Block | IfExpr | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class MatchExpr(Expr):
    value: Expr
    arms: tuple[MatchArm, ...]
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class MatchArm(BaseNode):
    comments: tuple[str, ...] = ()
    pattern: Pattern
    body: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class CaseExpr(Expr):
    """`.Some { value = 4 }`, or `.None`: a case of the enum its place expects."""

    case: str
    fields: tuple[RecordField, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class LambdaExpr(Expr):
    """A closure: `|x: i32| x + 1`. A parameter's type may come from context."""

    params: tuple[LambdaParam, ...] = ()
    params_trailing_comma: bool = False
    body: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class LambdaParam(BaseNode):
    name: str
    type: Expr | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class CallExpr(Expr):
    """`f(x)`: a function's call, a closure's, a conversion, `i64(x)`, or a
    type with its arguments, `Span(i32)`."""

    callee: Expr
    arguments: tuple[Expr, ...] = ()
    arguments_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class FmtExpr(Expr):
    """`fmt("a{}b{}c", x, y)`: `pieces` are the format's text around its holes,
    one more than the holes and the arguments, with `{{` and `}}` already read
    as braces."""

    pieces: tuple[str, ...]
    arguments: tuple[Expr, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class ConstructionExpr(Expr):
    """`Point { x = 1, y = 2 }`, or a case with its fields,
    `List.Cons { head = 1, tail = rest }`."""

    type: Expr
    fields: tuple[RecordField, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class IndexExpr(Expr):
    receiver: Expr
    index: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class MethodCallExpr(Expr):
    """`p.f(x)` on a value, `Point.f(x)` on a type, or `Trait.f(p, x)`."""

    receiver: Expr
    method: str
    arguments: tuple[Expr, ...] = ()
    arguments_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class DotExpr(Expr):
    """`p.x`, a field, or `Color.Red`, a case."""

    receiver: Expr
    member: str


@dataclass(frozen=True, kw_only=True, eq=False)
class DerefExpr(Expr):
    """`p.*`: the value a box holds."""

    receiver: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class UnaryExpr(Expr):
    """`-x`, `!b`, `&e`, a new box, or `&T`, its type."""

    operator: vocab.UnaryOperator
    operand: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class BinaryExpr(Expr):
    left: Expr
    operator: vocab.BinaryOperator
    right: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class RecordType(Expr):
    """`{ x: f32, y: f32 }`: the type of a record."""

    fields: tuple[Param, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class FnType(Expr):
    """A closure's type: `Fn(i32) -> bool`."""

    params: tuple[Expr, ...] = ()
    params_trailing_comma: bool = False
    result: Expr


#
# Helpers
#


@dataclass(frozen=True, kw_only=True, eq=False)
class Param(BaseNode):
    name: str
    type: Expr


#
# Patterns
#


@dataclass(frozen=True, kw_only=True, eq=False)
class Pattern(BaseNode):
    pass


@dataclass(frozen=True, kw_only=True, eq=False)
class WildcardPattern(Pattern):
    pass


@dataclass(frozen=True, kw_only=True, eq=False)
class BindPattern(Pattern):
    name: str


@dataclass(frozen=True, kw_only=True, eq=False)
class LiteralPattern(Pattern):
    """A literal to compare with: an int, float, string, bool or `()`."""

    value: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class CasePattern(Pattern):
    """`Color.Rgb { r, g = 0 }`: the case, and the fields it names. A field it
    does not name is not tested. `.Rgb` leaves the enum to the value's type."""

    type: str | None = None
    case: str
    fields: tuple[FieldPattern, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class StructPattern(Pattern):
    """`Point { x, y = 0 }`, or without a type `{ x, y = 0 }`, which matches a
    record's fields."""

    type: str | None
    fields: tuple[FieldPattern, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class FieldPattern(BaseNode):
    """`name = pattern`, or `name` alone to bind the field to its own name."""

    name: str
    pattern: Pattern | None = None
