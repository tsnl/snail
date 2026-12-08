"""Immutable syntax nodes for Snail.

Grammar list wrappers become tuples, identifiers become strings, and literal
values are decoded. Parentheses are retained; an empty pair represents unit.
A comment block is kept, as its lines, by the node whose line it is written
above. All nodes carry their own source location. No parsing or type checking
lives here.
Precedence levels of the grammar are not classes here: an operand is any Expr.
A node is equal only to itself, so a declaration keys what is made of it.
"""

from dataclasses import dataclass
from typing import Literal

from . import vocab
from .tree import Node, format_tree

__all__ = [
    "ArrayExpr",
    "ArrayType",
    "BaseNode",
    "BinaryExpr",
    "BindPattern",
    "BoolExpr",
    "BoxType",
    "CallExpr",
    "CaseExpr",
    "CasePattern",
    "Const",
    "Constant",
    "ConstructionExpr",
    "ConversionExpr",
    "Def",
    "DerefExpr",
    "DotExpr",
    "Enum",
    "EnumCase",
    "Export",
    "Expr",
    "Field",
    "FieldPattern",
    "FloatExpr",
    "FmtExpr",
    "FnType",
    "Formal",
    "IdType",
    "IfExpr",
    "Impl",
    "Import",
    "IndexExpr",
    "IntExpr",
    "LambdaExpr",
    "LambdaParam",
    "LetExpr",
    "LidExpr",
    "LiteralPattern",
    "MatchArm",
    "MatchExpr",
    "MethodCallExpr",
    "Module",
    "Param",
    "ParenExpr",
    "Pattern",
    "PrimitiveType",
    "RecordExpr",
    "RecordField",
    "RecordType",
    "SequenceExpr",
    "StaticMethodCallExpr",
    "StringExpr",
    "Struct",
    "StructPattern",
    "Trait",
    "Type",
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


@dataclass(frozen=True, kw_only=True, eq=False)
class Module(BaseNode):
    """A module's syntax: what it exports, what it imports, and what it
    declares, in the order it is written."""

    comments: tuple[str, ...] = ()
    exports: tuple[Export, ...] = ()
    imports: tuple[Import, ...] = ()
    items: tuple[Struct | Enum | Trait | Impl | Constant, ...] = ()

    @property
    def definitions(self) -> tuple[Struct | Enum | Trait | Impl, ...]:
        return tuple(i for i in self.items if not isinstance(i, Constant))

    @property
    def constants(self) -> tuple[Constant, ...]:
        return tuple(i for i in self.items if isinstance(i, Constant))


@dataclass(frozen=True, kw_only=True, eq=False)
class Export(BaseNode):
    names: tuple[str, ...] = ()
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
    """`const name: Type = value`: a value named for the whole module, worked
    out when the program is compiled."""

    comments: tuple[str, ...] = ()
    name: str
    type: Type
    value: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class Struct(BaseNode):
    """A record type, named. Its methods are in impl blocks."""

    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    comments: tuple[str, ...] = ()
    derives: tuple[IdType, ...] = ()
    derives_trailing_comma: bool = False
    name: str
    field_list: tuple[Field, ...] = ()
    field_list_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class Enum(BaseNode):
    """A value that is one of its cases, each with fields of its own."""

    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    comments: tuple[str, ...] = ()
    derives: tuple[IdType, ...] = ()
    derives_trailing_comma: bool = False
    name: str
    leading_bar: bool = False
    cases: tuple[EnumCase, ...]


@dataclass(frozen=True, kw_only=True, eq=False)
class EnumCase(BaseNode):
    """`Rgb { r: UInt8, g: UInt8, b: UInt8 }`, or `Red` with no fields."""

    comments: tuple[str, ...] = ()
    name: str
    fields: tuple[Field, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class Trait(BaseNode):
    """Methods; those without a body are required of each impl.

    A trait's supertraits must be implemented by every type that implements it.
    """

    comments: tuple[str, ...] = ()
    name: str
    supers: tuple[Type, ...] = ()
    body: tuple[Def, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class Impl(BaseNode):
    """Methods for a type: its own, or with `trait`, a trait's for it."""

    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    comments: tuple[str, ...] = ()
    trait: Type | None = None
    type: Type
    def_list: tuple[Def, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class Formal(BaseNode):
    """A type parameter and the traits its argument must implement, or a
    const parameter, `n: USize`, which has a type and no bounds."""

    name: str
    bounds: tuple[Type, ...] = ()
    type: Type | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class Field(BaseNode):
    comments: tuple[str, ...] = ()
    declaration: Param


@dataclass(frozen=True, kw_only=True, eq=False)
class Def(BaseNode):
    """A method, an extern (with a link name), or an abstract method (neither)."""

    link_name: str | None = None
    has_self: bool = False
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    params_trailing_comma: bool = False
    comments: tuple[str, ...] = ()
    name: str
    params: tuple[Param, ...] = ()
    return_type: Type | None = None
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
    trailing_comma: bool = False
    elements: tuple[Expr, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class RecordExpr(Expr):
    trailing_comma: bool = False
    fields: tuple[RecordField, ...] = ()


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
class LidExpr(Expr):
    name: str


@dataclass(frozen=True, kw_only=True, eq=False)
class ParenExpr(Expr):
    value: Expr | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class LetExpr(Expr):
    """`let pattern = init in body`; the pattern matches every value."""

    pattern: Pattern
    type: Type | None = None
    init: Expr
    body: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class IfExpr(Expr):
    condition: Expr
    consequence: Expr
    alternative: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class MatchExpr(Expr):
    value: Expr
    leading_bar: bool = False
    arms: tuple[MatchArm, ...]


@dataclass(frozen=True, kw_only=True, eq=False)
class MatchArm(BaseNode):
    comments: tuple[str, ...] = ()
    pattern: Pattern
    body: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class CaseExpr(Expr):
    """`Color.Red`, or with its fields `Color.Rgb { r = 1, g = 2, b = 3 }`."""

    type: IdType
    case: str
    fields: tuple[RecordField, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class LambdaExpr(Expr):
    """A closure: `|x: Int32| x + 1`. A parameter's type may come from context."""

    params: tuple[LambdaParam, ...] = ()
    params_trailing_comma: bool = False
    body: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class LambdaParam(BaseNode):
    name: str
    type: Type | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class CallExpr(Expr):
    """Calling a closure: `f(x)`."""

    callee: Expr
    arguments: tuple[Expr, ...] = ()
    arguments_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class ConversionExpr(Expr):
    type: PrimitiveType
    value: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class FmtExpr(Expr):
    """`fmt("a{}b{}c", x, y)`: `pieces` are the format's text around its holes,
    one more than the holes, with `{{` and `}}` already read as braces."""

    pieces: tuple[str, ...]
    arguments: tuple[Expr, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class ConstructionExpr(Expr):
    type: IdType
    fields: tuple[RecordField, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class IndexExpr(Expr):
    receiver: Expr
    index: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class MethodCallExpr(Expr):
    type_arguments: tuple[Type, ...] = ()
    type_arguments_trailing_comma: bool = False
    arguments_trailing_comma: bool = False
    receiver: Expr
    method: str
    arguments: tuple[Expr, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class StaticMethodCallExpr(Expr):
    type_arguments: tuple[Type, ...] = ()
    type_arguments_trailing_comma: bool = False
    arguments_trailing_comma: bool = False
    receiver: IdType | PrimitiveType | ArrayType
    method: str
    arguments: tuple[Expr, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class DotExpr(Expr):
    receiver: Expr
    member: str


@dataclass(frozen=True, kw_only=True, eq=False)
class DerefExpr(Expr):
    """`p.*`: the value a box holds."""

    receiver: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class UnaryExpr(Expr):
    operator: vocab.UnaryOperator
    operand: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class BinaryExpr(Expr):
    left: Expr
    operator: vocab.BinaryOperator
    right: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class SequenceExpr(Expr):
    left: Expr
    right: Expr
    operator: Literal[";"] = ";"


#
# Type specifiers
#


@dataclass(frozen=True, kw_only=True, eq=False)
class Type(BaseNode):
    pass


@dataclass(frozen=True, kw_only=True, eq=False)
class RecordType(Type):
    trailing_comma: bool = False
    fields: tuple[Param, ...] = ()


@dataclass(frozen=True, kw_only=True, eq=False)
class IdType(Type):
    name: str
    arguments: tuple[Type, ...] = ()
    arguments_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class PrimitiveType(Type):
    name: vocab.PrimitiveType


@dataclass(frozen=True, kw_only=True, eq=False)
class ArrayType(Type):
    """`Arr<T, n>` holds n values; `Span<T>`, with no length, is a view of any
    count."""

    element: Type
    length: Const | None = None
    arguments_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True, eq=False)
class BoxType(Type):
    """`&T`: a counted box that holds one `T`."""

    element: Type


@dataclass(frozen=True, kw_only=True, eq=False)
class FnType(Type):
    """A closure's type: `Fn(Int32) -> Bool`."""

    params: tuple[Type, ...] = ()
    params_trailing_comma: bool = False
    result: Type


@dataclass(frozen=True, kw_only=True, eq=False)
class Const(Type):
    """A constant known when the program is compiled, where a type argument
    stands: a number, or the name of a const parameter."""

    value: int | str


#
# Helpers
#


@dataclass(frozen=True, kw_only=True, eq=False)
class Param(BaseNode):
    name: str
    type: Type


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
    """A literal to compare with: an int, float, string, Bool or `()`."""

    value: Expr


@dataclass(frozen=True, kw_only=True, eq=False)
class CasePattern(Pattern):
    """`Color.Rgb { r, g = 0 }`: the case, and the fields it names. A field it
    does not name is not tested."""

    type: str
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
