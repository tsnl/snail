"""Immutable syntax nodes for Snail.

Grammar list wrappers become tuples, identifiers become strings, and literal
values are decoded. Parentheses are retained; an empty pair represents unit.
All nodes carry their own source location. No parsing or type checking lives here.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from . import vocab
from .source import Loc

__all__ = [
    "ArrayExpr",
    "ArrayType",
    "AssignExpr",
    "BaseNode",
    "BinaryExpr",
    "BindPattern",
    "BoolExpr",
    "BreakExpr",
    "CallExpr",
    "CaseExpr",
    "CasePattern",
    "Const",
    "ConstructionExpr",
    "ContinueExpr",
    "ConversionExpr",
    "Def",
    "Definition",
    "DotExpr",
    "Enum",
    "EnumCase",
    "Export",
    "Expr",
    "ExprNode",
    "Field",
    "FieldPattern",
    "File",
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
    "LidExpr",
    "LiteralPattern",
    "LoopExpr",
    "MatchArm",
    "MatchExpr",
    "MethodCallExpr",
    "Param",
    "ParenExpr",
    "Pattern",
    "PatternNode",
    "PrimitiveType",
    "Program",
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
    "TypeNode",
    "UnaryExpr",
    "VarExpr",
    "WildcardPattern",
]


#
# Public API
#


@dataclass(frozen=True)
class Program:
    """An entire parsed project: prelude, entry module, and transitive imports."""

    entry: str
    modules: Mapping[str, File]


@dataclass(frozen=True, kw_only=True)
class BaseNode:
    loc: Loc


#
# Source file
#


@dataclass(frozen=True, kw_only=True)
class File(BaseNode):
    definitions: tuple[Definition, ...] = ()
    exports: tuple[Export, ...] = ()
    imports: tuple[Import, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Export(BaseNode):
    names: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Import(BaseNode):
    module: str
    names: tuple[str, ...] = ()


#
# Definitions
#


@dataclass(frozen=True, kw_only=True)
class Struct(BaseNode):
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    docs: tuple[str, ...] = ()
    derives: tuple[IdType, ...] = ()
    name: str
    field_list: tuple[Field, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Enum(BaseNode):
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    docs: tuple[str, ...] = ()
    derives: tuple[IdType, ...] = ()
    name: str
    cases: tuple[EnumCase, ...]


@dataclass(frozen=True, kw_only=True)
class EnumCase(BaseNode):
    name: str
    fields: tuple[Field, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Trait(BaseNode):
    docs: tuple[str, ...] = ()
    name: str
    supers: tuple[TypeNode, ...] = ()
    body: tuple[Def, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Impl(BaseNode):
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    docs: tuple[str, ...] = ()
    trait: TypeNode | None = None
    type: TypeNode
    def_list: tuple[Def, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Formal(BaseNode):
    name: str
    bounds: tuple[TypeNode, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Field(BaseNode):
    docs: tuple[str, ...] = ()
    declaration: Param


@dataclass(frozen=True, kw_only=True)
class Def(BaseNode):
    link_name: str | None = None
    has_self: bool = False
    formals: tuple[Formal, ...] = ()
    formals_trailing_comma: bool = False
    params_trailing_comma: bool = False
    docs: tuple[str, ...] = ()
    name: str
    params: tuple[Param, ...] = ()
    return_type: TypeNode | None = None
    body: ExprNode | None = None


type Definition = Struct | Enum | Trait | Impl


#
# Expressions
#


@dataclass(frozen=True, kw_only=True)
class Expr(BaseNode):
    pass


@dataclass(frozen=True, kw_only=True)
class BoolExpr(Expr):
    value: bool


@dataclass(frozen=True, kw_only=True)
class IntExpr(Expr):
    value: int


@dataclass(frozen=True, kw_only=True)
class FloatExpr(Expr):
    value: float


@dataclass(frozen=True, kw_only=True)
class StringExpr(Expr):
    value: str


@dataclass(frozen=True, kw_only=True)
class LidExpr(Expr):
    name: str


@dataclass(frozen=True, kw_only=True)
class ParenExpr(Expr):
    value: ExprNode | None = None


@dataclass(frozen=True, kw_only=True)
class ArrayExpr(Expr):
    trailing_comma: bool = False
    elements: tuple[ExprNode, ...] = ()


@dataclass(frozen=True, kw_only=True)
class RecordExpr(Expr):
    trailing_comma: bool = False
    fields: tuple[RecordField, ...] = ()


@dataclass(frozen=True, kw_only=True)
class RecordField(BaseNode):
    name: str
    value: ExprNode


@dataclass(frozen=True, kw_only=True)
class VarExpr(Expr):
    pattern: PatternNode
    type: TypeNode | None = None
    init: ExprNode
    rest: ExprNode


@dataclass(frozen=True, kw_only=True)
class SequenceExpr(Expr):
    first: ExprNode
    rest: ExprNode


@dataclass(frozen=True, kw_only=True)
class AssignExpr(Expr):
    target: ExprNode
    value: ExprNode


@dataclass(frozen=True, kw_only=True)
class LoopExpr(Expr):
    body: ExprNode


@dataclass(frozen=True, kw_only=True)
class BreakExpr(Expr):
    pass


@dataclass(frozen=True, kw_only=True)
class ContinueExpr(Expr):
    pass


@dataclass(frozen=True, kw_only=True)
class IfExpr(Expr):
    condition: ExprNode
    consequence: ExprNode
    alternative: ExprNode


@dataclass(frozen=True, kw_only=True)
class MatchExpr(Expr):
    value: ExprNode
    arms: tuple[MatchArm, ...]


@dataclass(frozen=True, kw_only=True)
class MatchArm(BaseNode):
    pattern: PatternNode
    body: ExprNode


@dataclass(frozen=True, kw_only=True)
class CaseExpr(Expr):
    type: IdType
    case: str
    fields: tuple[RecordField, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True)
class LambdaExpr(Expr):
    params: tuple[LambdaParam, ...] = ()
    body: ExprNode


@dataclass(frozen=True, kw_only=True)
class LambdaParam(BaseNode):
    name: str
    type: TypeNode | None = None


@dataclass(frozen=True, kw_only=True)
class CallExpr(Expr):
    callee: ExprNode
    arguments: tuple[ExprNode, ...] = ()
    arguments_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True)
class ConversionExpr(Expr):
    type: PrimitiveType
    value: ExprNode


@dataclass(frozen=True, kw_only=True)
class FmtExpr(Expr):
    pieces: tuple[str, ...]
    arguments: tuple[ExprNode, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True)
class ConstructionExpr(Expr):
    type: IdType
    fields: tuple[RecordField, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True)
class IndexExpr(Expr):
    receiver: ExprNode
    index: ExprNode


@dataclass(frozen=True, kw_only=True)
class MethodCallExpr(Expr):
    type_arguments: tuple[TypeNode, ...] = ()
    type_arguments_trailing_comma: bool = False
    arguments_trailing_comma: bool = False
    receiver: ExprNode
    method: str
    arguments: tuple[ExprNode, ...] = ()


@dataclass(frozen=True, kw_only=True)
class StaticMethodCallExpr(Expr):
    type_arguments: tuple[TypeNode, ...] = ()
    type_arguments_trailing_comma: bool = False
    arguments_trailing_comma: bool = False
    receiver: IdType
    method: str
    arguments: tuple[ExprNode, ...] = ()


@dataclass(frozen=True, kw_only=True)
class DotExpr(Expr):
    receiver: ExprNode
    member: str


@dataclass(frozen=True, kw_only=True)
class UnaryExpr(Expr):
    operator: vocab.UnaryOperator
    operand: ExprNode


@dataclass(frozen=True, kw_only=True)
class BinaryExpr(Expr):
    left: ExprNode
    operator: vocab.BinaryOperator
    right: ExprNode


type ExprNode = (
    BoolExpr
    | IntExpr
    | FloatExpr
    | StringExpr
    | LidExpr
    | ParenExpr
    | ArrayExpr
    | RecordExpr
    | VarExpr
    | SequenceExpr
    | AssignExpr
    | LoopExpr
    | BreakExpr
    | ContinueExpr
    | IfExpr
    | MatchExpr
    | CaseExpr
    | LambdaExpr
    | CallExpr
    | ConversionExpr
    | FmtExpr
    | ConstructionExpr
    | IndexExpr
    | MethodCallExpr
    | StaticMethodCallExpr
    | DotExpr
    | UnaryExpr
    | BinaryExpr
)


#
# Type specifiers
#


@dataclass(frozen=True, kw_only=True)
class Type(BaseNode):
    pass


@dataclass(frozen=True, kw_only=True)
class RecordType(Type):
    trailing_comma: bool = False
    fields: tuple[Param, ...] = ()


@dataclass(frozen=True, kw_only=True)
class IdType(Type):
    name: str
    arguments: tuple[TypeNode, ...] = ()
    arguments_trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True)
class PrimitiveType(Type):
    name: vocab.PrimitiveType


@dataclass(frozen=True, kw_only=True)
class ArrayType(Type):
    element: TypeNode
    length: Const | None = None


@dataclass(frozen=True, kw_only=True)
class FnType(Type):
    params: tuple[TypeNode, ...] = ()
    result: TypeNode


@dataclass(frozen=True, kw_only=True)
class Const(BaseNode):
    value: int


type TypeNode = RecordType | IdType | PrimitiveType | ArrayType | FnType


@dataclass(frozen=True, kw_only=True)
class Param(BaseNode):
    name: str
    type: TypeNode


#
# Patterns
#


@dataclass(frozen=True, kw_only=True)
class Pattern(BaseNode):
    pass


@dataclass(frozen=True, kw_only=True)
class WildcardPattern(Pattern):
    pass


@dataclass(frozen=True, kw_only=True)
class BindPattern(Pattern):
    name: str


@dataclass(frozen=True, kw_only=True)
class LiteralPattern(Pattern):
    value: ExprNode


@dataclass(frozen=True, kw_only=True)
class CasePattern(Pattern):
    type: str
    case: str
    fields: tuple[FieldPattern, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True)
class StructPattern(Pattern):
    type: str | None
    fields: tuple[FieldPattern, ...] = ()
    trailing_comma: bool = False


@dataclass(frozen=True, kw_only=True)
class FieldPattern(BaseNode):
    name: str
    pattern: PatternNode | None = None


type PatternNode = (
    WildcardPattern | BindPattern | LiteralPattern | CasePattern | StructPattern
)
