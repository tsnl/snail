"""Minimal desugared core syntax nodes for Volute.

Surface sugar (inline struct/enum methods, derives, `while`, `if`, `and`/`or`,
`;`, `fmt`, `include_str`, parentheses, and unary/binary value operators) is
desugared during CST -> AST construction in `parser.py`. Formatting works
directly from the Tree-sitter CST (`formatter.py`), so nothing here carries
comments or formatting metadata.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from . import vocab
from .source import Loc

__all__ = [
    "AddrOfExpr",
    "ArrayExpr",
    "ArrayType",
    "AssignExpr",
    "BindPattern",
    "CfgPredicate",
    "ConversionExpr",
    "DataDef",
    "Def",
    "Definition",
    "DerefExpr",
    "DotExpr",
    "Enum",
    "EnumCase",
    "EnumExpr",
    "EnumPattern",
    "Export",
    "ExprNode",
    "ExternStruct",
    "FieldInit",
    "FieldPattern",
    "File",
    "Formal",
    "GenericArg",
    "IdType",
    "Impl",
    "Import",
    "IncludeStrExpr",
    "IndexExpr",
    "JumpExpr",
    "LidExpr",
    "LiteralExpr",
    "LiteralPattern",
    "LiteralValue",
    "LoopExpr",
    "MatchArm",
    "MatchExpr",
    "MethodCallExpr",
    "Param",
    "PatternNode",
    "PrimitiveType",
    "Program",
    "PtrType",
    "SpanType",
    "StaticMethodCallExpr",
    "Struct",
    "StructExpr",
    "StructPattern",
    "Trait",
    "TypeNode",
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


#
# Source file
#


@dataclass(frozen=True, kw_only=True)
class File:
    loc: Loc
    export: Export | None = None
    imports: tuple[Import, ...] = ()
    definitions: tuple[Definition, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Export:
    loc: Loc
    names: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class CfgPredicate:
    loc: Loc
    key: str
    value: str


@dataclass(frozen=True, kw_only=True)
class Import:
    loc: Loc
    module: str
    names: tuple[str, ...] = ()
    cfgs: tuple[CfgPredicate, ...] = ()


#
# Definitions
#


@dataclass(frozen=True, kw_only=True)
class Struct:
    loc: Loc
    name: str
    formals: tuple[Formal, ...] = ()
    fields: tuple[Param, ...] = ()
    cfgs: tuple[CfgPredicate, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ExternStruct:
    loc: Loc
    name: str
    cfgs: tuple[CfgPredicate, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Enum:
    loc: Loc
    name: str
    formals: tuple[Formal, ...] = ()
    cases: tuple[EnumCase, ...] = ()
    cfgs: tuple[CfgPredicate, ...] = ()


@dataclass(frozen=True, kw_only=True)
class EnumCase:
    loc: Loc
    name: str
    fields: tuple[Param, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Trait:
    loc: Loc
    name: str
    formals: tuple[Formal, ...] = ()
    supers: tuple[TypeNode, ...] = ()
    body: tuple[Def, ...] = ()
    cfgs: tuple[CfgPredicate, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Impl:
    loc: Loc
    formals: tuple[Formal, ...] = ()
    type: TypeNode
    trait: TypeNode | None = None
    defs: tuple[Def, ...] = ()
    cfgs: tuple[CfgPredicate, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Formal:
    loc: Loc
    name: str
    bounds: tuple[TypeNode, ...] = ()
    default: TypeNode | None = None
    value_type: TypeNode | None = None


@dataclass(frozen=True, kw_only=True)
class Param:
    loc: Loc
    name: str
    type: TypeNode


@dataclass(frozen=True, kw_only=True)
class Def:
    loc: Loc
    name: str
    formals: tuple[Formal, ...] = ()
    self_kind: vocab.SelfKind | None = None
    params: tuple[Param, ...] = ()
    return_type: TypeNode | None = None
    noa: bool = False
    body: ExprNode | None = None
    link_name: str | None = None
    is_intrinsic: bool = False


type DataDef = Struct | ExternStruct | Enum

type Definition = DataDef | Trait | Impl


#
# Expressions
#


type LiteralValue = bool | int | float | str | None


@dataclass(frozen=True, kw_only=True)
class LiteralExpr:
    loc: Loc
    value: LiteralValue


@dataclass(frozen=True, kw_only=True)
class IncludeStrExpr:
    loc: Loc
    path: str


@dataclass(frozen=True, kw_only=True)
class LidExpr:
    loc: Loc
    name: str


@dataclass(frozen=True, kw_only=True)
class VarExpr:
    loc: Loc
    pattern: PatternNode
    type: TypeNode | None = None
    init: ExprNode
    rest: ExprNode


@dataclass(frozen=True, kw_only=True)
class MatchExpr:
    loc: Loc
    value: ExprNode
    arms: tuple[MatchArm, ...]


@dataclass(frozen=True, kw_only=True)
class MatchArm:
    loc: Loc
    pattern: PatternNode
    body: ExprNode


@dataclass(frozen=True, kw_only=True)
class LoopExpr:
    loc: Loc
    body: ExprNode


@dataclass(frozen=True, kw_only=True)
class JumpExpr:
    loc: Loc
    kind: Literal["break", "continue"]


@dataclass(frozen=True, kw_only=True)
class AssignExpr:
    loc: Loc
    target: ExprNode
    value: ExprNode


@dataclass(frozen=True, kw_only=True)
class AddrOfExpr:
    loc: Loc
    operand: ExprNode


@dataclass(frozen=True, kw_only=True)
class DerefExpr:
    loc: Loc
    operand: ExprNode


@dataclass(frozen=True, kw_only=True)
class DotExpr:
    loc: Loc
    receiver: ExprNode
    member: str


@dataclass(frozen=True, kw_only=True)
class IndexExpr:
    loc: Loc
    receiver: ExprNode
    index: ExprNode


@dataclass(frozen=True, kw_only=True)
class ArrayExpr:
    loc: Loc
    elements: tuple[ExprNode, ...] = ()


@dataclass(frozen=True, kw_only=True)
class StructExpr:
    loc: Loc
    type: IdType
    fields: tuple[FieldInit, ...] = ()


@dataclass(frozen=True, kw_only=True)
class EnumExpr:
    loc: Loc
    type: IdType
    case: str
    fields: tuple[FieldInit, ...] = ()


@dataclass(frozen=True, kw_only=True)
class FieldInit:
    loc: Loc
    name: str
    value: ExprNode


@dataclass(frozen=True, kw_only=True)
class ConversionExpr:
    loc: Loc
    type: PrimitiveType
    value: ExprNode


@dataclass(frozen=True, kw_only=True)
class MethodCallExpr:
    loc: Loc
    receiver: ExprNode
    method: str
    type_arguments: tuple[GenericArg, ...] = ()
    arguments: tuple[ExprNode, ...] = ()


@dataclass(frozen=True, kw_only=True)
class StaticMethodCallExpr:
    loc: Loc
    receiver: IdType
    method: str
    type_arguments: tuple[GenericArg, ...] = ()
    arguments: tuple[ExprNode, ...] = ()


type ExprNode = (
    LiteralExpr
    | IncludeStrExpr
    | LidExpr
    | VarExpr
    | MatchExpr
    | LoopExpr
    | JumpExpr
    | AssignExpr
    | AddrOfExpr
    | DerefExpr
    | DotExpr
    | IndexExpr
    | ArrayExpr
    | StructExpr
    | EnumExpr
    | ConversionExpr
    | MethodCallExpr
    | StaticMethodCallExpr
)


#
# Type specifiers
#


@dataclass(frozen=True, kw_only=True)
class PrimitiveType:
    loc: Loc
    name: vocab.PrimitiveType


@dataclass(frozen=True, kw_only=True)
class IdType:
    loc: Loc
    name: str
    arguments: tuple[GenericArg, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ArrayType:
    loc: Loc
    element: TypeNode
    length: ExprNode


@dataclass(frozen=True, kw_only=True)
class SpanType:
    loc: Loc
    element: TypeNode


@dataclass(frozen=True, kw_only=True)
class PtrType:
    loc: Loc
    kind: vocab.PtrKind
    target: TypeNode


type TypeNode = PrimitiveType | IdType | ArrayType | SpanType | PtrType

type GenericArg = TypeNode | ExprNode


#
# Patterns
#


@dataclass(frozen=True, kw_only=True)
class WildcardPattern:
    loc: Loc


@dataclass(frozen=True, kw_only=True)
class BindPattern:
    loc: Loc
    name: str


@dataclass(frozen=True, kw_only=True)
class LiteralPattern:
    loc: Loc
    value: LiteralValue


@dataclass(frozen=True, kw_only=True)
class StructPattern:
    loc: Loc
    type: str
    fields: tuple[FieldPattern, ...] = ()


@dataclass(frozen=True, kw_only=True)
class EnumPattern:
    loc: Loc
    type: str
    case: str
    fields: tuple[FieldPattern, ...] = ()


@dataclass(frozen=True, kw_only=True)
class FieldPattern:
    loc: Loc
    name: str
    pattern: PatternNode


type PatternNode = (
    WildcardPattern | BindPattern | LiteralPattern | StructPattern | EnumPattern
)
