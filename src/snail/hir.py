"""The typed program: the language as it is written, with the type of every
expression and pattern, and the method every call names.

A type parameter stands for nothing here, so one tree serves every type a
method is called at. What the source leaves to be read off the types stays
unwritten: a box is read through where a field, an element or a method is
asked of it, and in a struct's own method a field's name reads the field of
`self`.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import cast

from . import types, vocab
from .scopes import Builtin, Method
from .tree import Node, format_tree

__all__ = [
    "Arm",
    "Array",
    "Bind",
    "Box",
    "Call",
    "Case",
    "ConstParameter",
    "Constant",
    "Deref",
    "Dot",
    "Expr",
    "FieldsPattern",
    "Fmt",
    "Function",
    "If",
    "Index",
    "Lambda",
    "Let",
    "Literal",
    "LiteralPattern",
    "Local",
    "Logical",
    "Match",
    "MethodCall",
    "Operation",
    "Parameter",
    "Pattern",
    "Program",
    "Record",
    "Seq",
    "Wildcard",
    "format_hir",
    "format_trees",
    "spell",
]


#
# Public API
#


def format_hir(program: Program) -> str:
    return format_trees(program.constants, program.functions.values())


def format_trees(
    constants: Mapping[types.ConstDecl, Node], functions: Iterable[Node]
) -> str:
    """Each const's value, then each function, as the trees they are."""
    lines: list[str] = []
    for declared, value in constants.items():
        lines.append(f"const {spell(declared)}")
        format_tree(value, 1, lines, spell)
    for function in functions:
        format_tree(function, 0, lines, spell)
    return "\n".join(lines) + "\n"


def spell(value: object) -> str:
    """A field that is no node, as it is written out."""
    match value:
        case Method():
            return value.name
        case Builtin():
            return f"{types.describe(value.receiver)}.{value.name}"
        case types.ConstDecl():
            return f"{value.module.name}.{value.name}"
        case tuple():
            return f"({', '.join(map(spell, cast(tuple[object, ...], value)))})"
        case None | bool() | int() | float() | str():
            return repr(value)
        case _:
            return types.describe(cast(types.Type, value))


@dataclass(frozen=True)
class Program:
    """Every method, by the identity of its definition, and every const's value."""

    functions: Mapping[int, Function]
    constants: Mapping[types.ConstDecl, Expr]


@dataclass(frozen=True, kw_only=True)
class Function(Node):
    """A method where it is declared. An extern and an abstract method have
    no body. `fields` are the fields of `self` that the body reads by their
    names: those of a struct, in its own method."""

    name: str
    parameters: tuple[Parameter, ...]
    result: types.Type
    body: Expr | None
    fields: tuple[types.Field, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Parameter(Node):
    name: str
    type: types.Type


#
# Expressions
#


@dataclass(frozen=True, kw_only=True)
class Expr(Node):
    type: types.Type


@dataclass(frozen=True, kw_only=True)
class Literal(Expr):
    """A Bool, a number or a text; `()` has no value."""

    value: bool | int | float | str | None


@dataclass(frozen=True, kw_only=True)
class Local(Expr):
    """A parameter, a name a pattern binds, or a field of `self` by its name."""

    name: str


@dataclass(frozen=True, kw_only=True)
class ConstParameter(Expr):
    """A const parameter, read as the number it stands for."""

    name: str


@dataclass(frozen=True, kw_only=True)
class Constant(Expr):
    declaration: types.ConstDecl


@dataclass(frozen=True, kw_only=True)
class Let(Expr):
    pattern: Pattern
    init: Expr
    body: Expr


@dataclass(frozen=True, kw_only=True)
class Seq(Expr):
    first: Expr
    then: Expr


@dataclass(frozen=True, kw_only=True)
class If(Expr):
    condition: Expr
    consequence: Expr
    alternative: Expr


@dataclass(frozen=True, kw_only=True)
class Match(Expr):
    value: Expr
    arms: tuple[Arm, ...]


@dataclass(frozen=True, kw_only=True)
class Arm(Node):
    pattern: Pattern
    body: Expr


@dataclass(frozen=True, kw_only=True)
class Box(Expr):
    """`&e`: a new box that holds the operand."""

    operand: Expr


@dataclass(frozen=True, kw_only=True)
class Deref(Expr):
    """`e.*`: what a box holds."""

    operand: Expr


@dataclass(frozen=True, kw_only=True)
class Operation(Expr):
    """An operator or a conversion that one instruction computes. With no
    template the operand is the value as it is; `overflow` is the instruction
    that says whether the result is out of range."""

    template: str | None
    operands: tuple[Expr, ...]
    overflow: str | None = None


@dataclass(frozen=True, kw_only=True)
class Logical(Expr):
    """`and` and `or`: the right side is evaluated only when it decides."""

    operator: vocab.BinaryOperator
    left: Expr
    right: Expr


@dataclass(frozen=True, kw_only=True)
class Fmt(Expr):
    """`fmt("a{}b", x)`: `displays` are the methods that spell each argument."""

    pieces: tuple[str, ...]
    displays: tuple[Method, ...]
    arguments: tuple[Expr, ...]


@dataclass(frozen=True, kw_only=True)
class Array(Expr):
    elements: tuple[Expr, ...]


@dataclass(frozen=True, kw_only=True)
class Record(Expr):
    """A record or a struct, built from values in the order written: `chosen`
    says which field each is."""

    chosen: tuple[int, ...]
    values: tuple[Expr, ...]


@dataclass(frozen=True, kw_only=True)
class Case(Expr):
    """One case of an enum, built as a record is."""

    tag: int
    chosen: tuple[int, ...]
    values: tuple[Expr, ...]


@dataclass(frozen=True, kw_only=True)
class Dot(Expr):
    receiver: Expr
    index: int


@dataclass(frozen=True, kw_only=True)
class Index(Expr):
    receiver: Expr
    index: Expr


@dataclass(frozen=True, kw_only=True)
class Lambda(Expr):
    parameters: tuple[str, ...]
    body: Expr


@dataclass(frozen=True, kw_only=True)
class Call(Expr):
    """A call of the code a closure holds."""

    callee: Expr
    arguments: tuple[Expr, ...]


@dataclass(frozen=True, kw_only=True)
class MethodCall(Expr):
    """A call of a method. The receiver, when the method takes one, is the
    first argument."""

    method: Method | Builtin
    type_arguments: tuple[types.Type, ...] = ()
    arguments: tuple[Expr, ...]


#
# Patterns
#


@dataclass(frozen=True, kw_only=True)
class Pattern(Node):
    """`type` is the type of what the pattern meets: for a pattern that
    tests something, what a box holds and not the box."""

    type: types.Type


@dataclass(frozen=True, kw_only=True)
class Wildcard(Pattern):
    pass


@dataclass(frozen=True, kw_only=True)
class Bind(Pattern):
    name: str


@dataclass(frozen=True, kw_only=True)
class LiteralPattern(Pattern):
    """`test` compares a value with the literal: an instruction's template,
    or for a text its `eq`."""

    value: Literal
    test: Method | str


@dataclass(frozen=True, kw_only=True)
class FieldsPattern(Pattern):
    """A struct, a record or one case of an enum, taken apart: `chosen` says
    which field each pattern meets, and `tag` which case it is."""

    tag: int | None
    chosen: tuple[int, ...]
    fields: tuple[Pattern, ...]
