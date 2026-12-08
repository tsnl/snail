"""The typed program with the owner of every value worked out: the counting
of Perceus (Reinking, Xie, de Moura and Leijen, 2021), written into the tree.

A value has one owner at a time: a variable, or the name `Own` gives a value
where the function makes it. An expression reads its operands or takes them. What
takes a value owns it from then on: a new value takes its parts, a method the
arguments it is not lent, a variable what it is bound to, and the caller the
result. A value that stays whose it was is taken as a `Dup` of it, which
counts one more owner. An owner whose value nobody took lets go of it at a
`Drop`.

A type parameter still stands for nothing, so one tree serves every type a
method is called at: a value that may hold a block is counted as if it did.
Patterns are tests and field reads here, and a box is read through with a
`Deref`. A name is bound once in a function, its closures included.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from . import ast, hir, types
from .scopes import Builtin, Method
from .tree import Node

__all__ = [
    "Array",
    "Box",
    "Call",
    "Capture",
    "Case",
    "ConstParameter",
    "Constant",
    "Deref",
    "Drop",
    "Dup",
    "Expr",
    "Field",
    "Function",
    "If",
    "Index",
    "IsCase",
    "Join",
    "Lambda",
    "Let",
    "Literal",
    "Local",
    "MethodCall",
    "Operation",
    "Own",
    "Parameter",
    "Program",
    "Record",
    "Seq",
    "Take",
    "Unreachable",
    "format_mir",
]


#
# Public API
#


def format_mir(program: Program) -> str:
    return hir.format_trees(program.constants, program.functions.values())


@dataclass(frozen=True)
class Program:
    """Every method `main` reaches, by its definition and by which of its
    arguments it is lent, and every const's value by its declaration."""

    main: Method
    functions: Mapping[tuple[ast.Def, tuple[bool, ...]], Function]
    constants: Mapping[ast.Constant, Expr]


@dataclass(frozen=True, kw_only=True)
class Function(Node):
    """A method as it is passed its arguments: `lent` says, parameter by
    parameter with `self` first, which its caller keeps. It owns the others,
    and its caller owns the result. An extern and an abstract method have no
    body."""

    name: str
    lent: tuple[bool, ...] = ()
    parameters: tuple[Parameter, ...]
    result: types.Type
    body: Expr | None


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
    """A bool, a number or a string; `()` has no value. It is nobody's: whoever
    takes it has it."""

    value: bool | int | float | str | None


@dataclass(frozen=True, kw_only=True)
class Local(Expr):
    name: str


@dataclass(frozen=True, kw_only=True)
class Capture(Expr):
    """In a closure's code, the value it captured at `index`, read out of its
    environment."""

    index: int


@dataclass(frozen=True, kw_only=True)
class ConstParameter(Expr):
    """A const parameter, read as the number it stands for."""

    name: str


@dataclass(frozen=True, kw_only=True)
class Constant(Expr):
    declaration: types.ConstDecl


@dataclass(frozen=True, kw_only=True)
class Let(Expr):
    """`name` stands for the value in the body."""

    name: str
    value: Expr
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
class Unreachable(Expr):
    """Where a match has no arm left to try."""


#
# Owners
#


@dataclass(frozen=True, kw_only=True)
class Own(Expr):
    """A value the function just made, which it owns as `name` from here
    on, until something takes it. One taken where it is made needs no
    name."""

    name: str
    value: Expr


@dataclass(frozen=True, kw_only=True)
class Dup(Expr):
    """A value for one more owner, while it stays whose it was."""

    value: Expr


@dataclass(frozen=True, kw_only=True)
class Drop(Expr):
    """Let go of what `name` owns: each block it holds has one owner fewer,
    and a block with none left is freed."""

    name: str


@dataclass(frozen=True, kw_only=True)
class Take(Expr):
    """Take apart the struct, the record or the case of an enum that
    `subject` owns, or a box of one. `names` has a name for each field: the
    name owns the field in the body, and a field with none is dropped. A
    box's block is freed, or kept for a box of its size that the body makes.
    A box with other owners is left to them, and each named field counts one
    more owner."""

    subject: str
    tag: int | None
    names: tuple[str | None, ...]
    body: Expr


#
# Values
#


@dataclass(frozen=True, kw_only=True)
class Box(Expr):
    """`&e`: a new box that holds the operand. A `Record` or a `Case` that
    is the operand itself is built in the box."""

    operand: Expr


@dataclass(frozen=True, kw_only=True)
class Deref(Expr):
    """What a box holds."""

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
class Field(Expr):
    """A field of a struct or a record, or with `tag` of that case of an
    enum."""

    receiver: Expr
    index: int
    tag: int | None = None


@dataclass(frozen=True, kw_only=True)
class IsCase(Expr):
    """Whether an enum's value is its case `tag`."""

    value: Expr
    tag: int


@dataclass(frozen=True, kw_only=True)
class Index(Expr):
    receiver: Expr
    index: Expr


@dataclass(frozen=True, kw_only=True)
class Lambda(Expr):
    """A closure: its code, and an environment that takes each of
    `captures`. The code owns its parameters, and reads what was captured
    with `Capture`."""

    parameters: tuple[Parameter, ...]
    captures: tuple[Expr, ...]
    body: Expr


@dataclass(frozen=True, kw_only=True)
class Call(Expr):
    """A call of the code a closure holds, which takes the closure and its
    arguments."""

    callee: Expr
    arguments: tuple[Expr, ...]


@dataclass(frozen=True, kw_only=True)
class MethodCall(Expr):
    """A call of a method. The receiver, when the method takes one, is the
    first argument. `lent` says which arguments the method only reads: none
    when it is empty. A method the compiler supplies reads its arguments,
    but `set`: it changes the span it is given where its owner has it, and
    takes the new element."""

    method: Method | Builtin
    type_arguments: tuple[types.Type, ...] = ()
    lent: tuple[bool, ...] = ()
    arguments: tuple[Expr, ...]


@dataclass(frozen=True, kw_only=True)
class Join(Expr):
    """One new text: `pieces[0]`, `texts[0]`, `pieces[1]` and so on."""

    pieces: tuple[str, ...]
    texts: tuple[Expr, ...]
