"""Types and the declarations they name.

There are no type variables or schemes. Inside the body it parameterizes, a
type parameter is a type of its own, `ParamType`: a method is typed once with
its parameters standing for nothing, and lowered once for each set of types
`instantiate` puts in their place. A struct type aliases its declaration, and
declarations compare by identity, so types are nominal.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial

from . import ast, vocab

__all__ = [
    "BOOL",
    "FLOAT32",
    "FLOAT64",
    "INT32",
    "TEXT",
    "UINT8",
    "UNIT",
    "USIZE",
    "ArrayType",
    "BoxType",
    "Bundle",
    "ConstDecl",
    "Declaration",
    "EnumDecl",
    "EnumType",
    "Field",
    "FnType",
    "FunctionDecl",
    "ImplDecl",
    "LengthType",
    "Module",
    "ParamType",
    "PrimitiveType",
    "RecordType",
    "SpanType",
    "StructDecl",
    "StructType",
    "TraitDecl",
    "Type",
    "describe",
    "instantiate",
    "is_rigid",
    "number",
    "parts",
]


#
# Public API
#


def describe(type_: Type, qualified: bool = False) -> str:
    """Spell a type as source would, or qualified by module to name what is emitted."""

    match type_:
        case PrimitiveType(name=name):
            return name
        case ArrayType(element=element, length=length):
            return f"Arr({describe(element, qualified)}, {describe(length)})"
        case LengthType(value=value):
            return str(value)
        case SpanType(element=element):
            return f"Span({describe(element, qualified)})"
        case BoxType(element=element):
            return f"&{describe(element, qualified)}"
        case RecordType(fields=fields):
            return (
                "{"
                + ", ".join(f"{f.name}: {describe(f.type, qualified)}" for f in fields)
                + "}"
            )
        case (
            StructType(declaration=declaration, arguments=arguments)
            | EnumType(declaration=declaration, arguments=arguments)
        ):
            spelled = ", ".join(map(partial(describe, qualified=qualified), arguments))
            name = declaration.qualified if qualified else declaration.name
            return name + (f"({spelled})" if arguments else "")
        case FnType(params=params, result=result):
            return f"Fn({', '.join(map(partial(describe, qualified=qualified), params))}) -> {describe(result, qualified)}"
        case ParamType(name=name):
            return name


def is_rigid(type_: Type) -> bool:
    """Whether a type mentions a type parameter."""
    return isinstance(type_, ParamType) or any(map(is_rigid, parts(type_)))


def parts(type_: Type) -> tuple[Type, ...]:
    """The types a type is made of, the length of an array among them."""
    match type_:
        case ArrayType(element=element, length=length):
            return element, length
        case SpanType(element=element) | BoxType(element=element):
            return (element,)
        case RecordType(fields=fields):
            return tuple(f.type for f in fields)
        case StructType(arguments=arguments) | EnumType(arguments=arguments):
            return arguments
        case FnType(params=params, result=result):
            return (*params, result)
        case PrimitiveType() | ParamType() | LengthType():
            return ()


def number(length: LengthType | ParamType) -> int:
    """The number a length is. A const parameter counts as none."""
    return 0 if isinstance(length, ParamType) else length.value


def instantiate(type_: Type, arguments: Mapping[str, Type]) -> Type:
    """Replace each type parameter by what it stands for."""

    def change(part: Type) -> Type:
        return instantiate(part, arguments)

    match type_:
        case _ if not arguments:
            return type_
        case ParamType(name=name):
            return arguments[name]
        case ArrayType(element=element, length=length):
            count = change(length)
            assert isinstance(count, LengthType | ParamType)
            return ArrayType(change(element), count)
        case SpanType(element=element):
            return SpanType(change(element))
        case BoxType(element=element):
            return BoxType(change(element))
        case RecordType(fields=fields):
            return RecordType(tuple(Field(f.name, change(f.type)) for f in fields))
        case StructType(declaration=declaration, arguments=given):
            return StructType(declaration, tuple(map(change, given)))
        case EnumType(declaration=declaration, arguments=given):
            return EnumType(declaration, tuple(map(change, given)))
        case FnType(params=params, result=result):
            return FnType(tuple(map(change, params)), change(result))
        case PrimitiveType() | LengthType():
            return type_


type Type = (
    PrimitiveType
    | ArrayType
    | SpanType
    | BoxType
    | RecordType
    | StructType
    | EnumType
    | FnType
    | ParamType
    | LengthType
)


#
# Modules and declarations
#


@dataclass(eq=False)
class Module:
    """A module: the names visible in it and the impls in scope there.

    Declaring fills both, after which they are only read. Each declaration
    points to its module, so a body is resolved where it is written.
    """

    name: str
    node: ast.Module
    visible: dict[str, Declaration] = field(
        default_factory=lambda: dict[str, Declaration]()
    )
    impls: list[ImplDecl] = field(default_factory=lambda: list[ImplDecl]())
    # The consts and the functions visible here, by their names: no type has
    # one of them.
    constants: dict[str, ConstDecl] = field(
        default_factory=lambda: dict[str, ConstDecl]()
    )
    functions: dict[str, FunctionDecl] = field(
        default_factory=lambda: dict[str, FunctionDecl]()
    )


type Declaration = StructDecl | EnumDecl | TraitDecl


@dataclass(frozen=True, eq=False)
class StructDecl:
    node: ast.Struct
    module: Module

    @property
    def name(self) -> str:
        return self.node.name

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.node.name}"


@dataclass(frozen=True, eq=False)
class EnumDecl:
    node: ast.Enum
    module: Module

    @property
    def name(self) -> str:
        return self.node.name

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.node.name}"


@dataclass(frozen=True, eq=False)
class TraitDecl:
    node: ast.Trait
    module: Module

    @property
    def name(self) -> str:
        return self.node.name

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.node.name}"


@dataclass(frozen=True, eq=False)
class ConstDecl:
    node: ast.Constant
    module: Module

    @property
    def name(self) -> str:
        return self.node.name


@dataclass(frozen=True, eq=False)
class FunctionDecl:
    """A def at the top of a module, a method of the module's own impl."""

    node: ast.Def
    impl: ImplDecl

    @property
    def name(self) -> str:
        return self.node.name


@dataclass(frozen=True, eq=False)
class ImplDecl:
    """An impl block; without a trait it is the anonymous trait of its type.
    The functions of a module are an impl of their own, named by the
    module, with no type."""

    node: ast.Impl
    trait: TraitDecl | None
    module: Module
    head: Type
    functions: bool = False


@dataclass(frozen=True)
class Bundle:
    """What comes with a name: a declaration and the impls under it.

    Every impl of a trait is under the trait, whichever module it is written
    in, so a trait's methods are in scope wherever the trait is. A type's own
    impl, the anonymous trait of the type, is under the type. A module sees
    the impls under every name visible in it.
    """

    name: str
    declaration: StructDecl | EnumDecl | TraitDecl
    impls: tuple[ImplDecl, ...]


#
# Types
#


@dataclass(frozen=True)
class PrimitiveType:
    name: vocab.PrimitiveType


@dataclass(frozen=True)
class ArrayType:
    """`Arr(T, n)`: exactly `length` values. The length is a number, or a
    const parameter inside the body it parameterizes."""

    element: Type
    length: LengthType | ParamType

    @property
    def count(self) -> int:
        """How many values the array holds."""
        return number(self.length)


@dataclass(frozen=True)
class SpanType:
    """`Span(T)`: a view of some count of values in a boxed array."""

    element: Type


@dataclass(frozen=True)
class BoxType:
    """`&T`: a counted box on the heap that holds one `T`. It is the only
    pointer, so a type that holds itself holds a box of itself."""

    element: Type


@dataclass(frozen=True)
class RecordType:
    """A structural record; its fields are kept sorted by name."""

    fields: tuple[Field, ...]

    def __post_init__(self) -> None:
        if list(self.fields) != sorted(self.fields, key=lambda f: f.name):
            raise ValueError("record fields must be sorted by name")


@dataclass(frozen=True)
class StructType:
    declaration: StructDecl
    arguments: tuple[Type, ...] = ()


@dataclass(frozen=True)
class EnumType:
    declaration: EnumDecl
    arguments: tuple[Type, ...] = ()


@dataclass(frozen=True)
class FnType:
    """A closure taking `params` and answering `result`."""

    params: tuple[Type, ...]
    result: Type


@dataclass(frozen=True)
class ParamType:
    """A type parameter inside the body it parameterizes. It is a type of its
    own: it equals no other type, and it has the methods of its bounds alone.
    `instantiate` puts a type in its place."""

    name: str
    bounds: tuple[TraitDecl, ...]
    # A const parameter, `n: usize`: it stands for a number, a `LengthType`,
    # where a type argument is written, and has no bounds.
    const: bool = False


@dataclass(frozen=True)
class LengthType:
    """A number where a type argument stands: `3` in `Arr(i32, 3)`, and
    what a const parameter stands for. It is no value's type."""

    value: int


@dataclass(frozen=True)
class Field:
    name: str
    type: Type


BOOL = PrimitiveType("bool")
INT32 = PrimitiveType("i32")
USIZE = PrimitiveType("usize")
FLOAT32 = PrimitiveType("f32")
FLOAT64 = PrimitiveType("f64")
TEXT = PrimitiveType("string")
UNIT = PrimitiveType("unit")
UINT8 = PrimitiveType("u8")
