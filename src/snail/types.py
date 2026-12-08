"""Types and the declarations they name.

There are no type variables or schemes. Inside the body it parameterizes, a
type parameter is a type of its own, `ParamType`: a method is typed once with
its parameters standing for nothing, and lowered once for each set of types
`instantiate` puts in their place. A struct type aliases its declaration, and
declarations compare by identity, so types are nominal.
"""

from collections.abc import Iterable, Mapping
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
    "NamedDecl",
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
    "instantiation",
    "is_closed",
    "is_instantiable",
    "is_length",
    "parameter_names",
    "parts",
    "record_type",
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


def is_closed(type_: Type) -> bool:
    """Whether a type mentions no type parameter."""
    return not parameter_names(type_)


def parameter_names(type_: Type) -> frozenset[str]:
    """The names of the type parameters a type mentions."""
    if isinstance(type_, ParamType):
        return frozenset((type_.name,))
    return frozenset[str]().union(*map(parameter_names, parts(type_)))


def is_length(type_: Type) -> bool:
    return isinstance(type_, LengthType) or (
        isinstance(type_, ParamType) and type_.const
    )


def record_type(fields: Iterable[Field]) -> RecordType:
    return RecordType(tuple(sorted(fields, key=lambda f: f.name)))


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


def is_instantiable(type_: Type, arguments: Mapping[str, Type]) -> bool:
    """Whether `instantiate` has a type to put in place of each parameter."""
    return parameter_names(type_) <= arguments.keys()


def instantiation(
    pattern: Type,
    actual: Type,
    bound: Mapping[str, Type],
) -> Mapping[str, Type]:
    """What each type parameter of a pattern stands for in a type, for
    `instantiate` to put in its place. The first place a parameter is met
    binds it, to a length when it is a const parameter, and one `bound`
    holds stays as it is; a part of another shape than the pattern's
    teaches nothing."""
    match pattern:
        case ParamType(name=name) if name not in bound and (
            pattern.const == is_length(actual)
        ):
            return {**bound, name: actual}
        case _ if same_shape(pattern, actual):
            found = bound
            for part, given in zip(parts(pattern), parts(actual), strict=True):
                found = instantiation(part, given, found)
            return found
        case _:
            return bound


def same_shape(pattern: Type, actual: Type) -> bool:
    """Whether two types differ at most in their parts."""
    match pattern, actual:
        case StructType() | EnumType(), StructType() | EnumType():
            return pattern.declaration is actual.declaration
        case RecordType(), RecordType():
            return [f.name for f in pattern.fields] == [f.name for f in actual.fields]
        case FnType(), FnType():
            return len(pattern.params) == len(actual.params)
        case ArrayType() | SpanType() | BoxType(), _:
            return type(pattern) is type(actual)
        case _:
            return pattern == actual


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
    """A module: the names visible in it, and so the impls in scope there,
    those under its visible traits, structs and enums.

    Declaring fills the names, after which they are only read. Each
    declaration points to its module, so a body is resolved where it is
    written.
    """

    name: str
    node: ast.Module
    visible: dict[str, Declaration] = field(
        default_factory=lambda: dict[str, Declaration]()
    )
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
class NamedDecl[Node: ast.Struct | ast.Enum | ast.Trait]:
    """A struct, an enum or a trait: named by its node, in its module."""

    node: Node
    module: Module

    @property
    def name(self) -> str:
        return self.node.name

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.node.name}"


class StructDecl(NamedDecl[ast.Struct]):
    pass


class EnumDecl(NamedDecl[ast.Enum]):
    pass


@dataclass(frozen=True, eq=False)
class TraitDecl(NamedDecl[ast.Trait]):
    """A trait. Declaring fills `supertraits` once every name is visible:
    each trait it requires, and each one those require."""

    methods: Mapping[str, ast.Def]
    supertraits: list[TraitDecl] = field(default_factory=lambda: list[TraitDecl]())


@dataclass(frozen=True, eq=False)
class ConstDecl:
    node: ast.Constant
    module: Module

    @property
    def name(self) -> str:
        return self.node.name


@dataclass(frozen=True, eq=False)
class FunctionDecl:
    """A function at the top of a module."""

    node: ast.Def
    module: Module

    @property
    def name(self) -> str:
        return self.node.name


@dataclass(frozen=True, eq=False)
class ImplDecl:
    """An impl block; without a trait it is the anonymous trait of its type."""

    node: ast.Impl
    trait: TraitDecl | None
    module: Module
    head: Type
    methods: Mapping[str, ast.Def]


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
        """How many values the array holds. A const parameter counts as none."""
        return 0 if isinstance(self.length, ParamType) else self.length.value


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
    """A structural record; its fields are kept sorted by name, as
    `record_type` sorts them."""

    fields: tuple[Field, ...]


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
