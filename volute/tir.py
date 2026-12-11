"""Typed IR and elaboration (`ast.Program -> tir.Program`).

Every name, type, bound, impl coherence rule, `noa` constraint, escape set,
and pattern decision tree is settled while constructing `tir.Program`.
Structs, extern structs, and enums have distinct declaration nodes grouped
under `DataDecl`/`DataType`, and value operators are synthesized as primitive
`MethodDecl` impls rather than bespoke IR nodes. Nothing here knows about Wasm.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from pathlib import Path
from typing import Literal, TypeIs

from . import ast, vocab
from .excepts import InternalError, UserError
from .source import File, Loc

__all__ = [
    "BOOL",
    "BYTES",
    "FLOAT32",
    "FLOAT64",
    "INT32",
    "NEVER",
    "UINT8",
    "UNIT",
    "USIZE",
    "AddrOf",
    "Array",
    "ArrayType",
    "Build",
    "Call",
    "CaseDecl",
    "Const",
    "Convert",
    "DataDecl",
    "DataType",
    "Decl",
    "Deref",
    "EnumDecl",
    "Expr",
    "ExternLink",
    "ExternStructDecl",
    "Field",
    "FieldDecl",
    "GenericArg",
    "GenericParam",
    "If",
    "ImplDecl",
    "Index",
    "IntrinsicLink",
    "Jump",
    "Local",
    "Loop",
    "MethodBody",
    "MethodDecl",
    "Module",
    "ParamType",
    "PrimBinary",
    "PrimConst",
    "PrimUnary",
    "PrimitiveType",
    "Program",
    "PtrType",
    "RawAddrOf",
    "Seq",
    "Set",
    "SpanOf",
    "SpanType",
    "StructDecl",
    "Tag",
    "TraitCall",
    "TraitDecl",
    "TraitRef",
    "Type",
    "Unreachable",
    "ValueArg",
    "ValueConst",
    "ValueParam",
    "ValueRef",
    "Var",
    "case_fields_of",
    "cases_of",
    "describe",
    "describe_arg",
    "describe_trait",
    "describe_value",
    "elaborate",
    "extern_option_inner",
    "free_params",
    "free_params_trait",
    "is_extern_struct",
    "is_place",
    "is_type",
    "map_types",
    "match_trait_impl",
    "resolve_trait_impl",
    "self_param_type",
    "struct_fields_of",
    "substitute",
    "substitute_arg",
    "substitute_trait",
    "substitute_value",
    "unify",
]


#
# Public API
#


def elaborate(
    program: ast.Program,
    entry: str,
    config: vocab.BuildConfig = vocab.DEFAULT_CONFIG,
) -> Program:
    """Elaborate `program` into a fully typed, resolved `tir.Program`."""
    selected = select_program(program, config)
    el = Elaborator(selected, config.arch)
    el.declare_modules()
    el.declare_headers()
    el.resolve_declarations()
    el.elaborate_bodies()
    main = el.resolve_entry(entry)
    return Program(
        entry=main,
        arch=config.arch,
        impls_by_trait={tr: tuple(xs) for tr, xs in el.impls_by_trait.items()},
        arc_impl=el.arc_impl(),
    )


@dataclass(frozen=True)
class Program:
    """An elaborated program, ready to lower from its validated `entry` main method."""

    entry: MethodDecl
    arch: vocab.Arch
    impls_by_trait: Mapping[TraitDecl, tuple[ImplDecl, ...]]
    arc_impl: ImplDecl


def is_type(arg: GenericArg) -> TypeIs[Type]:
    return not isinstance(arg, VALUE_ARG_TYPES)


def map_types(type_: Type, fn: Callable[[Type], Type]) -> Type:
    """Transform `type_` bottom-up, applying `fn` to each node."""
    match type_:
        case PrimitiveType() | ParamType():
            return fn(type_)
        case ArrayType(element=element, length=length):
            return fn(ArrayType(map_types(element, fn), length))
        case SpanType(element=element):
            return fn(SpanType(map_types(element, fn)))
        case DataType(decl=decl, args=args):
            return fn(
                DataType(
                    decl,
                    tuple(map_types(a, fn) if is_type(a) else a for a in args),
                )
            )
        case PtrType(kind=kind, target=target):
            return fn(PtrType(kind, map_types(target, fn)))


def substitute_value(val: ValueArg, env: Mapping[GenericParam, GenericArg]) -> ValueArg:
    if isinstance(val, ValueParam) and val in env:
        sub = env[val]
        assert isinstance(sub, VALUE_ARG_TYPES)
        return sub
    return val


def substitute_arg(
    arg: GenericArg, env: Mapping[GenericParam, GenericArg]
) -> GenericArg:
    if is_type(arg):
        return substitute(arg, env)
    return substitute_value(arg, env)


def substitute(type_: Type, env: Mapping[GenericParam, GenericArg]) -> Type:
    if not env:
        return type_
    match type_:
        case PrimitiveType():
            return type_
        case ParamType():
            if type_ in env:
                sub = env[type_]
                assert is_type(sub)
                return sub
            return type_
        case ArrayType(element=element, length=length):
            return ArrayType(substitute(element, env), substitute_value(length, env))
        case SpanType(element=element):
            return SpanType(substitute(element, env))
        case DataType(decl=decl, args=args):
            return DataType(decl, tuple(substitute_arg(a, env) for a in args))
        case PtrType(kind=kind, target=target):
            return PtrType(kind, substitute(target, env))


def substitute_trait(ref: TraitRef, env: Mapping[GenericParam, GenericArg]) -> TraitRef:
    if not env or not ref.args:
        return ref
    return TraitRef(ref.decl, tuple(substitute_arg(a, env) for a in ref.args))


def free_params_arg(arg: GenericArg) -> frozenset[GenericParam]:
    if is_type(arg):
        return free_params(arg)
    return frozenset((arg,)) if isinstance(arg, ValueParam) else frozenset()


def free_params(type_: Type) -> frozenset[GenericParam]:
    found: set[GenericParam] = set()

    def walk(ty: Type) -> None:
        match ty:
            case PrimitiveType():
                pass
            case ParamType():
                found.add(ty)
            case ArrayType(element=element, length=length):
                walk(element)
                if isinstance(length, ValueParam):
                    found.add(length)
            case SpanType(element=element):
                walk(element)
            case DataType(args=args):
                for a in args:
                    if is_type(a):
                        walk(a)
                    elif isinstance(a, ValueParam):
                        found.add(a)
            case PtrType(target=target):
                walk(target)

    walk(type_)
    return frozenset(found)


def free_params_trait(ref: TraitRef) -> frozenset[GenericParam]:
    found: set[GenericParam] = set()
    for arg in ref.args:
        found.update(free_params_arg(arg))
    return frozenset(found)


def unify_arg(
    pattern: GenericArg,
    actual: GenericArg,
    formals: frozenset[GenericParam],
    bound: Mapping[GenericParam, GenericArg],
    *,
    strict: bool = True,
) -> Mapping[GenericParam, GenericArg] | None:
    """Match generic argument `pattern` against `actual`, binding `formals`."""
    if isinstance(pattern, ParamType) and pattern in formals:
        if not is_type(actual):
            return None
        if pattern in bound:
            return bound if (not strict or bound[pattern] == actual) else None
        return {**bound, pattern: actual}
    if isinstance(pattern, ValueParam) and pattern in formals:
        if is_type(actual) or pattern.type != actual.type:
            return None
        if pattern in bound:
            return bound if (not strict or bound[pattern] == actual) else None
        return {**bound, pattern: actual}
    if is_type(pattern) and is_type(actual):
        pairs = type_children(pattern, actual)
        if pairs is not None:
            cur: Mapping[GenericParam, GenericArg] = bound
            for p, a in pairs:
                nxt = unify_arg(p, a, formals, cur, strict=strict)
                if nxt is None:
                    return None
                cur = nxt
            return cur
    if not strict or pattern == actual:
        return bound
    return None


def unify(
    pattern: Type,
    actual: Type,
    formals: frozenset[GenericParam],
    bound: Mapping[GenericParam, GenericArg],
    *,
    strict: bool = True,
) -> Mapping[GenericParam, GenericArg] | None:
    """Match `pattern` against `actual`, binding `formals` (strict or best-effort)."""
    return unify_arg(pattern, actual, formals, bound, strict=strict)


def match_impl_bindings(
    impl: ImplDecl,
    receiver: Type,
    trait_args: tuple[GenericArg, ...],
    implements_fn: Callable[[Type, TraitRef], bool],
    *,
    complete: bool,
) -> Mapping[GenericParam, GenericArg] | None:
    formals = frozenset(impl.formals)
    bound = unify(impl.target, receiver, formals, {})
    if bound is None:
        return None
    if trait_args:
        assert impl.trait is not None
        if len(trait_args) != len(impl.trait.args):
            return None
        for pat, act in zip(impl.trait.args, trait_args, strict=True):
            bound = unify_arg(pat, act, formals, bound)
            if bound is None:
                return None
    if complete and any(f not in bound for f in impl.formals):
        return None
    for formal in impl.formals:
        if isinstance(formal, ValueParam) or formal not in bound:
            continue
        actual = bound[formal]
        assert is_type(actual)
        for req in formal.bounds:
            sub_req = substitute_trait(req, bound)
            if not complete and (free_params_trait(sub_req) & formals):
                continue
            if not implements_fn(actual, sub_req):
                return None
    return bound


def match_trait_impl(
    impl: ImplDecl,
    receiver: Type,
    trait_args: tuple[GenericArg, ...],
    implements_fn: Callable[[Type, TraitRef], bool],
) -> tuple[GenericArg, ...] | None:
    assert impl.trait is not None
    if len(trait_args) != len(impl.trait.args):
        return None
    bound = match_impl_bindings(
        impl, receiver, trait_args, implements_fn, complete=True
    )
    if bound is None:
        return None
    return tuple(bound[f] for f in impl.formals)


def resolve_trait_impl(
    impls_by_trait: Mapping[TraitDecl, Iterable[ImplDecl]],
    trait: TraitRef,
    receiver: Type,
) -> tuple[ImplDecl, tuple[GenericArg, ...]]:
    """Find the concrete impl of `trait` for `receiver` during specialization."""

    def implements_concrete(ty: Type, tr: TraitRef) -> bool:
        return any(
            match_trait_impl(impl, ty, tr.args, implements_concrete) is not None
            for impl in impls_by_trait.get(tr.decl, ())
        )

    for impl in impls_by_trait.get(trait.decl, ()):
        bindings = match_trait_impl(impl, receiver, trait.args, implements_concrete)
        if bindings is not None:
            return impl, bindings
    raise InternalError(
        f"missing impl of {describe_trait(trait, qualified=True)} for"
        f" {describe(receiver)}"
    )


def describe_value(val: ValueArg) -> str:
    match val:
        case ValueConst(value=value):
            return str(value).lower() if isinstance(value, bool) else str(value)
        case ValueParam(name=name):
            return name


def describe_arg(arg: GenericArg, qualified: bool = False) -> str:
    return describe(arg, qualified) if is_type(arg) else describe_value(arg)


def describe_trait(ref: TraitRef, qualified: bool = False) -> str:
    """Spell a parameterized trait reference."""
    name = ref.decl.qualified if qualified else ref.decl.name
    if not ref.args:
        return name
    spelled = ", ".join(map(partial(describe_arg, qualified=qualified), ref.args))
    return f"{name}<{spelled}>"


def describe(type_: Type, qualified: bool = False) -> str:
    """Spell a type as source would, or qualified by module for emitted names."""
    match type_:
        case PrimitiveType(name=name):
            return name
        case ArrayType(element=element, length=length):
            return f"[{describe_value(length)}]{describe(element, qualified)}"
        case SpanType(element=element):
            return f"[]{describe(element, qualified)}"
        case DataType(decl=decl, args=args):
            name = decl.qualified if qualified else decl.name
            if not args:
                return name
            spelled = ", ".join(map(partial(describe_arg, qualified=qualified), args))
            return f"{name}<{spelled}>"
        case ParamType(name=name):
            return name
        case PtrType(kind=kind, target=target):
            return f"{PTR_PREFIXES[kind]}{describe(target, qualified)}"


def struct_fields_of(type_: DataType) -> tuple[FieldDecl, ...]:
    if not isinstance(type_.decl, StructDecl):
        return ()
    env = dict(zip(type_.decl.formals, type_.args, strict=True))
    return tuple(FieldDecl(f.name, substitute(f.type, env)) for f in type_.decl.fields)


def case_fields_of(type_: DataType, tag: int) -> tuple[FieldDecl, ...]:
    match type_.decl:
        case StructDecl(fields=fields):
            assert tag == 0
            raw = fields
        case EnumDecl(cases=cases):
            raw = cases[tag].fields
        case ExternStructDecl():
            raise InternalError(
                f"extern struct {type_.decl.name} has no fields", type_.decl.loc
            )
    env = dict(zip(type_.decl.formals, type_.args, strict=True))
    return tuple(FieldDecl(f.name, substitute(f.type, env)) for f in raw)


def cases_of(
    type_: DataType,
) -> tuple[tuple[str | None, int, tuple[FieldDecl, ...]], ...]:
    env = dict(zip(type_.decl.formals, type_.args, strict=True))
    match type_.decl:
        case StructDecl(fields=fields):
            return (
                (
                    None,
                    0,
                    tuple(FieldDecl(f.name, substitute(f.type, env)) for f in fields),
                ),
            )
        case EnumDecl(cases=cases):
            return tuple(
                (
                    case.name,
                    case.tag,
                    tuple(
                        FieldDecl(f.name, substitute(f.type, env)) for f in case.fields
                    ),
                )
                for case in cases
            )
        case ExternStructDecl():
            return ()


def is_place(expr: Expr) -> bool:
    match expr:
        case Local() | Deref():
            return True
        case Field(receiver=r):
            return (
                isinstance(r.type, DataType)
                and isinstance(r.type.decl, StructDecl)
                and is_place(r)
            )
        case Index(receiver=r):
            return isinstance(r.type, SpanType) or is_place(r)
        case _:
            return False


def self_param_type(self_kind: vocab.SelfKind, receiver: Type) -> Type:
    if self_kind in ("strong", "raw"):
        return PtrType(self_kind, receiver)
    return receiver


def is_extern_struct(type_: Type) -> bool:
    return isinstance(type_, DataType) and isinstance(type_.decl, ExternStructDecl)


def extern_option_inner(type_: Type) -> DataType | None:
    if (
        isinstance(type_, DataType)
        and type_.decl.qualified == "prelude.core.Option"
        and len(type_.args) == 1
        and is_type(type_.args[0])
        and is_extern_struct(type_.args[0])
    ):
        assert isinstance(type_.args[0], DataType)
        return type_.args[0]
    return None


#
# Modules, declarations, and types
#


@dataclass(eq=False)
class Module:
    name: str
    visible: dict[str, Decl] = field(default_factory=dict)
    inherent_impls: list[ImplDecl] = field(default_factory=list)
    trait_impls: dict[TraitDecl, list[ImplDecl]] = field(default_factory=dict)


@dataclass(frozen=True)
class FieldDecl:
    name: str
    type: Type


@dataclass(frozen=True)
class CaseDecl:
    name: str
    tag: int
    fields: tuple[FieldDecl, ...]


@dataclass(eq=False)
class StructDecl:
    name: str
    module: Module
    loc: Loc
    formals: tuple[GenericParam, ...] = ()
    fields: tuple[FieldDecl, ...] = ()

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"


@dataclass(eq=False)
class ExternStructDecl:
    name: str
    module: Module
    loc: Loc

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"

    @property
    def formals(self) -> tuple[GenericParam, ...]:
        return ()


@dataclass(eq=False)
class EnumDecl:
    name: str
    module: Module
    loc: Loc
    formals: tuple[GenericParam, ...] = ()
    cases: tuple[CaseDecl, ...] = ()

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"

    def case_by_name(self, name: str) -> CaseDecl | None:
        for case in self.cases:
            if case.name == name:
                return case
        return None


type DataDecl = StructDecl | ExternStructDecl | EnumDecl


@dataclass(frozen=True)
class TraitRef:
    """An instantiated trait reference, e.g. `Mul<Vec2, Vec2>` or `Eq` (`args=()`)."""

    decl: TraitDecl
    args: tuple[GenericArg, ...] = ()


@dataclass(eq=False)
class TraitDecl:
    name: str
    module: Module
    loc: Loc
    formals: tuple[GenericParam, ...] = ()
    supers: tuple[TraitRef, ...] = ()
    self_param: ParamType = field(init=False)
    methods: dict[str, MethodDecl] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.self_param = ParamType("Self")

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"

    def required_for(
        self, self_type: Type, args: tuple[GenericArg, ...]
    ) -> tuple[TraitRef, ...]:
        env: dict[GenericParam, GenericArg] = {
            self.self_param: self_type,
            **dict(zip(self.formals, args, strict=True)),
        }
        return (
            TraitRef(self, args),
            *(substitute_trait(sup, env) for sup in self.supers),
        )


@dataclass(eq=False)
class ImplDecl:
    module: Module
    loc: Loc
    formals: tuple[GenericParam, ...]
    target: Type
    trait: TraitRef | None
    methods: dict[str, MethodDecl] = field(default_factory=dict)


@dataclass(frozen=True)
class ExternLink:
    link_name: str


@dataclass(frozen=True)
class IntrinsicLink:
    link_name: str


@dataclass(frozen=True)
class PrimUnary:
    op: vocab.UnaryOperator
    prim: vocab.PrimitiveType


@dataclass(frozen=True)
class PrimBinary:
    op: vocab.BinaryOperator
    prim: vocab.PrimitiveType


@dataclass(frozen=True)
class PrimConst:
    value: bool


type MethodBody = (
    Expr | ExternLink | IntrinsicLink | PrimUnary | PrimBinary | PrimConst | None
)


@dataclass(eq=False)
class MethodDecl:
    name: str
    loc: Loc
    module: Module
    owner: ImplDecl | TraitDecl
    formals: tuple[GenericParam, ...]
    self_kind: vocab.SelfKind | None
    self_type: Type
    params: tuple[tuple[str, Type], ...]
    result: Type
    noa: bool = False
    body: MethodBody = None
    param_locals: tuple[int, ...] = ()
    escaped: frozenset[int] = frozenset()
    addressed: frozenset[int] = frozenset()

    @property
    def self_param_type(self) -> Type:
        assert self.self_kind is not None
        return self_param_type(self.self_kind, self.self_type)


type Decl = DataDecl | TraitDecl


@dataclass(frozen=True)
class PrimitiveType:
    name: vocab.PrimitiveType


@dataclass(frozen=True)
class DataType:
    decl: DataDecl
    args: tuple[GenericArg, ...] = ()


@dataclass(frozen=True)
class ArrayType:
    element: Type
    length: ValueArg


@dataclass(frozen=True)
class SpanType:
    element: Type


@dataclass(frozen=True)
class PtrType:
    kind: vocab.PtrKind
    target: Type


@dataclass(eq=False)
class ParamType:
    """A rigid type parameter; compared and hashed by identity across declarations."""

    name: str
    bounds: tuple[TraitRef, ...] = ()
    default: Type | None = None


@dataclass(eq=False)
class ValueParam:
    """A rigid compile-time value parameter; compared and hashed by identity."""

    name: str
    type: PrimitiveType


@dataclass(frozen=True)
class ValueConst:
    """A resolved compile-time constant scalar value."""

    value: int | bool
    type: PrimitiveType


type Type = PrimitiveType | DataType | ArrayType | SpanType | PtrType | ParamType
type ValueArg = ValueConst | ValueParam
type GenericParam = ParamType | ValueParam
type GenericArg = Type | ValueArg
type Scope = Mapping[str, Type | Decl | ValueParam]

VALUE_ARG_TYPES = (ValueConst, ValueParam)
VALUE_PARAM_PRIMS: frozenset[vocab.PrimitiveType] = frozenset((*vocab.INTEGERS, "Bool"))
AST_TYPE_NODES = (
    ast.PrimitiveType,
    ast.IdType,
    ast.ArrayType,
    ast.SpanType,
    ast.PtrType,
)

PTR_PREFIXES: Mapping[vocab.PtrKind, str] = {"strong": "&", "weak": "^", "raw": "*"}
SELF_SPELLING: Mapping[vocab.SelfKind, str] = {
    "value": "self",
    "strong": "&self",
    "raw": "*self",
}

BOOL = PrimitiveType("Bool")
INT32 = PrimitiveType("Int32")
USIZE = PrimitiveType("USize")
FLOAT32 = PrimitiveType("Float32")
FLOAT64 = PrimitiveType("Float64")
UNIT = PrimitiveType("Unit")
NEVER = PrimitiveType("Never")
UINT8 = PrimitiveType("UInt8")
BYTES = SpanType(UINT8)


#
# Typed expressions (patterns already compiled to decision trees)
#


@dataclass(frozen=True)
class Const:
    value: bool | int | float | bytes | None
    type: PrimitiveType | SpanType


@dataclass(frozen=True)
class ValueRef:
    param: ValueParam
    type: PrimitiveType


@dataclass(frozen=True)
class Local:
    id: int
    name: str
    type: Type


@dataclass(frozen=True)
class Var:
    local: Local
    init: Expr
    rest: Expr
    type: Type


@dataclass(frozen=True)
class Seq:
    first: Expr
    rest: Expr
    type: Type


@dataclass(frozen=True)
class If:
    condition: Expr
    then: Expr
    otherwise: Expr
    type: Type


@dataclass(frozen=True)
class Loop:
    label: int
    body: Expr
    type: Type


@dataclass(frozen=True)
class Jump:
    label: int
    kind: Literal["break", "continue"]
    type: Type = field(default=NEVER, init=False)


@dataclass(frozen=True)
class Unreachable:
    type: Type


@dataclass(frozen=True)
class Deref:
    operand: Expr
    type: Type


@dataclass(frozen=True)
class Field:
    """Read field `index` of case `tag` (`tag=0` for structs) on `receiver`."""

    receiver: Expr
    tag: int
    index: int
    type: Type


@dataclass(frozen=True)
class Index:
    receiver: Expr
    index: Expr
    type: Type


@dataclass(frozen=True)
class Set:
    target: Expr
    value: Expr
    type: Type = field(default=UNIT, init=False)


@dataclass(frozen=True)
class AddrOf:
    operand: Expr
    type: PtrType


@dataclass(frozen=True)
class RawAddrOf:
    target: Expr
    type: PtrType


@dataclass(frozen=True)
class SpanOf:
    operand: Expr
    type: SpanType


@dataclass(frozen=True)
class Tag:
    """Read the discriminant tag of a multi-case data value."""

    subject: Expr
    type: Type = field(default=INT32, init=False)


@dataclass(frozen=True)
class Array:
    elements: tuple[Expr, ...]
    type: ArrayType


@dataclass(frozen=True)
class Build:
    """Construct a data value (`fields` in source eval order; `tag=0` for structs)."""

    tag: int
    fields: tuple[tuple[int, Expr], ...]
    type: DataType


@dataclass(frozen=True)
class Convert:
    value: Expr
    type: PrimitiveType


@dataclass(frozen=True)
class Call:
    method: MethodDecl
    impl: ImplDecl
    impl_args: tuple[GenericArg, ...]
    method_args: tuple[GenericArg, ...]
    receiver: Expr | None
    arguments: tuple[Expr, ...]
    type: Type


@dataclass(frozen=True)
class TraitCall:
    trait: TraitRef
    method: str
    receiver_type: Type
    method_args: tuple[GenericArg, ...]
    receiver: Expr | None
    arguments: tuple[Expr, ...]
    type: Type


type Expr = (
    Const
    | ValueRef
    | Local
    | Var
    | Seq
    | If
    | Loop
    | Jump
    | Unreachable
    | Deref
    | Field
    | Index
    | Set
    | AddrOf
    | RawAddrOf
    | SpanOf
    | Tag
    | Array
    | Build
    | Convert
    | Call
    | TraitCall
)


#
# Elaboration (`ast.Program -> tir.Program`)
#


type TargetKey = DataDecl | tuple[str, str] | str | None


@dataclass(eq=False)
class PendingImpl:
    module: Module
    node: ast.Impl
    target_key: TargetKey
    resolved: ImplDecl | None = None


@dataclass
class Elaborator:
    program: ast.Program
    arch: vocab.Arch = vocab.DEFAULT_CONFIG.arch
    modules: dict[str, Module] = field(default_factory=dict)
    modules_seeing: dict[Decl, list[Module]] = field(default_factory=dict)
    datas: dict[StructDecl | EnumDecl, ast.Struct | ast.Enum] = field(
        default_factory=dict
    )
    traits: dict[TraitDecl, ast.Trait] = field(default_factory=dict)
    trait_defs: dict[TraitDecl, dict[str, ast.Def]] = field(default_factory=dict)
    all_pending_impls: list[PendingImpl] = field(default_factory=list)
    pending_inherent_impls: dict[DataDecl, list[PendingImpl]] = field(
        default_factory=dict
    )
    pending_trait_impls: dict[TraitDecl, list[PendingImpl]] = field(
        default_factory=dict
    )
    pending_other_impls: list[PendingImpl] = field(default_factory=list)
    pending_impl_methods: dict[ImplDecl, dict[str, ast.Def]] = field(
        default_factory=dict
    )
    prim_impls: list[ImplDecl] = field(default_factory=list)
    impls_by_trait: dict[TraitDecl, list[ImplDecl]] = field(default_factory=dict)
    ast_defs: dict[MethodDecl, ast.Def] = field(default_factory=dict)
    resolving_impls: set[PendingImpl] = field(default_factory=set)
    resolving_data: set[DataDecl] = field(default_factory=set)
    resolved_data: set[DataDecl] = field(default_factory=set)
    resolving_traits: set[TraitDecl] = field(default_factory=set)
    resolved_traits: set[TraitDecl] = field(default_factory=set)
    resolving_methods: set[tuple[ImplDecl, str]] = field(default_factory=set)
    elaborating_bodies: set[MethodDecl] = field(default_factory=set)
    elaborated_bodies: set[MethodDecl] = field(default_factory=set)
    declarations_resolved: bool = False
    proving: set[tuple[Type, TraitRef]] = field(default_factory=set)

    def declare_modules(self) -> None:
        visible: dict[str, dict[str, Decl]] = {}
        exported: dict[str, dict[str, Decl]] = {}
        for name, file in self.program.modules.items():
            module = Module(name)
            self.modules[name] = module
            named = tuple(n for n in file.definitions if not isinstance(n, ast.Impl))
            decls = unique_map(
                ((n.name, n.loc, self._shell(n, module)) for n in named),
                "definition",
            )
            visible[name] = dict(decls)
            exp_names = file.export.names if file.export is not None else ()
            exported[name] = {sym: decls[sym] for sym in exp_names if sym in decls}

        prelude_exports = (
            self.program.modules["prelude"].export.names
            if self.program.modules["prelude"].export is not None
            else ()
        )
        core_exports = (
            self.program.modules["prelude.core"].export.names
            if self.program.modules["prelude.core"].export is not None
            else ()
        )

        def module_imports(
            name: str, file: ast.File
        ) -> list[tuple[str, tuple[str, ...], Loc | None]]:
            items: list[tuple[str, tuple[str, ...], Loc | None]] = []
            if not is_prelude(name):
                items.append(("prelude", prelude_exports, None))
            elif name not in ("prelude", "prelude.core"):
                items.append(("prelude.core", core_exports, None))
            items.extend((i.module, i.names, i.loc) for i in file.imports)
            return items

        changed = True
        while changed:
            changed = False
            for name, file in self.program.modules.items():
                seen = visible[name]
                for mod_name, names, loc in module_imports(name, file):
                    if mod_name not in exported:
                        continue
                    for sym in names:
                        if sym not in exported[mod_name]:
                            continue
                        target = exported[mod_name][sym]
                        if sym in seen:
                            if seen[sym] is target:
                                continue
                            if loc is None:
                                raise UserError(
                                    seen[sym].loc,
                                    "duplicate-name",
                                    f"{sym} is already named by the {mod_name}",
                                )
                            raise UserError(
                                loc, "duplicate-name", f"{sym} is already named"
                            )
                        seen[sym] = target
                        changed = True
                if file.export is not None:
                    for sym in file.export.names:
                        if sym in seen and sym not in exported[name]:
                            exported[name][sym] = seen[sym]
                            changed = True

        for name, file in self.program.modules.items():
            for mod_name, names, loc in module_imports(name, file):
                if mod_name not in exported:
                    raise UserError(
                        loc or file.loc, "missing-module", f"no module {mod_name}"
                    )
                for sym in names:
                    if sym not in exported[mod_name]:
                        raise UserError(
                            loc or file.loc,
                            "missing-symbol",
                            f"{mod_name} does not export {sym}",
                        )
            if file.export is not None:
                for sym in file.export.names:
                    if sym not in visible[name]:
                        raise UserError(
                            file.export.loc,
                            "missing-symbol",
                            f"{sym} is not declared in this module",
                        )
            self.modules[name].visible.update(visible[name])
        for module in self.modules.values():
            for decl in dict.fromkeys(module.visible.values()):
                self.modules_seeing.setdefault(decl, []).append(module)

    def _shell(self, node: ast.DataDef | ast.Trait, module: Module) -> Decl:
        check_type_name(node.name, node.loc)
        match node:
            case ast.Struct():
                decl = StructDecl(node.name, module, node.loc)
                self.datas[decl] = node
                return decl
            case ast.ExternStruct():
                return ExternStructDecl(node.name, module, node.loc)
            case ast.Enum():
                decl = EnumDecl(node.name, module, node.loc)
                self.datas[decl] = node
                return decl
            case ast.Trait():
                decl = TraitDecl(node.name, module, node.loc)
                self.traits[decl] = node
                return decl

    def declare_headers(self) -> None:
        self._declare_formal_shells()
        self._index_impls()
        self._resolve_trait_defaults(prelude_only=True)
        self._synthesize_primitive_impls()
        self._resolve_trait_defaults(prelude_only=False)
        self._resolve_supertraits()
        self._resolve_all_formal_bounds()

    def _declare_formal_shells(self) -> None:
        for decl, node in self.datas.items():
            decl.formals = self._make_formal_shells(
                node.formals, decl.module, allow_defaults=False
            )
        for trait, node in self.traits.items():
            trait.formals = self._make_formal_shells(
                node.formals, trait.module, allow_defaults=True
            )

    def _resolve_trait_defaults(self, *, prelude_only: bool) -> None:
        for trait, node in self.traits.items():
            if is_prelude(trait.module.name) != prelude_only:
                continue
            for i, (formal, f_node) in enumerate(
                zip(trait.formals, node.formals, strict=True)
            ):
                if f_node.default is None:
                    continue
                assert isinstance(formal, ParamType)
                scope = type_scope(trait.module, trait.formals[:i], trait.self_param)
                formal.default = self._resolve(
                    f_node.default, scope, trait.module, check_bounds=False
                )

    def _resolve_supertraits(self) -> None:
        direct: dict[TraitDecl, tuple[TraitRef, ...]] = {}
        for trait, node in self.traits.items():
            scope = type_scope(trait.module, trait.formals, trait.self_param)
            direct[trait] = tuple(
                self._resolve_trait_ref(
                    s, scope, trait.module, trait.self_param, check_bounds=False
                )
                for s in node.supers
            )
        for trait in self.traits:
            self._check_supertrait_cycle(trait, direct)
        for trait in self.traits:
            found: dict[TraitRef, None] = {}
            pending = list(reversed(direct[trait]))
            while pending:
                sup = pending.pop()
                if sup in found:
                    continue
                found[sup] = None
                env: dict[GenericParam, GenericArg] = {
                    sup.decl.self_param: trait.self_param,
                    **dict(zip(sup.decl.formals, sup.args, strict=True)),
                }
                for next_sup in reversed(direct[sup.decl]):
                    pending.append(substitute_trait(next_sup, env))
            trait.supers = tuple(found)
            trait.self_param.bounds = trait.required_for(
                trait.self_param, trait.formals
            )

    def _resolve_all_formal_bounds(self) -> None:
        for decl, node in self.datas.items():
            scope = type_scope(decl.module, decl.formals)
            self._resolve_formal_bounds(
                decl.formals, node.formals, scope, decl.module, check_bounds=False
            )
        for trait, node in self.traits.items():
            scope = type_scope(trait.module, trait.formals, trait.self_param)
            self._resolve_formal_bounds(
                trait.formals, node.formals, scope, trait.module, check_bounds=False
            )

    def _check_supertrait_cycle(
        self, root: TraitDecl, direct: Mapping[TraitDecl, tuple[TraitRef, ...]]
    ) -> None:
        visited: set[TraitDecl] = set()
        stack = [s.decl for s in direct[root]]
        while stack:
            cur = stack.pop()
            if cur is root:
                raise UserError(
                    root.loc,
                    "bound-cycle",
                    f"trait {root.name} cannot have itself as a supertrait",
                )
            if cur not in visited:
                visited.add(cur)
                stack.extend(s.decl for s in direct[cur])

    def _make_formal_shells(
        self,
        nodes: tuple[ast.Formal, ...],
        module: Module,
        forbidden: frozenset[str] = frozenset(),
        *,
        allow_defaults: bool = False,
    ) -> tuple[GenericParam, ...]:
        parsed = unique_map(((f.name, f.loc, f) for f in nodes), "type parameter")
        result: list[GenericParam] = []
        seen_default = False
        for f in parsed.values():
            if f.value_type is not None:
                if f.name in forbidden:
                    raise UserError(
                        f.loc,
                        "duplicate-name",
                        f"{f.name} already names a parameter here",
                    )
                if seen_default:
                    raise UserError(
                        f.loc,
                        "default-type-parameter",
                        "type parameters with defaults must be trailing",
                    )
                if (
                    not isinstance(f.value_type, ast.PrimitiveType)
                    or f.value_type.name not in VALUE_PARAM_PRIMS
                ):
                    raise UserError(
                        f.value_type.loc,
                        "not-comptime",
                        "value parameter type must be an integer type or Bool",
                    )
                result.append(ValueParam(f.name, PrimitiveType(f.value_type.name)))
                continue
            check_type_name(f.name, f.loc)
            if f.name in module.visible or f.name in forbidden:
                raise UserError(
                    f.loc,
                    "duplicate-name",
                    f"{f.name} already names a type here; a type parameter"
                    " cannot take its name",
                )
            if f.default is not None:
                if not allow_defaults:
                    raise UserError(
                        f.loc,
                        "default-type-parameter",
                        "default type arguments are only allowed on trait declarations",
                    )
                seen_default = True
            elif seen_default:
                raise UserError(
                    f.loc,
                    "default-type-parameter",
                    "type parameters with defaults must be trailing",
                )
            result.append(ParamType(f.name))
        return tuple(result)

    def _resolve_formal_bounds(
        self,
        formals: tuple[GenericParam, ...],
        nodes: tuple[ast.Formal, ...],
        scope: Scope,
        module: Module,
        *,
        check_bounds: bool,
    ) -> None:
        for formal, f_node in zip(formals, nodes, strict=True):
            if isinstance(formal, ValueParam):
                continue
            expanded: list[TraitRef] = []
            for b_node in f_node.bounds:
                ref = self._resolve_trait_ref(
                    b_node, scope, module, formal, check_bounds=check_bounds
                )
                expanded.extend(ref.decl.required_for(formal, ref.args))
            formal.bounds = tuple(dict.fromkeys(expanded))

    def make_formals(
        self,
        nodes: tuple[ast.Formal, ...],
        module: Module,
        outer_scope: Scope,
        forbidden: frozenset[str] = frozenset(),
        *,
        check_bounds: bool = True,
    ) -> tuple[GenericParam, ...]:
        formals = self._make_formal_shells(
            nodes, module, forbidden, allow_defaults=False
        )
        scope: dict[str, Type | Decl | ValueParam] = {
            **outer_scope,
            **{f.name: f for f in formals},
        }
        self._resolve_formal_bounds(
            formals, nodes, scope, module, check_bounds=check_bounds
        )
        return formals

    def _index_impls(self) -> None:
        self.trait_defs = {
            trait: unique_map(((d.name, d.loc, d) for d in node.body), "method")
            for trait, node in self.traits.items()
        }
        for name, file in self.program.modules.items():
            module = self.modules[name]
            for node in file.definitions:
                if not isinstance(node, ast.Impl):
                    continue
                pending = PendingImpl(module, node, impl_target_key(node, module))
                self.all_pending_impls.append(pending)
                if (
                    node.trait is not None
                    and isinstance(node.trait, ast.IdType)
                    and isinstance(tr := module.visible.get(node.trait.name), TraitDecl)
                ):
                    self.pending_trait_impls.setdefault(tr, []).append(pending)
                elif (
                    node.trait is None
                    and isinstance(node.type, ast.IdType)
                    and isinstance(
                        dd := module.visible.get(node.type.name),
                        StructDecl | ExternStructDecl | EnumDecl,
                    )
                ):
                    self.pending_inherent_impls.setdefault(dd, []).append(pending)
                else:
                    self.pending_other_impls.append(pending)

    def _record_impl(self, impl: ImplDecl) -> None:
        if impl.trait is not None:
            self.impls_by_trait.setdefault(impl.trait.decl, []).append(impl)

    def _attach_impl_to_modules(self, impl: ImplDecl, node: ast.Impl | None) -> None:
        if impl.trait is not None:
            for mod in self.modules_seeing.get(impl.trait.decl, ()):
                add_module_impl(mod, impl)
        elif node is not None and isinstance(node.type, ast.IdType):
            decl = impl.module.visible[node.type.name]
            for mod in self.modules_seeing.get(decl, ()):
                add_module_impl(mod, impl)
        else:
            for mod in self.modules.values():
                add_module_impl(mod, impl)

    def _synthesize_primitive_impls(self) -> None:
        core = self.modules["prelude.core"]

        def core_trait(name: str) -> TraitDecl:
            decl = core.visible[name]
            assert isinstance(decl, TraitDecl)
            return decl

        def add_prim_impl(
            prim: vocab.PrimitiveType,
            trait: TraitDecl,
            methods: tuple[
                tuple[str, tuple[tuple[str, Type], ...], Type, MethodBody], ...
            ],
            trait_args: tuple[GenericArg, ...] = (),
        ) -> None:
            target = PrimitiveType(prim)
            ref = TraitRef(
                trait,
                self.fill_defaults(trait, trait_args, target, trait.loc),
            )
            impl = ImplDecl(core, trait.loc, (), target, ref)
            for m_name, params, result, body in methods:
                impl.methods[m_name] = MethodDecl(
                    name=m_name,
                    loc=trait.loc,
                    module=core,
                    owner=impl,
                    formals=(),
                    self_kind="value",
                    self_type=target,
                    params=params,
                    result=result,
                    noa=True,
                    body=body,
                )
            self.prim_impls.append(impl)
            self._record_impl(impl)
            self._attach_impl_to_modules(impl, None)

        peq = core_trait("PartialEq")
        eq = core_trait("Eq")
        pord = core_trait("PartialOrd")
        ord_ = core_trait("Ord")

        for prim in (*vocab.NUMBERS, "Bool"):
            ty = PrimitiveType(prim)
            add_prim_impl(
                prim,
                peq,
                (
                    ("eq", (("other", ty),), BOOL, PrimBinary("==", prim)),
                    ("ne", (("other", ty),), BOOL, PrimBinary("!=", prim)),
                ),
            )
        add_prim_impl(
            "Unit",
            peq,
            (
                ("eq", (("other", UNIT),), BOOL, PrimConst(True)),
                ("ne", (("other", UNIT),), BOOL, PrimConst(False)),
            ),
        )
        for prim in (*vocab.INTEGERS, "Bool", "Unit"):
            add_prim_impl(prim, eq, ())

        for prim in vocab.NUMBERS:
            ty = PrimitiveType(prim)
            add_prim_impl(
                prim,
                pord,
                (
                    ("lt", (("other", ty),), BOOL, PrimBinary("<", prim)),
                    ("le", (("other", ty),), BOOL, PrimBinary("<=", prim)),
                    ("gt", (("other", ty),), BOOL, PrimBinary(">", prim)),
                    ("ge", (("other", ty),), BOOL, PrimBinary(">=", prim)),
                ),
            )
        for prim in vocab.INTEGERS:
            add_prim_impl(prim, ord_, ())

        for op, (trait_name, method_name) in vocab.BINARY_TRAITS.items():
            if op in ("==", "!=", "<", "<=", ">", ">="):
                continue
            trait = core_trait(trait_name)
            for prim in vocab.NUMBERS:
                res = vocab.binary_result(op, prim)
                if res is not None:
                    ty = PrimitiveType(prim)
                    add_prim_impl(
                        prim,
                        trait,
                        (
                            (
                                method_name,
                                (("other", ty),),
                                PrimitiveType(res),
                                PrimBinary(op, prim),
                            ),
                        ),
                    )

        for op, (trait_name, method_name) in vocab.UNARY_TRAITS.items():
            trait = core_trait(trait_name)
            for prim in (*vocab.NUMBERS, "Bool"):
                res = vocab.unary_result(op, prim)
                if res is not None:
                    add_prim_impl(
                        prim,
                        trait,
                        ((method_name, (), PrimitiveType(res), PrimUnary(op, prim)),),
                    )

    def _check_impl_defs(
        self,
        def_list: tuple[ast.Def, ...],
        module: Module,
        has_owner_formals: bool,
    ) -> dict[str, ast.Def]:
        defs = unique_map(((d.name, d.loc, d) for d in def_list), "method")
        for d in defs.values():
            if d.is_intrinsic:
                if not is_stdlib(module.name):
                    raise UserError(
                        d.loc,
                        "intrinsic-outside-stdlib",
                        "intrinsic def is only allowed in the standard library",
                    )
            elif d.link_name is not None and (d.formals or has_owner_formals):
                raise UserError(
                    d.loc,
                    "extern-signature",
                    "an extern def takes no type parameters, and neither does its impl",
                )
        return defs

    def ensure_impl_header(self, pending: PendingImpl) -> ImplDecl:
        if pending.resolved is not None:
            return pending.resolved
        if pending in self.resolving_impls:
            raise UserError(
                pending.node.loc,
                "comptime-cycle",
                "impl header depends on itself at compile time",
            )
        self.resolving_impls.add(pending)
        try:
            impl, defs = self._declare_impl(pending.node, pending.module)
            pending.resolved = impl
            self.pending_impl_methods[impl] = defs
            self._record_impl(impl)
            self._attach_impl_to_modules(impl, pending.node)
            return impl
        finally:
            self.resolving_impls.discard(pending)

    def ensure_trait_impls(
        self,
        trait: TraitDecl,
        receiver: Type | None = None,
        *,
        numeric_only: bool = False,
    ) -> None:
        if self.declarations_resolved:
            return
        key = type_key(receiver) if receiver is not None else None
        for pending in self.pending_trait_impls.get(trait, ()):
            if pending.resolved is not None:
                continue
            if numeric_only:
                if not (
                    isinstance(pending.target_key, tuple)
                    and pending.target_key[0] == "prim"
                    and pending.target_key[1] in vocab.NUMBERS
                ):
                    continue
            elif (
                key is not None
                and pending.target_key is not None
                and pending.target_key != key
            ):
                continue
            self.ensure_impl_header(pending)

    def ensure_inherent_impls(self, receiver: Type) -> None:
        if self.declarations_resolved:
            return
        if isinstance(receiver, DataType):
            for pending in self.pending_inherent_impls.get(receiver.decl, ()):
                if pending.resolved is None:
                    self.ensure_impl_header(pending)
            return
        key = type_key(receiver)
        for pending in self.pending_other_impls:
            if (
                pending.resolved is None
                and pending.node.trait is None
                and (
                    key is None
                    or pending.target_key is None
                    or pending.target_key == key
                )
            ):
                self.ensure_impl_header(pending)

    def ensure_data_cases(self, decl: DataDecl) -> None:
        if (
            isinstance(decl, ExternStructDecl)
            or self.declarations_resolved
            or decl in self.resolved_data
        ):
            return
        if decl in self.resolving_data:
            raise UserError(
                decl.loc,
                "comptime-cycle",
                f"definition of {decl.name} depends on itself at compile time",
            )
        self.resolving_data.add(decl)
        try:
            scope = type_scope(decl.module, decl.formals)
            match (decl, self.datas[decl]):
                case (StructDecl(), ast.Struct() as node):
                    decl.fields = self._resolve_fields(node.fields, scope, decl.module)
                case (EnumDecl(), ast.Enum() as node):
                    unique_cases = unique_map(
                        ((c.name, c.loc, c) for c in node.cases), "case"
                    )
                    decl.cases = tuple(
                        CaseDecl(
                            c.name,
                            tag,
                            self._resolve_fields(c.fields, scope, decl.module),
                        )
                        for tag, c in enumerate(unique_cases.values())
                    )
                case _:
                    raise InternalError(f"mismatched data declaration {decl}", decl.loc)
            self.resolved_data.add(decl)
        finally:
            self.resolving_data.discard(decl)

    def ensure_trait_methods(self, trait: TraitDecl) -> None:
        if self.declarations_resolved or trait in self.resolved_traits:
            return
        if trait in self.resolving_traits:
            raise UserError(
                trait.loc,
                "comptime-cycle",
                f"trait {trait.name} depends on itself at compile time",
            )
        self.resolving_traits.add(trait)
        try:
            node = self.traits[trait]
            outer = frozenset(f.name for f in trait.formals)
            scope = type_scope(trait.module, trait.formals, trait.self_param)
            for d in node.body:
                method = self._resolve_method(
                    d, trait.module, trait, trait.self_param, scope, outer
                )
                trait.methods[d.name] = method
                self.ast_defs[method] = d
            self.resolved_traits.add(trait)
        finally:
            self.resolving_traits.discard(trait)

    def ensure_impl_method(self, impl: ImplDecl, name: str) -> MethodDecl | None:
        if name in impl.methods:
            return impl.methods[name]
        if not self.declarations_resolved:
            defs = self.pending_impl_methods.get(impl)
            if defs is not None and name in defs:
                d = defs[name]
                key = (impl, name)
                if key in self.resolving_methods:
                    raise UserError(
                        d.loc,
                        "comptime-cycle",
                        f"signature of {name!r} depends on itself at compile time",
                    )
                self.resolving_methods.add(key)
                try:
                    outer = frozenset(f.name for f in impl.formals)
                    scope = type_scope(impl.module, impl.formals, impl.target)
                    method = self._resolve_method(
                        d, impl.module, impl, impl.target, scope, outer
                    )
                    impl.methods[name] = method
                    self.ast_defs[method] = d
                    if impl.trait is not None:
                        self.ensure_trait_methods(impl.trait.decl)
                        self._check_impl_signature(
                            impl, method, impl.trait.decl.methods[name]
                        )
                    return method
                finally:
                    self.resolving_methods.discard(key)
        if impl.trait is not None:
            self.ensure_trait_methods(impl.trait.decl)
            return impl.trait.decl.methods.get(name)
        return None

    def ensure_method_body(self, method: MethodDecl) -> None:
        if method in self.elaborated_bodies:
            return
        ast_def = self.ast_defs.get(method)
        if ast_def is None or ast_def.body is None:
            return
        if method in self.elaborating_bodies:
            raise UserError(
                method.loc,
                "comptime-cycle",
                f"compile-time evaluation of {method.name!r} depends on itself",
            )
        self.elaborating_bodies.add(method)
        try:
            all_formals = (*method.owner.formals, *method.formals)
            types = type_scope(method.module, all_formals, method.self_type)
            ids = count()
            values: dict[str, Expr] = {
                f.name: ValueRef(f, f.type)
                for f in all_formals
                if isinstance(f, ValueParam)
            }
            param_locals: list[int] = []
            if method.self_kind is not None:
                lid = next(ids)
                values["self"] = Local(lid, "self", method.self_param_type)
                param_locals.append(lid)
            for p_name, p_type in method.params:
                lid = next(ids)
                values[p_name] = Local(lid, p_name, p_type)
                param_locals.append(lid)
            body_el = BodyElaborator(
                self, method.module, types, values, ids, in_noa=method.noa
            )
            method.body = body_el.check(ast_def.body, method.result)
            method.param_locals = tuple(param_locals)
            method.escaped = frozenset(body_el.escaped)
            method.addressed = frozenset(body_el.addressed)
            self.elaborated_bodies.add(method)
        finally:
            self.elaborating_bodies.discard(method)

    def _declare_impl(
        self,
        node: ast.Impl,
        module: Module,
    ) -> tuple[ImplDecl, dict[str, ast.Def]]:
        defs = self._check_impl_defs(node.defs, module, bool(node.formals))
        formals = self.make_formals(
            node.formals, module, module.visible, check_bounds=False
        )
        scope = type_scope(module, formals)
        target = self._resolve(node.type, scope, module, check_bounds=False)
        trait = (
            None
            if node.trait is None
            else self._resolve_trait_ref(
                node.trait,
                type_scope(module, formals, target),
                module,
                target,
                check_bounds=False,
            )
        )
        check_orphan_impl(module, target, trait, node.loc)
        if trait is not None:
            members = self.trait_defs[trait.decl]
            for d in defs.values():
                if d.name not in members:
                    raise UserError(
                        d.loc,
                        "not-a-trait-method",
                        f"{d.name} is not a method of {trait.decl.name}",
                    )
                if members[d.name].body is not None:
                    raise UserError(
                        d.loc,
                        "override",
                        f"{d.name} would override {trait.decl.name}::{d.name}",
                    )
            for m_name, member in members.items():
                if member.body is None and m_name not in defs:
                    raise UserError(
                        node.loc,
                        "missing-implementation",
                        f"this impl does not define {m_name}",
                    )
        used = free_params(target) | (
            free_params_trait(trait) if trait is not None else frozenset[GenericParam]()
        )
        for formal, f_node in zip(formals, node.formals, strict=True):
            if formal not in used:
                raise UserError(
                    f_node.loc,
                    "unconstrained-type-parameter",
                    f"{f_node.name} does not appear in the impl's type or trait",
                )
        return ImplDecl(module, node.loc, formals, target, trait), defs

    def resolve_declarations(self) -> None:
        for pending in self.all_pending_impls:
            self.ensure_impl_header(pending)
        # All impl targets and traits now exist, so `implements()` works and bounds can be checked.
        for decl, node in self.datas.items():
            self._check_formal_header_bounds(decl.formals, node.formals)
        for trait, node in self.traits.items():
            self._check_formal_header_bounds(trait.formals, node.formals)
            for sup in trait.supers:
                self._check_trait_bounds(sup, trait.loc)
        for pending in self.all_pending_impls:
            impl = pending.resolved
            assert impl is not None
            self._check_formal_header_bounds(impl.formals, pending.node.formals)
            self._check_type_bounds(impl.target, pending.node.type.loc)
            if impl.trait is not None:
                assert pending.node.trait is not None
                self._check_trait_bounds(impl.trait, pending.node.trait.loc)
        for decl in self.datas:
            self.ensure_data_cases(decl)
        for trait in self.traits:
            self.ensure_trait_methods(trait)
        for pending in self.all_pending_impls:
            impl = pending.resolved
            assert impl is not None
            for d in pending.node.defs:
                self.ensure_impl_method(impl, d.name)
        self.declarations_resolved = True
        registered_inherent: list[ImplDecl] = []
        registered_by_trait: dict[TraitDecl, list[ImplDecl]] = {}
        ordered_impls = (
            *self.prim_impls,
            *(p.resolved for p in self.all_pending_impls if p.resolved is not None),
        )
        for impl in ordered_impls:
            if impl.trait is not None:
                trait_decl = impl.trait.decl
                sup_env: dict[GenericParam, GenericArg] = {
                    trait_decl.self_param: impl.target,
                    **dict(zip(trait_decl.formals, impl.trait.args, strict=True)),
                }
                for sup in trait_decl.supers:
                    req = substitute_trait(sup, sup_env)
                    if not self.implements(impl.target, req):
                        raise UserError(
                            impl.loc,
                            "unsatisfied-bound",
                            f"{describe(impl.target)} implements"
                            f" {describe_trait(impl.trait)}"
                            f" but not {describe_trait(req)}, which it requires",
                        )
                bucket = registered_by_trait.setdefault(trait_decl, [])
            else:
                bucket = registered_inherent
            self._register_impl(impl, bucket)

    def _check_formal_header_bounds(
        self, formals: tuple[GenericParam, ...], nodes: tuple[ast.Formal, ...]
    ) -> None:
        for formal, f_node in zip(formals, nodes, strict=True):
            if isinstance(formal, ValueParam):
                continue
            if formal.default is not None:
                assert f_node.default is not None
                self._check_type_bounds(formal.default, f_node.default.loc)
            for req in formal.bounds:
                self._check_trait_bounds(req, f_node.loc)

    def _resolve_fields(
        self, fields: tuple[ast.Param, ...], scope: Scope, module: Module
    ) -> tuple[FieldDecl, ...]:
        resolved = unique_map(
            ((p.name, p.loc, self.resolve(p.type, scope, module)) for p in fields),
            "field",
        )
        return tuple(FieldDecl(name, ty) for name, ty in resolved.items())

    def _impls_overlap(self, earlier: ImplDecl, later: ImplDecl) -> bool:
        formals = frozenset((*earlier.formals, *later.formals))
        pairs: list[tuple[GenericArg, GenericArg]] = [(earlier.target, later.target)]
        if earlier.trait is not None and later.trait is not None:
            pairs.extend(zip(earlier.trait.args, later.trait.args, strict=True))
        sub = unify_symmetric_many(pairs, formals)
        if sub is None:
            return False
        for formal in (*earlier.formals, *later.formals):
            if isinstance(formal, ValueParam):
                continue
            resolved = sub.get(formal, formal)
            assert is_type(resolved)
            if free_params(resolved) & formals:
                continue
            for req in formal.bounds:
                sub_req = substitute_trait(req, sub)
                if free_params_trait(sub_req) & formals:
                    continue
                if not self.implements(resolved, sub_req):
                    return False
        return True

    def _register_impl(self, later: ImplDecl, bucket: list[ImplDecl]) -> None:
        """Insert `later` into its coherence bucket, rejecting overlaps on entry."""
        for earlier in bucket:
            shared = tuple(
                m for name, m in later.methods.items() if name in earlier.methods
            )
            if later.trait is None and not shared:
                continue
            if not self._impls_overlap(earlier, later):
                continue
            place = earlier.loc.as_link()
            if later.trait is None:
                raise UserError(
                    shared[0].loc,
                    "duplicate-name",
                    f"duplicate method {shared[0].name!r}: the impl at"
                    f" {place} defines it for the same type",
                )
            raise UserError(
                later.loc,
                "overlapping-impls",
                f"this impl of {describe_trait(later.trait)} and the one at {place}"
                " overlap",
            )
        bucket.append(later)

    def _resolve_method(
        self,
        node: ast.Def,
        module: Module,
        owner: ImplDecl | TraitDecl,
        self_type: Type,
        outer_scope: Scope,
        forbidden: frozenset[str],
    ) -> MethodDecl:
        formals = self.make_formals(node.formals, module, outer_scope, forbidden)
        scope: dict[str, Type | Decl | ValueParam] = {
            **outer_scope,
            **{f.name: f for f in formals},
        }
        params_map = unique_map(
            ((p.name, p.loc, self.resolve(p.type, scope, module)) for p in node.params),
            "parameter",
        )
        result = (
            UNIT
            if node.return_type is None
            else self.resolve(node.return_type, scope, module)
        )
        if (
            node.link_name is not None
            and not node.is_intrinsic
            and node.noa
            and returns_extern_struct(result)
        ):
            raise UserError(
                node.loc,
                "noa-violation",
                f"noa extern method {node.name!r} cannot return an extern struct",
            )
        body: MethodBody
        if node.is_intrinsic:
            assert node.link_name is not None
            body = IntrinsicLink(node.link_name)
        elif node.link_name is not None:
            body = ExternLink(node.link_name)
        else:
            body = None
        return MethodDecl(
            name=node.name,
            loc=node.loc,
            module=module,
            owner=owner,
            formals=formals,
            self_kind=node.self_kind,
            self_type=self_type,
            params=tuple(params_map.items()),
            result=result,
            noa=node.noa,
            body=body,
        )

    def _check_impl_signature(
        self,
        impl: ImplDecl,
        written: MethodDecl,
        required: MethodDecl,
    ) -> None:
        assert impl.trait is not None
        trait_decl = impl.trait.decl
        env_trait: dict[GenericParam, GenericArg] = {
            trait_decl.self_param: impl.target,
            **dict(zip(trait_decl.formals, impl.trait.args, strict=True)),
        }
        ok = (
            written.self_kind == required.self_kind
            and (written.noa or not required.noa)
            and len(written.formals) == len(required.formals)
            and len(written.params) == len(required.params)
        )
        if ok:
            env: dict[GenericParam, GenericArg] = {
                **env_trait,
                **dict(zip(required.formals, written.formals, strict=True)),
            }
            req_params = tuple(substitute(ty, env) for _, ty in required.params)
            req_result = substitute(required.result, env)
            ok = (
                all(
                    formal_matches(w, r, env)
                    for w, r in zip(written.formals, required.formals, strict=True)
                )
                and tuple(ty for _, ty in written.params) == req_params
                and written.result == req_result
            )
        if ok:
            return
        self_prefix = (
            () if required.self_kind is None else (SELF_SPELLING[required.self_kind],)
        )
        spelled = ", ".join(
            (
                *self_prefix,
                *(describe(substitute(ty, env_trait)) for _, ty in required.params),
            )
        )
        result = describe(substitute(required.result, env_trait))
        noa_part = " noa" if required.noa else ""
        raise UserError(
            written.loc,
            "signature-mismatch",
            f"{written.name} must take ({spelled}){noa_part} -> {result}"
            f" to implement {describe_trait(impl.trait)}",
        )

    def elaborate_bodies(self) -> None:
        for method in tuple(self.ast_defs):
            self.ensure_method_body(method)

    def resolve_entry(self, entry: str) -> MethodDecl:
        module = self.modules[self.program.entry]
        file = self.program.modules[self.program.entry]
        decl = module.visible.get(entry)
        if (
            not isinstance(decl, StructDecl)
            or decl.module is not module
            or decl.formals
        ):
            raise UserError(
                file.loc, "invalid-entry", "entry point must be a non-generic struct"
            )
        hits = self.lookup_candidates(DataType(decl), "main", decl.loc, module)
        found = hits[0] if len(hits) == 1 else None
        if (
            not isinstance(found, ResolvedCall)
            or found.method.self_kind is not None
            or found.method.formals
            or found.method.params
        ):
            raise UserError(
                decl.loc,
                "invalid-entry",
                "entry main must be static, non-generic, and take no arguments",
            )
        return found.method

    def arc_impl(self) -> ImplDecl:
        arc_mod = self.modules["prelude.arc"]
        arc = arc_mod.visible["Arc"]
        for impl in arc_mod.inherent_impls:
            if isinstance(impl.target, DataType) and impl.target.decl is arc:
                return impl
        raise InternalError("prelude.arc.Arc inherent impl is missing")

    def resolve(self, node: ast.TypeNode, scope: Scope, module: Module) -> Type:
        return self._resolve(node, scope, module, check_bounds=True)

    def resolve_value_arg(
        self,
        node: ast.ExprNode,
        expected: PrimitiveType,
        scope: Scope,
        module: Module,
    ) -> ValueArg:
        if isinstance(node, ast.LiteralExpr) and isinstance(node.value, int):
            if expected.name == "Bool":
                if isinstance(node.value, bool):
                    return ValueConst(node.value, expected)
            elif not isinstance(node.value, bool):
                return ValueConst(
                    check_comptime_int(node.value, expected.name, self.arch, node.loc),
                    expected,
                )
        if isinstance(node, ast.LidExpr) and isinstance(
            param := scope.get(node.name), ValueParam
        ):
            if param.type != expected:
                raise UserError(
                    node.loc,
                    "type-mismatch",
                    f"expected {describe(expected)}, found {describe(param.type)}",
                )
            return param
        values: dict[str, Expr] = {
            name: ValueRef(item, item.type)
            for name, item in scope.items()
            if isinstance(item, ValueParam)
        }
        body_el = BodyElaborator(self, module, scope, values, count(), in_noa=False)
        expr = body_el.check(node, expected)
        val = eval_comptime(self, expr, node.loc)
        assert isinstance(val, int | bool)
        return ValueConst(val, expected)

    def resolve_generic_arg(
        self,
        formal: GenericParam,
        arg: ast.GenericArg,
        scope: Scope,
        module: Module,
        *,
        check_bounds: bool = True,
    ) -> GenericArg:
        if isinstance(formal, ParamType):
            if not isinstance(arg, AST_TYPE_NODES):
                raise UserError(
                    arg.loc,
                    "type-mismatch",
                    f"expected a type argument for {formal.name}",
                )
            return self._resolve(arg, scope, module, check_bounds=check_bounds)
        if isinstance(arg, AST_TYPE_NODES):
            raise UserError(
                arg.loc,
                "type-mismatch",
                f"expected a {describe(formal.type)} value for {formal.name}",
            )
        return self.resolve_value_arg(arg, formal.type, scope, module)

    def _resolve(
        self,
        node: ast.TypeNode,
        scope: Scope,
        module: Module,
        *,
        check_bounds: bool,
    ) -> Type:
        match node:
            case ast.PrimitiveType(name=name):
                return PrimitiveType(name)
            case ast.SpanType(element=element):
                return SpanType(
                    self._resolve(element, scope, module, check_bounds=check_bounds)
                )
            case ast.ArrayType(element=element, length=length):
                elem = self._resolve(element, scope, module, check_bounds=check_bounds)
                val = self.resolve_value_arg(length, USIZE, scope, module)
                if isinstance(val, ValueConst):
                    assert isinstance(val.value, int) and not isinstance(
                        val.value, bool
                    )
                    if not 0 <= val.value < (1 << (vocab.ptr_bits(self.arch) - 1)):
                        raise UserError(
                            node.loc,
                            "array-too-long",
                            f"an array cannot hold {val.value} values",
                        )
                return ArrayType(elem, val)
            case ast.PtrType(kind=kind, target=target):
                return PtrType(
                    kind,
                    self._resolve(target, scope, module, check_bounds=check_bounds),
                )
            case ast.IdType(name=name, arguments=arguments):
                if name not in scope:
                    raise UserError(
                        node.loc, "missing-symbol", f"unknown type {name!r}"
                    )
                found = scope[name]
                return self._apply_type(
                    found,
                    arguments,
                    name,
                    scope,
                    module,
                    node.loc,
                    check_bounds=check_bounds,
                )

    def _apply_type(
        self,
        found: Type | Decl | ValueParam,
        arguments: tuple[ast.GenericArg, ...],
        name: str,
        scope: Scope,
        module: Module,
        loc: Loc,
        *,
        check_bounds: bool,
    ) -> Type:
        match found:
            case StructDecl() | ExternStructDecl() | EnumDecl():
                if len(arguments) != len(found.formals):
                    raise UserError(
                        loc,
                        "type-argument-count",
                        f"{found.name} expects {len(found.formals)} type arguments",
                    )
                args = tuple(
                    self.resolve_generic_arg(
                        f, a, scope, module, check_bounds=check_bounds
                    )
                    for f, a in zip(found.formals, arguments, strict=True)
                )
                if check_bounds:
                    self.check_bounds(found.formals, args, loc)
                return DataType(found, args)
            case TraitDecl():
                raise UserError(loc, "trait-as-type", f"{name} is a trait, not a type")
            case ValueParam():
                raise UserError(
                    loc, "missing-symbol", f"{name} is a value parameter, not a type"
                )
            case _ if arguments:
                raise UserError(
                    loc, "type-argument-count", f"{name} takes no type arguments"
                )
            case _:
                return found

    def resolve_trait_args(
        self,
        trait: TraitDecl,
        arguments: tuple[ast.GenericArg, ...],
        scope: Scope,
        module: Module,
        loc: Loc,
        *,
        check_bounds: bool = True,
    ) -> tuple[GenericArg, ...]:
        if len(arguments) > len(trait.formals):
            raise UserError(
                loc,
                "type-argument-count",
                f"{trait.name} expects at most {len(trait.formals)} type arguments",
            )
        return tuple(
            self.resolve_generic_arg(f, a, scope, module, check_bounds=check_bounds)
            for f, a in zip(trait.formals, arguments, strict=False)
        )

    def _resolve_trait_ref(
        self,
        node: ast.TypeNode,
        scope: Scope,
        module: Module,
        self_type: Type,
        *,
        check_bounds: bool,
    ) -> TraitRef:
        if isinstance(node, ast.IdType) and node.name not in scope:
            raise UserError(node.loc, "missing-symbol", f"unknown trait {node.name!r}")
        found = scope.get(node.name) if isinstance(node, ast.IdType) else None
        if not isinstance(found, TraitDecl):
            raise UserError(node.loc, "not-a-trait", "expected a trait")
        assert isinstance(node, ast.IdType)
        args = self.resolve_trait_args(
            found,
            node.arguments,
            scope,
            module,
            node.loc,
            check_bounds=check_bounds,
        )
        filled = self.fill_defaults(found, args, self_type, node.loc)
        if check_bounds:
            self.check_bounds(
                found.formals, filled, node.loc, found.self_param, self_type
            )
        return TraitRef(found, filled)

    def fill_defaults(
        self,
        decl: TraitDecl,
        args: tuple[GenericArg, ...],
        self_type: Type,
        loc: Loc,
    ) -> tuple[GenericArg, ...]:
        formals = decl.formals
        min_args = sum(
            1 for f in formals if isinstance(f, ValueParam) or f.default is None
        )
        if not min_args <= len(args) <= len(formals):
            if min_args == len(formals):
                msg = f"{decl.name} expects {len(formals)} type arguments"
            else:
                msg = (
                    f"{decl.name} expects between {min_args} and"
                    f" {len(formals)} type arguments"
                )
            raise UserError(loc, "type-argument-count", msg)
        if len(args) == len(formals):
            return args
        env: dict[GenericParam, GenericArg] = {decl.self_param: self_type}
        filled: list[GenericArg] = []
        for i, formal in enumerate(formals):
            if i < len(args):
                val = args[i]
            else:
                assert isinstance(formal, ParamType) and formal.default is not None
                val = substitute(formal.default, env)
            filled.append(val)
            env[formal] = val
        return tuple(filled)

    def _check_type_bounds(self, type_: Type, loc: Loc) -> None:
        def visit(ty: Type) -> Type:
            if isinstance(ty, DataType):
                self.check_bounds(ty.decl.formals, ty.args, loc)
            return ty

        map_types(type_, visit)

    def _check_trait_bounds(self, ref: TraitRef, loc: Loc) -> None:
        for arg in ref.args:
            if is_type(arg):
                self._check_type_bounds(arg, loc)
        if ref.decl.formals:
            self.check_bounds(ref.decl.formals, ref.args, loc)

    def check_bounds(
        self,
        formals: tuple[GenericParam, ...],
        args: tuple[GenericArg, ...],
        loc: Loc,
        self_param: ParamType | None = None,
        self_type: Type | None = None,
        parent_env: Mapping[GenericParam, GenericArg] = {},
    ) -> None:
        env: dict[GenericParam, GenericArg] = {
            **parent_env,
            **dict(zip(formals, args, strict=True)),
        }
        if self_param is not None and self_type is not None:
            env[self_param] = self_type
        for formal, arg in zip(formals, args, strict=True):
            if isinstance(formal, ValueParam):
                continue
            assert is_type(arg)
            for req in formal.bounds:
                sub_req = substitute_trait(req, env)
                if not self.implements(arg, sub_req):
                    raise UserError(
                        loc,
                        "unsatisfied-bound",
                        f"{describe(arg)} does not implement"
                        f" {describe_trait(sub_req)}, which {formal.name} requires",
                    )

    def implements(self, type_: Type, trait: TraitRef) -> bool:
        if isinstance(type_, ParamType) and trait in type_.bounds:
            return True
        self.ensure_trait_impls(trait.decl, type_)
        key = (type_, trait)
        if key in self.proving:
            raise UserError(
                trait.decl.loc,
                "bound-cycle",
                f"whether {describe(type_)} implements {describe_trait(trait)}"
                " depends on itself",
            )
        if len(self.proving) >= IMPL_DEPTH_LIMIT:
            raise UserError(
                trait.decl.loc,
                "bound-cycle",
                f"trait resolution depth limit ({IMPL_DEPTH_LIMIT}) exceeded"
                f" while checking {trait.decl.name}",
            )
        self.proving.add(key)
        try:
            return any(
                match_trait_impl(impl, type_, trait.args, self.implements) is not None
                for impl in self.impls_by_trait.get(trait.decl, ())
            )
        finally:
            self.proving.discard(key)

    def match_impl_partial(
        self,
        impl: ImplDecl,
        receiver: Type,
        trait_args: tuple[GenericArg, ...] = (),
    ) -> Mapping[GenericParam, GenericArg] | None:
        return match_impl_bindings(
            impl, receiver, trait_args, self.implements, complete=False
        )

    def lookup_candidates(
        self,
        receiver: Type,
        name: str,
        loc: Loc,
        module: Module,
        only: TraitDecl | None = None,
        trait_args: tuple[GenericArg, ...] = (),
    ) -> list[LookupHit]:
        resolved = self.declarations_resolved
        tiers: tuple[tuple[bool, Iterable[ImplDecl]], ...]
        if only is not None:
            if not resolved:
                self.ensure_trait_impls(only, receiver)
                self.ensure_trait_methods(only)
            bucket = module.trait_impls.get(only, ())
            tiers = ((True, bucket if resolved else tuple(bucket)),)
        else:
            if not resolved:
                self.ensure_inherent_impls(receiver)
            inherent: Iterable[ImplDecl] = (
                module.inherent_impls if resolved else tuple(module.inherent_impls)
            )
            tiers = ((False, inherent), (True, ()))

        for is_trait, candidates in tiers:
            if is_trait and only is None:
                if not resolved:
                    for decl in dict.fromkeys(module.visible.values()):
                        if isinstance(decl, TraitDecl):
                            self.ensure_trait_impls(decl, receiver)
                            self.ensure_trait_methods(decl)
                    candidates = tuple(
                        impl
                        for bucket in module.trait_impls.values()
                        for impl in bucket
                    )
                else:
                    candidates = (
                        impl
                        for bucket in module.trait_impls.values()
                        for impl in bucket
                    )
            found: list[LookupHit] = []
            for impl in candidates:
                if resolved:
                    method = impl.methods.get(name) or (
                        impl.trait.decl.methods.get(name)
                        if impl.trait is not None
                        else None
                    )
                    if method is None:
                        continue
                    bound = self.match_impl_partial(
                        impl, receiver, trait_args if is_trait else ()
                    )
                    if bound is not None:
                        found.append(ResolvedCall(method, impl, bound))
                else:
                    bound = self.match_impl_partial(
                        impl, receiver, trait_args if is_trait else ()
                    )
                    if bound is None:
                        continue
                    method = self.ensure_impl_method(impl, name)
                    if method is not None:
                        found.append(ResolvedCall(method, impl, bound))
            if is_trait and isinstance(receiver, ParamType):
                promised_list: list[BoundCall] = []
                for bound in receiver.bounds:
                    if only is not None and bound.decl is not only:
                        continue
                    if not resolved:
                        self.ensure_trait_methods(bound.decl)
                    if name in bound.decl.methods and all(
                        a == b for a, b in zip(bound.args, trait_args, strict=False)
                    ):
                        promised_list.append(BoundCall(bound, bound.decl.methods[name]))
                covered = {p.trait for p in promised_list}
                filtered: list[LookupHit] = []
                for hit in found:
                    if (
                        isinstance(hit, ResolvedCall)
                        and hit.impl.trait is not None
                        and all(f in hit.impl_bound for f in hit.impl.formals)
                        and substitute_trait(hit.impl.trait, hit.impl_bound) in covered
                    ):
                        continue
                    filtered.append(hit)
                filtered.extend(promised_list)
                found = filtered
            if len(found) > 1:
                distinct_traits = {hit_trait_decl(h) for h in found}
                if len(distinct_traits) > 1 or None in distinct_traits:
                    places = ", ".join(hit_place(h) for h in found)
                    raise UserError(
                        loc,
                        "ambiguous-method",
                        f"{describe(receiver)}::{name} is ambiguous: {places}",
                    )
            if found:
                return found
        return []

    def text_type(self) -> DataType:
        decl = self.modules["prelude.text"].visible["Text"]
        assert isinstance(decl, StructDecl)
        return DataType(decl)

    def core_trait(self, name: str) -> TraitDecl:
        decl = self.modules["prelude.core"].visible[name]
        assert isinstance(decl, TraitDecl)
        self.ensure_trait_methods(decl)
        return decl

    def partial_eq_trait(self) -> TraitDecl:
        return self.core_trait("PartialEq")


@dataclass(frozen=True)
class ResolvedCall:
    method: MethodDecl
    impl: ImplDecl
    impl_bound: Mapping[GenericParam, GenericArg]


@dataclass(frozen=True)
class BoundCall:
    trait: TraitRef
    method: MethodDecl


type LookupHit = ResolvedCall | BoundCall


def hit_trait_decl(hit: LookupHit) -> TraitDecl | None:
    if isinstance(hit, BoundCall):
        return hit.trait.decl
    return hit.impl.trait.decl if hit.impl.trait is not None else None


def hit_place(hit: LookupHit) -> str:
    return (
        hit.impl.loc.as_link()
        if isinstance(hit, ResolvedCall)
        else hit.trait.decl.loc.as_link()
    )


def add_module_impl(module: Module, impl: ImplDecl) -> None:
    if impl.trait is None:
        module.inherent_impls.append(impl)
    else:
        module.trait_impls.setdefault(impl.trait.decl, []).append(impl)


#
# Method body elaboration (`ast.ExprNode -> tir.Expr`)
#


@dataclass
class LoopFrame:
    label: int
    broke: bool = False


@dataclass(frozen=True)
class BodyElaborator:
    elaborator: Elaborator
    module: Module
    types: Scope
    values: Mapping[str, Expr]
    ids: Iterator[int]
    loop_frame: LoopFrame | None = None
    escaped: set[int] = field(default_factory=set)
    addressed: set[int] = field(default_factory=set)
    in_noa: bool = False

    def check_noa_call(self, method: MethodDecl, loc: Loc) -> None:
        if self.in_noa and not method.noa:
            raise UserError(
                loc,
                "noa-violation",
                f"noa function cannot call allocating method {method.name!r}",
            )

    def require_arc_escapable(
        self,
        operand: Expr,
        loc: Loc,
        *,
        what: str,
        err_id: Literal["invalid-conversion", "receiver-mismatch"],
    ) -> None:
        if is_raw_backed(operand):
            raise UserError(
                loc,
                err_id,
                f"cannot convert a raw pointer place to {what}",
            )
        if self.in_noa and not is_arc_backed(operand):
            raise UserError(
                loc,
                "noa-violation",
                "cannot allocate or escape a value in a noa function",
            )
        if (local_id := place_root_local(operand)) is not None:
            self.escaped.add(local_id)

    def make_addr_of(
        self,
        operand: Expr,
        loc: Loc,
        *,
        err_id: Literal["invalid-conversion", "receiver-mismatch"],
    ) -> AddrOf:
        self.require_arc_escapable(
            operand, loc, what=f"&{describe(operand.type)}", err_id=err_id
        )
        return AddrOf(operand, PtrType("strong", operand.type))

    def make_raw_addr_of(self, target: Expr) -> RawAddrOf:
        if (local_id := place_root_local(target)) is not None:
            self.addressed.add(local_id)
        return RawAddrOf(target, PtrType("raw", target.type))

    def fresh_local(self, name: str, ty: Type) -> Local:
        return Local(next(self.ids), name, ty)

    def resolve(self, node: ast.TypeNode) -> Type:
        return self.elaborator.resolve(node, self.types, self.module)

    def with_values(self, extra: Mapping[str, Expr]) -> BodyElaborator:
        return replace(self, values={**self.values, **extra})

    def lookup_value(self, name: str, loc: Loc) -> Expr:
        if name in self.values:
            return self.values[name]
        raise UserError(loc, "missing-symbol", f"unknown name {name!r}")

    def check(self, node: ast.ExprNode, expected: Type) -> Expr:
        return self.coerce(self.expr(node, expected), expected, node.loc)

    def coerce(self, value: Expr, expected: Type, loc: Loc) -> Expr:
        if value.type == expected:
            return value
        if value.type == NEVER:
            return Seq(value, Unreachable(expected), expected)
        raise UserError(
            loc,
            "type-mismatch",
            f"expected {describe(expected)}, found {describe(value.type)}",
        )

    def expr(self, node: ast.ExprNode, expected: Type | None = None) -> Expr:
        match node:
            case ast.LiteralExpr(value=value):
                return self.literal(value, expected, node.loc)
            case ast.IncludeStrExpr(path=path):
                return self.text_const(
                    load_included_str(node.loc.source, path, node.loc)
                )
            case ast.LidExpr(name=name):
                return self.lookup_value(name, node.loc)
            case ast.VarExpr():
                return self.var(node, expected)
            case ast.MatchExpr():
                return self.match(node, expected)
            case ast.LoopExpr():
                return self.loop(node)
            case ast.JumpExpr():
                return self.jump(node)
            case ast.AssignExpr():
                return self.assign(node)
            case ast.AddrOfExpr(operand=operand):
                inner_expected = (
                    expected.target
                    if isinstance(expected, PtrType) and expected.kind == "strong"
                    else None
                )
                return self.make_addr_of(
                    self.expr(operand, inner_expected),
                    node.loc,
                    err_id="invalid-conversion",
                )
            case ast.DerefExpr(operand=operand):
                op = self.expr(operand)
                if (target := deref_target(op.type)) is not None:
                    return Deref(op, target)
                raise UserError(
                    node.loc,
                    "undefined-operator",
                    f"operator * is not defined for {describe(op.type)}",
                )
            case ast.DotExpr():
                return self.dot(node)
            case ast.IndexExpr():
                return self.index(node, expected)
            case ast.ArrayExpr():
                return self.array(node, expected)
            case ast.StructExpr():
                return self.build_struct(node, expected)
            case ast.EnumExpr():
                return self.build_enum(node, expected)
            case ast.ConversionExpr():
                return self.conversion(node)
            case ast.MethodCallExpr():
                receiver = self.expr(node.receiver)
                return self._lookup_and_call(
                    receiver.type,
                    receiver,
                    node.method,
                    node.type_arguments,
                    node.arguments,
                    expected,
                    node.loc,
                )
            case ast.StaticMethodCallExpr():
                return self.static_call(node, expected)

    def literal(self, value: ast.LiteralValue, expected: Type | None, loc: Loc) -> Expr:
        if value is None:
            return Const(None, UNIT)
        if isinstance(value, bool):
            return Const(value, BOOL)
        if isinstance(value, str):
            return self.text_const(value)
        if isinstance(value, float):
            ty = FLOAT32 if expected == FLOAT32 else FLOAT64
            if not vocab.float_fits(value, ty.name):
                raise UserError(
                    loc,
                    "literal-out-of-range",
                    f"this literal is too large for a {describe(ty)}",
                )
            return Const(value, ty)
        ty = (
            expected
            if isinstance(expected, PrimitiveType) and expected.name in vocab.INTEGERS
            else INT32
        )
        if not vocab.literal_fits(value, ty.name, self.elaborator.arch):
            raise UserError(
                loc, "literal-out-of-range", f"{value} is not a {describe(ty)}"
            )
        return Const(value, ty)

    def text_const(self, value: str) -> Build:
        return Build(
            0,
            ((0, Const(value.encode("utf-8"), BYTES)),),
            self.elaborator.text_type(),
        )

    def var(self, node: ast.VarExpr, expected: Type | None) -> Expr:
        init = (
            self.expr(node.init)
            if node.type is None
            else self.check(node.init, self.resolve(node.type))
        )
        match node.pattern:
            case ast.WildcardPattern():
                rest = self.expr(node.rest, expected)
                return Seq(init, rest, rest.type)
            case ast.BindPattern(name=name):
                local = self.fresh_local(name, init.type)
                rest = self.with_values({name: local}).expr(node.rest, expected)
                return Var(local, init, rest, rest.type)
            case _:
                pat, bindings = self._parse_pattern(node.pattern, init.type)
                locals_ = unique_map(bindings, "binding")
                rest = self.with_values(locals_).expr(node.rest, expected)
                subj = self.fresh_local("var", init.type)
                used: set[int] = set()
                tree = self._compile_matrix(
                    (subj,),
                    (PatRow((pat,), 0, ()),),
                    (rest,),
                    rest.type,
                    used,
                    node.pattern.loc,
                    "refutable-pattern",
                    f"this pattern does not match every {describe(init.type)}",
                )
                return Var(subj, init, tree, rest.type)

    def loop(self, node: ast.LoopExpr) -> Loop:
        frame = LoopFrame(next(self.ids))
        body = replace(self, loop_frame=frame).check(node.body, UNIT)
        return Loop(frame.label, body, UNIT if frame.broke else NEVER)

    def jump(self, node: ast.JumpExpr) -> Jump:
        if self.loop_frame is None:
            raise UserError(
                node.loc, "outside-loop", f"`{node.kind}` is outside any loop"
            )
        if node.kind == "break":
            self.loop_frame.broke = True
        return Jump(self.loop_frame.label, node.kind)

    def assign(self, node: ast.AssignExpr) -> Expr:
        if isinstance(node.target, ast.IndexExpr):
            raw_receiver = self.expr(node.target.receiver)
            derefed = auto_deref(raw_receiver)
            if isinstance(derefed.type, ArrayType | SpanType):
                target: Expr = Index(
                    derefed, self.check(node.target.index, USIZE), derefed.type.element
                )
            else:
                trait = self.elaborator.core_trait("IndexMut")
                return self._lookup_and_call(
                    raw_receiver.type,
                    raw_receiver,
                    "index_mut",
                    (),
                    (node.target.index, node.value),
                    UNIT,
                    node.loc,
                    trait,
                )
        else:
            target = self.expr(node.target)
        if not is_place(target):
            raise UserError(
                node.target.loc,
                "not-assignable",
                "only a local, a field of a place, an element of a place or"
                " span, or a dereference can be set",
            )
        return Set(target, self.check(node.value, target.type))

    def conversion(self, node: ast.ConversionExpr) -> Convert:
        value = self.expr(node.value)
        target = PrimitiveType(node.type.name)
        if not (
            isinstance(value.type, PrimitiveType)
            and vocab.can_convert(value.type.name, target.name)
        ):
            raise UserError(
                node.loc,
                "invalid-conversion",
                f"cannot convert {describe(value.type)} to {describe(target)}",
            )
        return Convert(value, target)

    def array(self, node: ast.ArrayExpr, expected: Type | None) -> Array:
        if isinstance(expected, ArrayType):
            element = expected.element
            elements = tuple(self.check(e, element) for e in node.elements)
        elif node.elements:
            first = self.expr(node.elements[0])
            element = first.type
            rest = tuple(self.check(e, element) for e in node.elements[1:])
            elements = (first, *rest)
        else:
            raise UserError(
                node.loc, "missing-annotation", "annotate the type of an empty array"
            )
        return Array(elements, ArrayType(element, ValueConst(len(elements), USIZE)))

    def build_struct(self, node: ast.StructExpr, expected: Type | None) -> Build:
        decl = self._lookup_type(node.type.name, node.type.loc)
        match decl:
            case StructDecl():
                self.elaborator.ensure_data_cases(decl)
                return self._finish_build(
                    decl,
                    0,
                    decl.fields,
                    node.type.arguments,
                    node.fields,
                    expected,
                    node.loc,
                    "construction must give exactly the declared fields",
                )
            case ExternStructDecl():
                raise UserError(
                    node.loc,
                    "extern-struct-construction",
                    f"extern struct {decl.name} cannot be constructed directly",
                )
            case _:
                raise UserError(
                    node.loc, "not-a-struct", "only a struct can be constructed"
                )

    def build_enum(self, node: ast.EnumExpr, expected: Type | None) -> Build:
        decl = self._lookup_type(node.type.name, node.type.loc)
        if not isinstance(decl, EnumDecl):
            raise UserError(node.loc, "not-an-enum", f"{node.type.name} is not an enum")
        self.elaborator.ensure_data_cases(decl)
        found = decl.case_by_name(node.case)
        if found is None:
            raise UserError(
                node.loc,
                "missing-case",
                f"{node.type.name} has no case {node.case}",
            )
        field_names = ", ".join(f.name for f in found.fields) or "none"
        return self._finish_build(
            decl,
            found.tag,
            found.fields,
            node.type.arguments,
            node.fields,
            expected,
            node.loc,
            f"{node.case} is built from exactly its fields: {field_names}",
        )

    def _finish_build(
        self,
        decl: StructDecl | EnumDecl,
        tag: int,
        case_fields: tuple[FieldDecl, ...],
        type_args: tuple[ast.GenericArg, ...],
        node_fields: tuple[ast.FieldInit, ...],
        expected: Type | None,
        loc: Loc,
        mismatch_msg: str,
    ) -> Build:
        declared = {f.name: f.type for f in case_fields}
        provided = unique_map(((f.name, f.loc, f.value) for f in node_fields), "field")
        if set(provided) != set(declared):
            raise UserError(loc, "field-mismatch", mismatch_msg)
        params = tuple(declared[name] for name in provided)
        _, values, ty = self.instantiate(
            decl.formals,
            params,
            DataType(decl, decl.formals),
            type_args,
            tuple(provided.values()),
            expected,
            loc,
            decl.name,
        )
        assert isinstance(ty, DataType)
        slot_by_name = {f.name: i for i, f in enumerate(case_fields)}
        fields = tuple(
            (slot_by_name[name], val)
            for name, val in zip(provided, values, strict=True)
        )
        return Build(tag, fields, ty)

    def dot(self, node: ast.DotExpr) -> Field:
        receiver = auto_deref(self.expr(node.receiver))
        if isinstance(receiver.type, DataType) and isinstance(
            receiver.type.decl, StructDecl
        ):
            self.elaborator.ensure_data_cases(receiver.type.decl)
            for index, f in enumerate(struct_fields_of(receiver.type)):
                if f.name == node.member:
                    return Field(receiver, 0, index, f.type)
        raise UserError(
            node.loc,
            "missing-field",
            f"{describe(receiver.type)} has no field {node.member!r}",
        )

    def index(self, node: ast.IndexExpr, expected: Type | None) -> Expr:
        raw_receiver = self.expr(node.receiver)
        derefed = auto_deref(raw_receiver)
        if isinstance(derefed.type, ArrayType | SpanType):
            index = self.check(node.index, USIZE)
            return Index(derefed, index, derefed.type.element)
        trait = self.elaborator.core_trait("Index")
        return self._lookup_and_call(
            raw_receiver.type,
            raw_receiver,
            "index",
            (),
            (node.index,),
            expected,
            node.loc,
            trait,
        )

    def static_call(
        self, node: ast.StaticMethodCallExpr, expected: Type | None
    ) -> Expr:
        named = self.types.get(node.receiver.name)
        if isinstance(named, TraitDecl):
            return self.call_through_trait(named, node, expected)
        owner = self.resolve(node.receiver)
        hits = self.elaborator.lookup_candidates(
            owner, node.method, node.loc, self.module
        )
        if not hits:
            raise UserError(
                node.loc,
                "missing-method",
                f"{describe(owner)} has no method {node.method!r}",
            )
        if hits[0].method.self_kind is None:
            return self._select_and_finish(
                hits,
                owner,
                None,
                node.type_arguments,
                node.arguments,
                expected,
                node.loc,
            )
        # UFCS: `Type::method(receiver, args...)`
        if not node.arguments:
            raise UserError(
                node.loc,
                "receiver-mismatch",
                "instance method requires a value receiver",
            )
        recv = self.expr(node.arguments[0], owner)
        adapted = self._adapt_ufcs_receiver(
            hits[0], owner, recv, node.arguments[0].loc, node.loc
        )
        return self._select_and_finish(
            hits,
            owner,
            adapted,
            node.type_arguments,
            node.arguments[1:],
            expected,
            node.loc,
        )

    def call_through_trait(
        self,
        trait: TraitDecl,
        node: ast.StaticMethodCallExpr,
        expected: Type | None,
    ) -> Expr:
        self.elaborator.ensure_trait_methods(trait)
        raw_args = self.elaborator.resolve_trait_args(
            trait, node.receiver.arguments, self.types, self.module, node.receiver.loc
        )
        trait_method = trait.methods.get(node.method)
        if trait_method is None:
            raise UserError(
                node.loc,
                "missing-method",
                f"{trait.name} has no method {node.method!r}",
            )
        if trait_method.self_kind is None:
            raise UserError(
                node.loc,
                "receiver-mismatch",
                f"write Type::{node.method}(...) to call static trait method"
                f" {trait.name}::{node.method}",
            )
        if not node.arguments:
            raise UserError(
                node.loc,
                "receiver-mismatch",
                f"write {trait.name}::{node.method}(value, ...) to call the"
                " trait's method on a value",
            )

        def resolve_args_for(self_ty: Type) -> tuple[GenericArg, ...]:
            if not raw_args:
                return ()
            return self.elaborator.fill_defaults(
                trait, raw_args, self_ty, node.receiver.loc
            )

        # Bidirectional numeric-literal inference when the receiver is a literal
        # and the single argument is not (e.g. `1 + x`, `2.0 * v`, `1 < x`).
        if (
            len(node.arguments) == 2
            and len(trait_method.params) == 1
            and is_numeric_literal_expr(node.arguments[0])
            and not is_numeric_literal_expr(node.arguments[1])
            and not node.type_arguments
        ):
            rhs_hint = self._trait_receiver_hint(
                trait, raw_args, trait_method, expected
            )
            rhs = self.expr(node.arguments[1], rhs_hint)
            if rhs.type != NEVER:
                inferred_recv = self._infer_numeric_trait_receiver(
                    trait,
                    raw_args,
                    trait_method,
                    node.arguments[0],
                    rhs.type,
                    expected,
                    node.receiver.loc,
                )
                if inferred_recv is not None:
                    receiver = self.check(node.arguments[0], inferred_recv)
                    trait_args = resolve_args_for(receiver.type)
                    hits = self.elaborator.lookup_candidates(
                        receiver.type,
                        node.method,
                        node.loc,
                        self.module,
                        trait,
                        trait_args,
                    )
                    if hits:
                        adapted = self._adapt_direct_receiver(
                            hits[0], receiver, node.loc
                        )
                        return self._select_and_finish(
                            hits,
                            receiver.type,
                            adapted,
                            (),
                            node.arguments[1:],
                            expected,
                            node.loc,
                            pre_eval={0: rhs},
                        )
            # `rhs` diverged (`NEVER`) or no numeric impl matched: fall through cleanly.
            self_hint = self._trait_receiver_hint(
                trait, raw_args, trait_method, expected
            )
            receiver = self.expr(node.arguments[0], self_hint)
            trait_args = resolve_args_for(receiver.type)
            resolved = self._resolve_receiver(
                receiver.type, receiver, node.method, node.loc, trait, trait_args
            )
            if resolved is None:
                raise UserError(
                    node.loc,
                    "unsatisfied-bound",
                    f"{describe(receiver.type)} does not implement {trait.name}",
                )
            hits, hit_owner, hit_recv = resolved
            return self._select_and_finish(
                hits,
                hit_owner,
                hit_recv,
                (),
                node.arguments[1:],
                expected,
                node.loc,
                pre_eval={0: rhs},
            )
        self_hint = self._trait_receiver_hint(trait, raw_args, trait_method, expected)
        receiver = self.expr(node.arguments[0], self_hint)
        trait_args = resolve_args_for(receiver.type)
        return self._lookup_and_call(
            receiver.type,
            receiver,
            node.method,
            node.type_arguments,
            node.arguments[1:],
            expected,
            node.loc,
            trait,
            trait_args,
        )

    def _trait_receiver_hint(
        self,
        trait: TraitDecl,
        raw_args: tuple[GenericArg, ...],
        trait_method: MethodDecl,
        expected: Type | None,
    ) -> Type | None:
        if expected is None:
            return None
        if trait_method.result == trait.self_param:
            return expected
        if raw_args:
            min_args = sum(
                1
                for f in trait.formals
                if isinstance(f, ValueParam) or f.default is None
            )
            if not min_args <= len(raw_args) <= len(trait.formals):
                return None
            trait_args = self.elaborator.fill_defaults(
                trait, raw_args, expected, trait.loc
            )
        else:
            trait_args = ()
        self.elaborator.ensure_trait_impls(trait, expected)
        for impl in self.module.trait_impls.get(trait, ()):
            bound = self.elaborator.match_impl_partial(impl, expected, trait_args)
            if bound is None:
                continue
            assert impl.trait is not None
            trait_ref = substitute_trait(impl.trait, bound)
            env: dict[GenericParam, GenericArg] = {
                trait.self_param: expected,
                **dict(zip(trait.formals, trait_ref.args, strict=True)),
            }
            if substitute(trait_method.result, env) == expected:
                return expected
        return None

    def _infer_numeric_trait_receiver(
        self,
        trait: TraitDecl,
        raw_args: tuple[GenericArg, ...],
        trait_method: MethodDecl,
        recv_node: ast.ExprNode,
        rhs_type: Type,
        expected: Type | None,
        args_loc: Loc,
    ) -> Type | None:
        self.elaborator.ensure_trait_impls(trait, numeric_only=True)
        matches: list[tuple[Type, Type]] = []
        for impl in self.module.trait_impls.get(trait, ()):
            if not numeric_literal_matches(recv_node, impl.target):
                continue
            trait_args = (
                self.elaborator.fill_defaults(trait, raw_args, impl.target, args_loc)
                if raw_args
                else ()
            )
            bound = self.elaborator.match_impl_partial(impl, impl.target, trait_args)
            if bound is None:
                continue
            assert impl.trait is not None
            trait_ref = substitute_trait(impl.trait, bound)
            env: dict[GenericParam, GenericArg] = {
                trait.self_param: impl.target,
                **dict(zip(trait.formals, trait_ref.args, strict=True)),
            }
            unbound = frozenset(f for f in impl.formals if f not in bound)
            param_ty = substitute(trait_method.params[0][1], env)
            matched = unify(param_ty, rhs_type, unbound, {})
            if matched is None:
                continue
            res_ty = substitute(substitute(trait_method.result, env), matched)
            matches.append((impl.target, res_ty))
        if len(matches) == 1:
            return matches[0][0]
        if len(matches) > 1 and expected is not None:
            narrowed = [t for t, r in matches if r == expected]
            if len(narrowed) == 1:
                return narrowed[0]
        return None

    def _adapt_ufcs_receiver(
        self,
        hit: LookupHit,
        owner: Type,
        receiver: Expr,
        recv_loc: Loc,
        call_loc: Loc,
    ) -> Expr:
        cur_recv, cur_owner = receiver, receiver.type
        if cur_owner == owner:
            return self._adapt_direct_receiver(hit, cur_recv, call_loc)
        while (inner := deref_target(cur_owner)) is not None:
            assert isinstance(cur_owner, PtrType)
            if inner == owner:
                return self._adapt_deref_receiver(
                    hit, cur_recv, cur_owner, inner, call_loc
                )
            cur_recv = Deref(cur_recv, inner)
            cur_owner = inner
        coerced = self.coerce(receiver, owner, recv_loc)
        return self._adapt_direct_receiver(hit, coerced, call_loc)

    def _lookup_and_call(
        self,
        owner: Type,
        receiver: Expr | None,
        name: str,
        type_args: tuple[ast.GenericArg, ...],
        arguments: tuple[ast.ExprNode, ...],
        expected: Type | None,
        loc: Loc,
        only: TraitDecl | None = None,
        trait_args: tuple[GenericArg, ...] = (),
    ) -> Expr:
        if receiver is not None and only is None and name in ("len", "span"):
            derefed = auto_deref(receiver)
            if isinstance(derefed.type, ArrayType):
                if type_args or arguments:
                    raise UserError(
                        loc,
                        "argument-count",
                        f"{name} takes a receiver and 0 arguments",
                    )
                if name == "len":
                    length = derefed.type.length
                    len_expr: Expr = (
                        Const(length.value, USIZE)
                        if isinstance(length, ValueConst)
                        else ValueRef(length, USIZE)
                    )
                    return Seq(derefed, len_expr, USIZE)
                self.require_arc_escapable(
                    derefed,
                    loc,
                    what=f"[]{describe(derefed.type.element)}",
                    err_id="invalid-conversion",
                )
                return SpanOf(derefed, SpanType(derefed.type.element))
        resolved = self._resolve_receiver(owner, receiver, name, loc, only, trait_args)
        if resolved is None:
            if only is not None and name in only.methods:
                suffix = (
                    f"<{', '.join(describe_arg(a) for a in trait_args)}>"
                    if trait_args
                    else ""
                )
                raise UserError(
                    loc,
                    "unsatisfied-bound",
                    f"{describe(owner)} does not implement {only.name}{suffix}",
                )
            raise UserError(
                loc, "missing-method", f"{describe(owner)} has no method {name!r}"
            )
        hits, hit_owner, hit_recv = resolved
        return self._select_and_finish(
            hits, hit_owner, hit_recv, type_args, arguments, expected, loc
        )

    def _resolve_receiver(
        self,
        owner: Type,
        receiver: Expr | None,
        name: str,
        loc: Loc,
        only: TraitDecl | None,
        trait_args: tuple[GenericArg, ...] = (),
    ) -> tuple[list[LookupHit], Type, Expr | None] | None:
        hits = self.elaborator.lookup_candidates(
            owner, name, loc, self.module, only, trait_args
        )
        if hits:
            if receiver is not None:
                receiver = self._adapt_direct_receiver(hits[0], receiver, loc)
            return hits, owner, receiver
        if receiver is None:
            return None
        cur_recv, cur_owner = receiver, owner
        while (inner := deref_target(cur_owner)) is not None:
            inner_hits = self.elaborator.lookup_candidates(
                inner, name, loc, self.module, only, trait_args
            )
            if inner_hits:
                assert isinstance(cur_owner, PtrType)
                cur_recv = self._adapt_deref_receiver(
                    inner_hits[0], cur_recv, cur_owner, inner, loc
                )
                return inner_hits, inner, cur_recv
            cur_recv = Deref(cur_recv, inner)
            cur_owner = inner
        return None

    def _adapt_direct_receiver(self, hit: LookupHit, receiver: Expr, loc: Loc) -> Expr:
        kind = hit.method.self_kind
        if kind == "raw":
            if not is_place(receiver):
                raise UserError(
                    loc,
                    "not-assignable",
                    f"method {hit.method.name!r} takes `*self`, which requires a place",
                )
            return self.make_raw_addr_of(receiver)
        if kind == "strong":
            return self.make_addr_of(receiver, loc, err_id="receiver-mismatch")
        return receiver

    def _adapt_deref_receiver(
        self,
        hit: LookupHit,
        receiver: Expr,
        ptr_type: PtrType,
        inner: Type,
        loc: Loc,
    ) -> Expr:
        kind = hit.method.self_kind
        if kind == "strong":
            if ptr_type.kind == "raw":
                raise UserError(
                    loc,
                    "receiver-mismatch",
                    f"cannot call `&self` method {hit.method.name!r} through a"
                    f" raw pointer {describe(ptr_type)}; use `*self` instead",
                )
            return receiver
        if kind == "raw":
            if ptr_type.kind == "raw":
                return receiver
            return self.make_raw_addr_of(Deref(receiver, inner))
        return Deref(receiver, inner)

    def _signature_view(
        self, hit: LookupHit, owner: Type
    ) -> tuple[MethodDecl, dict[GenericParam, GenericArg], tuple[GenericParam, ...]]:
        if isinstance(hit, ResolvedCall):
            if hit.impl.trait is not None:
                self.elaborator.ensure_trait_methods(hit.impl.trait.decl)
                unbound = tuple(f for f in hit.impl.formals if f not in hit.impl_bound)
                trait_ref = substitute_trait(hit.impl.trait, hit.impl_bound)
                view = trait_ref.decl.methods[hit.method.name]
                env: dict[GenericParam, GenericArg] = {
                    trait_ref.decl.self_param: owner,
                    **dict(zip(trait_ref.decl.formals, trait_ref.args, strict=True)),
                }
                return view, env, unbound
            return (
                hit.method,
                dict(hit.impl_bound),
                (),
            )
        return (
            hit.method,
            {
                hit.trait.decl.self_param: owner,
                **dict(zip(hit.trait.decl.formals, hit.trait.args, strict=True)),
            },
            (),
        )

    def _select_and_finish(
        self,
        hits: list[LookupHit],
        owner: Type,
        receiver: Expr | None,
        type_args: tuple[ast.GenericArg, ...],
        arguments: tuple[ast.ExprNode, ...],
        expected: Type | None,
        loc: Loc,
        pre_eval: Mapping[int, Expr] = {},
    ) -> Expr:
        if len(hits) == 1:
            return self._finish_call(
                hits[0], owner, receiver, type_args, arguments, expected, loc, pre_eval
            )
        # All hits share the same parameterized trait and method signature shape.
        proto = hits[0].method
        if (proto.self_kind is not None) != (receiver is not None):
            message = (
                "instance method requires a value receiver"
                if proto.self_kind is not None
                else "static method requires a type receiver"
            )
            raise UserError(loc, "receiver-mismatch", message)
        if len(arguments) != len(proto.params):
            raise UserError(
                loc,
                "argument-count",
                f"{proto.name} expects {len(proto.params)} arguments,"
                f" got {len(arguments)}",
            )
        remaining: list[
            tuple[
                LookupHit,
                tuple[Type, ...],
                Type,
                frozenset[GenericParam],
                Mapping[GenericParam, GenericArg],
            ]
        ] = []
        for hit in hits:
            view, env, unbound = self._signature_view(hit, owner)
            params = tuple(substitute(ty, env) for _, ty in view.params)
            result = substitute(view.result, env)
            remaining.append(
                (hit, params, result, frozenset((*unbound, *view.formals)), {})
            )

        evaluated: dict[int, Expr] = dict(pre_eval)
        for i, arg_node in enumerate(arguments):
            if i not in evaluated:
                distinct_params = {item[1][i] for item in remaining}
                if len(distinct_params) == 1:
                    only_param = next(iter(distinct_params))
                    hint = None if free_params(only_param) else only_param
                    evaluated[i] = self.expr(arg_node, hint)
                elif is_numeric_literal_expr(arg_node):
                    remaining = [
                        item
                        for item in remaining
                        if numeric_literal_matches(arg_node, item[1][i])
                        or (isinstance(item[1][i], ParamType) and item[1][i] in item[3])
                    ]
                    if not remaining:
                        break
                    continue
                else:
                    evaluated[i] = self.expr(arg_node)
            val = evaluated[i]
            next_rem: list[
                tuple[
                    LookupHit,
                    tuple[Type, ...],
                    Type,
                    frozenset[GenericParam],
                    Mapping[GenericParam, GenericArg],
                ]
            ] = []
            for hit, params, result, fset, bound in remaining:
                if val.type == NEVER:
                    next_rem.append((hit, params, result, fset, bound))
                elif (nxt := unify(params[i], val.type, fset, bound)) is not None:
                    next_rem.append((hit, params, result, fset, nxt))
            remaining = next_rem
            if not remaining:
                break

        if len(remaining) > 1 and expected is not None:
            by_expected = [
                item
                for item in remaining
                if unify(substitute(item[2], item[4]), expected, item[3], {})
                is not None
            ]
            if by_expected:
                remaining = by_expected

        if len(remaining) == 1:
            return self._finish_call(
                remaining[0][0],
                owner,
                receiver,
                type_args,
                arguments,
                expected,
                loc,
                pre_eval=evaluated,
            )
        if not remaining:
            trait_decl = hit_trait_decl(hits[0])
            trait_name = trait_decl.name if trait_decl is not None else proto.name
            raise UserError(
                loc,
                "unsatisfied-bound",
                f"no impl of {trait_name} for {describe(owner)} matches the"
                " call arguments",
            )
        places = ", ".join(hit_place(item[0]) for item in remaining)
        raise UserError(
            loc,
            "ambiguous-method",
            f"{describe(owner)}::{proto.name} is ambiguous: {places}",
        )

    def _finish_call(
        self,
        hit: LookupHit,
        owner: Type,
        receiver: Expr | None,
        type_args: tuple[ast.GenericArg, ...],
        arguments: tuple[ast.ExprNode, ...],
        expected: Type | None,
        loc: Loc,
        pre_eval: Mapping[int, Expr] = {},
    ) -> Expr:
        method = hit.method
        self.check_noa_call(method, loc)
        if (method.self_kind is not None) != (receiver is not None):
            message = (
                "instance method requires a value receiver"
                if method.self_kind is not None
                else "static method requires a type receiver"
            )
            raise UserError(loc, "receiver-mismatch", message)
        if len(arguments) != len(method.params):
            raise UserError(
                loc,
                "argument-count",
                f"{method.name} expects {len(method.params)} arguments,"
                f" got {len(arguments)}",
            )
        view, env, unbound_impl = self._signature_view(hit, owner)
        params = tuple(substitute(ty, env) for _, ty in view.params)
        result = substitute(view.result, env)
        all_formals = (*unbound_impl, *view.formals)
        parent_env: Mapping[GenericParam, GenericArg] = (
            hit.impl_bound if isinstance(hit, ResolvedCall) else {}
        )
        all_args, checked, res_type = self.instantiate(
            all_formals,
            params,
            result,
            type_args,
            arguments,
            expected,
            loc,
            method.name,
            hidden_prefix=len(unbound_impl),
            pre_eval=pre_eval,
            parent_env=parent_env,
        )
        if unbound_impl:
            assert isinstance(hit, ResolvedCall)
            extra = dict(zip(unbound_impl, all_args[: len(unbound_impl)], strict=True))
            full_bound = {**hit.impl_bound, **extra}
            impl_args = tuple(full_bound[f] for f in hit.impl.formals)
            self.elaborator.check_bounds(hit.impl.formals, impl_args, loc)
            return Call(
                hit.method,
                hit.impl,
                impl_args,
                all_args[len(unbound_impl) :],
                receiver,
                checked,
                res_type,
            )
        return call_hit(hit, owner, all_args, receiver, checked, res_type)

    def _finish_checked_call(
        self,
        hit: LookupHit,
        owner: Type,
        receiver: Expr | None,
        method_args: tuple[GenericArg, ...],
        arguments: tuple[Expr, ...],
        loc: Loc,
    ) -> Expr:
        self.check_noa_call(hit.method, loc)
        view, env, _ = self._signature_view(hit, owner)
        res_type = substitute(view.result, env)
        return call_hit(hit, owner, method_args, receiver, arguments, res_type)

    def instantiate(
        self,
        formals: tuple[GenericParam, ...],
        params: tuple[Type, ...],
        result: Type,
        explicit: tuple[ast.GenericArg, ...],
        args: tuple[ast.ExprNode, ...],
        expected: Type | None,
        loc: Loc,
        what: str,
        *,
        hidden_prefix: int = 0,
        pre_eval: Mapping[int, Expr] = {},
        parent_env: Mapping[GenericParam, GenericArg] = {},
    ) -> tuple[tuple[GenericArg, ...], tuple[Expr, ...], Type]:
        visible_formals = formals[hidden_prefix:]
        if (explicit or not formals) and hidden_prefix == 0:
            if len(explicit) != len(formals):
                raise UserError(
                    loc,
                    "type-argument-count",
                    f"{what} expects {len(formals)} type arguments",
                )
            type_args = tuple(
                self.elaborator.resolve_generic_arg(f, a, self.types, self.module)
                for f, a in zip(formals, explicit, strict=True)
            )
            lowered: tuple[Expr, ...] | None = None
        else:
            formal_set = frozenset(formals)
            bound: Mapping[GenericParam, GenericArg] = {}
            if explicit:
                if len(explicit) != len(visible_formals):
                    raise UserError(
                        loc,
                        "type-argument-count",
                        f"{what} expects {len(visible_formals)} type arguments",
                    )
                bound = dict(
                    zip(
                        visible_formals,
                        (
                            self.elaborator.resolve_generic_arg(
                                f, a, self.types, self.module
                            )
                            for f, a in zip(visible_formals, explicit, strict=True)
                        ),
                        strict=True,
                    )
                )
            if expected is not None:
                bound = (
                    unify(result, expected, formal_set, bound, strict=False) or bound
                )
            inferred: list[Expr] = []
            for i, (param, arg) in enumerate(zip(params, args, strict=True)):
                if i in pre_eval:
                    value = pre_eval[i]
                else:
                    known = free_params(param) & formal_set <= bound.keys()
                    hint = substitute(param, bound) if known else None
                    value = self.expr(arg, hint)
                if value.type != NEVER:
                    bound = (
                        unify(param, value.type, formal_set, bound, strict=False)
                        or bound
                    )
                inferred.append(value)
            bound = self._infer_from_bounds(formals, formal_set, bound)
            missing = tuple(f.name for f in formals if f not in bound)
            if missing:
                raise UserError(
                    loc,
                    "cannot-infer",
                    f"cannot infer {', '.join(missing)}; write the type arguments",
                )
            type_args = tuple(bound[f] for f in formals)
            lowered = tuple(inferred)
        self.elaborator.check_bounds(formals, type_args, loc, parent_env=parent_env)
        env = dict(zip(formals, type_args, strict=True))
        checked = (
            tuple(
                self.coerce(pre_eval[i], substitute(p, env), a.loc)
                if i in pre_eval
                else self.check(a, substitute(p, env))
                for i, (a, p) in enumerate(zip(args, params, strict=True))
            )
            if lowered is None
            else tuple(
                self.coerce(v, substitute(p, env), a.loc)
                for a, v, p in zip(args, lowered, params, strict=True)
            )
        )
        return type_args, checked, substitute(result, env)

    def _infer_from_bounds(
        self,
        formals: tuple[GenericParam, ...],
        formal_set: frozenset[GenericParam],
        bound: Mapping[GenericParam, GenericArg],
    ) -> Mapping[GenericParam, GenericArg]:
        """Infer unbound type parameters from unique trait impls/bounds of bound params."""
        cur = dict(bound)
        changed = True
        while changed:
            changed = False
            for formal in formals:
                if isinstance(formal, ValueParam) or formal not in cur:
                    continue
                actual = cur[formal]
                assert is_type(actual)
                for req in formal.bounds:
                    sub_req = substitute_trait(req, cur)
                    if not (free_params_trait(sub_req) & formal_set):
                        continue
                    candidate_refs: list[TraitRef] = []
                    if isinstance(actual, ParamType):
                        candidate_refs.extend(
                            b for b in actual.bounds if b.decl is sub_req.decl
                        )
                    else:
                        self.elaborator.ensure_trait_impls(sub_req.decl, actual)
                        for impl in self.module.trait_impls.get(sub_req.decl, ()):
                            assert impl.trait is not None
                            impl_bound = self.elaborator.match_impl_partial(
                                impl, actual
                            )
                            if impl_bound is not None and all(
                                f in impl_bound for f in impl.formals
                            ):
                                candidate_refs.append(
                                    substitute_trait(impl.trait, impl_bound)
                                )
                    solutions: list[Mapping[GenericParam, GenericArg]] = []
                    for cand in candidate_refs:
                        sol: Mapping[GenericParam, GenericArg] | None = cur
                        for pat, act in zip(sub_req.args, cand.args, strict=True):
                            assert sol is not None
                            sol = unify_arg(pat, act, formal_set, sol, strict=True)
                            if sol is None:
                                break
                        if sol is not None:
                            solutions.append(sol)
                    if len(solutions) == 1:
                        for k, v in solutions[0].items():
                            if k not in cur:
                                cur[k] = v
                                changed = True
        return cur

    #
    # Pattern compilation directly into a `tir.Expr` decision tree
    #

    def match(self, node: ast.MatchExpr, expected: Type | None) -> Expr:
        subject = self.expr(node.value)
        parsed = tuple(
            self._parse_pattern(arm.pattern, subject.type) for arm in node.arms
        )
        result = expected
        raw_bodies: list[Expr] = []
        for arm, (_, bindings) in zip(node.arms, parsed, strict=True):
            arm_el = self.with_values(unique_map(bindings, "binding"))
            if result is None:
                body = arm_el.expr(arm.body)
                result = None if body.type == NEVER else body.type
            else:
                body = arm_el.check(arm.body, result)
            raw_bodies.append(body)
        final_type = NEVER if result is None else result
        bodies = tuple(
            self.coerce(body, final_type, arm.body.loc)
            for arm, body in zip(node.arms, raw_bodies, strict=True)
        )
        if isinstance(subject, Local):
            subj_local = subject
            wrap = False
        else:
            subj_local = self.fresh_local("match", subject.type)
            wrap = True
        rows = tuple(PatRow((pat,), i, ()) for i, (pat, _) in enumerate(parsed))
        used: set[int] = set()
        tree = self._compile_matrix(
            (subj_local,),
            rows,
            bodies,
            final_type,
            used,
            node.loc,
            "non-exhaustive-match",
            f"this match does not cover every {describe(subject.type)}",
        )
        for index, arm in enumerate(node.arms):
            if index not in used:
                raise UserError(
                    arm.pattern.loc,
                    "unreachable-arm",
                    "this arm never matches: the arms before it take every"
                    " value it would",
                )
        return Var(subj_local, subject, tree, final_type) if wrap else tree

    def _compile_matrix(
        self,
        occ: tuple[Expr, ...],
        rows: tuple[PatRow, ...],
        bodies: tuple[Expr, ...],
        result_type: Type,
        used: set[int],
        loc: Loc,
        missing_id: Literal["non-exhaustive-match", "refutable-pattern"],
        missing_msg: str,
    ) -> Expr:
        """Maranget decision-tree compilation: exhaustiveness & reachability fall out directly."""
        peq = self.elaborator.partial_eq_trait()

        def eq_test(left: Expr, right: Expr) -> Expr:
            hits = self.elaborator.lookup_candidates(
                left.type, "eq", loc, self.module, peq
            )
            if not hits:
                raise UserError(
                    loc,
                    "unsatisfied-bound",
                    f"{describe(left.type)} does not implement PartialEq",
                )
            return self._finish_checked_call(
                hits[0], left.type, left, (), (right,), loc
            )

        def open_fields(
            cur: tuple[PatRow, ...], col: int, occ_c: Expr, tag: int, width: int
        ) -> tuple[PatRow, ...]:
            out: list[PatRow] = []
            for row in cur:
                p = row.pats[col]
                if isinstance(p, PatFields) and p.tag == tag:
                    sub = tuple(p.fields.get(i, PatWild()) for i in range(width))
                    out.append(specialize_row(row, col, occ_c, sub))
                elif pat_irrefutable(p):
                    out.append(specialize_row(row, col, occ_c, (PatWild(),) * width))
            return tuple(out)

        def filter_rows(
            cur: tuple[PatRow, ...],
            col: int,
            occ_c: Expr,
            pred: Callable[[Pat], bool],
        ) -> tuple[PatRow, ...]:
            return tuple(
                specialize_row(row, col, occ_c, ())
                for row in cur
                if pat_irrefutable(row.pats[col]) or pred(row.pats[col])
            )

        def step(cur_occ: tuple[Expr, ...], cur_rows: tuple[PatRow, ...]) -> Expr:
            if not cur_rows:
                raise UserError(loc, missing_id, missing_msg)
            first = cur_rows[0]
            col = next(
                (i for i, p in enumerate(first.pats) if not pat_irrefutable(p)), None
            )
            if col is None:
                extra = tuple(
                    (p.local, e)
                    for p, e in zip(first.pats, cur_occ, strict=True)
                    if isinstance(p, PatBind)
                )
                used.add(first.arm_index)
                leaf = bodies[first.arm_index]
                for local, val in reversed(first.bindings + extra):
                    leaf = Var(local, val, leaf, leaf.type)
                return leaf
            occ_c = cur_occ[col]
            before, after = cur_occ[:col], cur_occ[col + 1 :]
            match occ_c.type:
                case DataType() as ty if isinstance(first.pats[col], PatFields):
                    self.elaborator.ensure_data_cases(ty.decl)
                    branches = [
                        (
                            tag,
                            step(
                                before
                                + tuple(
                                    Field(occ_c, tag, i, f.type)
                                    for i, f in enumerate(fields)
                                )
                                + after,
                                open_fields(cur_rows, col, occ_c, tag, len(fields)),
                            ),
                        )
                        for _, tag, fields in cases_of(ty)
                    ]
                    if len(branches) == 1:
                        return branches[0][1]
                    tag_local = self.fresh_local("tag", INT32)
                    chain = branches[-1][1]
                    for tag, branch in reversed(branches[:-1]):
                        cond = eq_test(tag_local, Const(tag, INT32))
                        chain = If(cond, branch, chain, result_type)
                    return Var(tag_local, Tag(occ_c), chain, result_type)
                case PrimitiveType(name="Bool"):
                    t_rows = filter_rows(
                        cur_rows,
                        col,
                        occ_c,
                        lambda p: isinstance(p, PatLit) and p.value is True,
                    )
                    f_rows = filter_rows(
                        cur_rows,
                        col,
                        occ_c,
                        lambda p: isinstance(p, PatLit) and p.value is False,
                    )
                    return If(
                        occ_c,
                        step(before + after, t_rows),
                        step(before + after, f_rows),
                        result_type,
                    )
                case _:
                    seen_lits: dict[tuple[type, object], PatLit] = {}
                    for row in cur_rows:
                        p = row.pats[col]
                        if isinstance(p, PatLit):
                            seen_lits.setdefault((type(p.value), p.value), p)
                    chain = step(
                        before + after,
                        filter_rows(cur_rows, col, occ_c, lambda _: False),
                    )
                    for (val_type, val), lit in reversed(tuple(seen_lits.items())):
                        lit_rows = filter_rows(
                            cur_rows,
                            col,
                            occ_c,
                            lambda p, vt=val_type, v=val: (
                                isinstance(p, PatLit)
                                and type(p.value) is vt
                                and p.value == v
                            ),
                        )
                        lit_branch = step(before + after, lit_rows)
                        chain = If(
                            eq_test(occ_c, lit.expr), lit_branch, chain, result_type
                        )
                    return chain

        return step(occ, rows)

    def _parse_pattern(
        self, node: ast.PatternNode, subject: Type
    ) -> tuple[Pat, tuple[tuple[str, Loc, Local], ...]]:
        match node:
            case ast.WildcardPattern():
                return PatWild(), ()
            case ast.BindPattern(name=name):
                local = self.fresh_local(name, subject)
                return PatBind(local), ((name, node.loc, local),)
            case ast.LiteralPattern(value=None):
                self.coerce(Const(None, UNIT), subject, node.loc)
                return PatWild(), ()
            case ast.LiteralPattern(value=str() as text):
                expr = self.text_const(text)
                self.coerce(expr, subject, node.loc)
                return PatLit(text.encode("utf-8"), expr), ()
            case ast.LiteralPattern(value=value):
                lit = self.literal(value, subject, node.loc)
                self.coerce(lit, subject, node.loc)
                assert isinstance(lit, Const) and lit.value is not None
                return PatLit(lit.value, lit), ()
            case ast.StructPattern():
                named = self._lookup_type(node.type, node.loc)
                if isinstance(named, ExternStructDecl):
                    raise UserError(
                        node.loc,
                        "pattern-mismatch",
                        f"extern struct {named.name} cannot be destructured",
                    )
                if isinstance(named, StructDecl | EnumDecl):
                    self.elaborator.ensure_data_cases(named)
                if not isinstance(subject, DataType) or subject.decl is not named:
                    raise UserError(
                        node.loc,
                        "pattern-mismatch",
                        f"a {describe(subject)} is never a {node.type}",
                    )
                if not isinstance(subject.decl, StructDecl):
                    raise UserError(
                        node.loc,
                        "pattern-mismatch",
                        f"a {describe(subject)} is not a struct",
                    )
                return self._field_patterns(
                    node.fields,
                    case_fields_of(subject, 0),
                    0,
                    describe(subject),
                )
            case ast.EnumPattern():
                named = self._lookup_type(node.type, node.loc)
                if isinstance(named, ExternStructDecl):
                    raise UserError(
                        node.loc,
                        "pattern-mismatch",
                        f"extern struct {named.name} cannot be destructured",
                    )
                if isinstance(named, StructDecl | EnumDecl):
                    self.elaborator.ensure_data_cases(named)
                if not isinstance(subject, DataType) or subject.decl is not named:
                    raise UserError(
                        node.loc,
                        "pattern-mismatch",
                        f"a {describe(subject)} is never a {node.type}",
                    )
                if not isinstance(subject.decl, EnumDecl):
                    raise UserError(
                        node.loc,
                        "pattern-mismatch",
                        f"a {describe(subject)} is not an enum",
                    )
                found = subject.decl.case_by_name(node.case)
                if found is None:
                    raise UserError(
                        node.loc,
                        "missing-case",
                        f"{describe(subject)} has no case {node.case}",
                    )
                return self._field_patterns(
                    node.fields,
                    case_fields_of(subject, found.tag),
                    found.tag,
                    f"{node.type}::{node.case}",
                )

    def _field_patterns(
        self,
        nodes: tuple[ast.FieldPattern, ...],
        declared: tuple[FieldDecl, ...],
        tag: int,
        owner_name: str,
    ) -> tuple[PatFields, tuple[tuple[str, Loc, Local], ...]]:
        provided = unique_map(((f.name, f.loc, f) for f in nodes), "field")
        index_by_name = {f.name: i for i, f in enumerate(declared)}
        parts: dict[int, Pat] = {}
        bindings: list[tuple[str, Loc, Local]] = []
        for f in provided.values():
            if f.name not in index_by_name:
                raise UserError(
                    f.loc, "missing-field", f"{owner_name} has no field {f.name!r}"
                )
            idx = index_by_name[f.name]
            pat, sub = self._parse_pattern(f.pattern, declared[idx].type)
            parts[idx] = pat
            bindings.extend(sub)
        return PatFields(tag, parts), tuple(bindings)

    def _lookup_type(self, name: str, loc: Loc) -> Type | Decl | ValueParam:
        if name not in self.types:
            raise UserError(loc, "missing-symbol", f"unknown type {name!r}")
        return self.types[name]


#
# Internal pattern matrix structures
#


@dataclass(frozen=True)
class PatWild:
    pass


@dataclass(frozen=True)
class PatBind:
    local: Local


@dataclass(frozen=True)
class PatLit:
    value: bool | int | float | bytes
    expr: Expr


@dataclass(frozen=True)
class PatFields:
    tag: int
    fields: Mapping[int, Pat]


type Pat = PatWild | PatBind | PatLit | PatFields


@dataclass(frozen=True)
class PatRow:
    pats: tuple[Pat, ...]
    arm_index: int
    bindings: tuple[tuple[Local, Expr], ...]


def pat_irrefutable(pat: Pat) -> bool:
    return isinstance(pat, PatWild | PatBind)


def specialize_row(
    row: PatRow, col: int, occ_c: Expr, sub_pats: tuple[Pat, ...]
) -> PatRow:
    p = row.pats[col]
    extra = ((p.local, occ_c),) if isinstance(p, PatBind) else ()
    return PatRow(
        row.pats[:col] + sub_pats + row.pats[col + 1 :],
        row.arm_index,
        row.bindings + extra,
    )


#
# Compile-time scalar evaluation (`tir.Expr -> ComptimeVal`)
#


type ComptimeVal = int | bool | None
type CallKey = tuple[
    MethodDecl,
    tuple[GenericArg, ...],
    tuple[GenericArg, ...],
    tuple[ComptimeVal, ...],
]
type ComptimeFrame = tuple[dict[int, ComptimeVal], Mapping[GenericParam, GenericArg]]
type ResolvedComptimeCall = tuple[
    MethodDecl, ImplDecl, tuple[GenericArg, ...], tuple[GenericArg, ...], Type
]


@dataclass
class KCall:
    target: ResolvedComptimeCall
    arg_exprs: tuple[Expr, ...]
    values: list[ComptimeVal]


type Cont = (
    tuple[Literal["var"], int, Expr]
    | tuple[Literal["seq"], Expr]
    | tuple[Literal["if"], Expr, Expr]
    | tuple[Literal["loop"], int, Expr]
    | tuple[Literal["set"], int]
    | tuple[Literal["convert"], vocab.PrimitiveType]
    | tuple[Literal["return"], ComptimeFrame, CallKey]
    | KCall
)


def eval_comptime(elaborator: Elaborator, root: Expr, loc: Loc) -> ComptimeVal:
    """Iteratively evaluate scalar compile-time `root` with checked integer overflow."""
    frame: ComptimeFrame = ({}, {})
    stack: list[Cont] = []
    active: set[CallKey] = set()
    expr: Expr | None = root
    val: ComptimeVal = None

    def invoke(
        target: ResolvedComptimeCall, args: tuple[ComptimeVal, ...]
    ) -> tuple[ComptimeVal, Expr | None]:
        nonlocal frame
        method, impl, impl_args, method_args, recv_ty = target
        elaborator.ensure_method_body(method)
        match method.body:
            case PrimConst(value=v):
                return v, None
            case PrimUnary(op=op, prim=prim):
                return eval_prim_unary(op, prim, args[0], elaborator.arch, loc), None
            case PrimBinary(op=op, prim=prim):
                return (
                    eval_prim_binary(op, prim, args[0], args[1], elaborator.arch, loc),
                    None,
                )
            case None | ExternLink() | IntrinsicLink():
                raise UserError(
                    loc,
                    "not-comptime",
                    f"method {method.name!r} cannot be evaluated at compile time",
                )
            case body:
                key: CallKey = (method, impl_args, method_args, args)
                if key in active:
                    raise UserError(
                        loc,
                        "comptime-cycle",
                        f"compile-time call to {method.name!r} cycles on itself",
                    )
                active.add(key)
                if method.owner is impl:
                    new_env: dict[GenericParam, GenericArg] = {
                        **dict(zip(impl.formals, impl_args, strict=True)),
                        **dict(zip(method.formals, method_args, strict=True)),
                    }
                else:
                    assert impl.trait is not None
                    impl_env = dict(zip(impl.formals, impl_args, strict=True))
                    trait_ref = substitute_trait(impl.trait, impl_env)
                    new_env = {
                        trait_ref.decl.self_param: recv_ty,
                        **dict(
                            zip(trait_ref.decl.formals, trait_ref.args, strict=True)
                        ),
                        **dict(zip(method.formals, method_args, strict=True)),
                    }
                stack.append(("return", frame, key))
                frame = (dict(zip(method.param_locals, args, strict=True)), new_env)
                return None, body

    while True:
        if expr is not None:
            locals_, env = frame
            match expr:
                case Const(value=v):
                    if isinstance(v, float | bytes):
                        raise UserError(
                            loc,
                            "not-comptime",
                            "compile-time evaluation only supports integers,"
                            " Bool, and Unit",
                        )
                    val, expr = v, None
                case ValueRef(param=param):
                    bound = env.get(param)
                    if not isinstance(bound, ValueConst):
                        raise UserError(
                            loc,
                            "not-comptime",
                            f"cannot use value parameter {param.name!r} in a"
                            " compile-time expression",
                        )
                    val, expr = bound.value, None
                case Local(id=lid):
                    val, expr = locals_[lid], None
                case Var(local=local, init=init, rest=rest):
                    stack.append(("var", local.id, rest))
                    expr = init
                case Seq(first=first, rest=rest):
                    stack.append(("seq", rest))
                    expr = first
                case If(condition=cond, then=then, otherwise=otherwise):
                    stack.append(("if", then, otherwise))
                    expr = cond
                case Loop(label=label, body=body):
                    stack.append(("loop", label, body))
                    expr = body
                case Jump(label=label, kind=kind):
                    while True:
                        top = stack[-1]
                        if (
                            isinstance(top, tuple)
                            and top[0] == "loop"
                            and top[1] == label
                        ):
                            break
                        stack.pop()
                    if kind == "break":
                        stack.pop()
                        val, expr = None, None
                    else:
                        expr = top[2]
                case Set(target=Local(id=lid), value=value):
                    stack.append(("set", lid))
                    expr = value
                case Convert(value=value, type=target):
                    if target.name not in VALUE_PARAM_PRIMS:
                        raise UserError(
                            loc,
                            "not-comptime",
                            "compile-time conversion only supports integer"
                            " types and Bool",
                        )
                    stack.append(("convert", target.name))
                    expr = value
                case Call() | TraitCall():
                    target = resolve_comptime_call(elaborator, expr, env, loc)
                    if not target[0].noa:
                        raise UserError(
                            loc,
                            "not-comptime",
                            "compile-time evaluation cannot call non-noa"
                            f" method {target[0].name!r}",
                        )
                    arg_exprs = (
                        (expr.receiver, *expr.arguments)
                        if expr.receiver is not None
                        else expr.arguments
                    )
                    if arg_exprs:
                        stack.append(KCall(target, arg_exprs, []))
                        expr = arg_exprs[0]
                    else:
                        val, expr = invoke(target, ())
                case Unreachable():
                    raise UserError(
                        loc,
                        "not-comptime",
                        "reached unreachable code in compile-time expression",
                    )
                case _:
                    raise UserError(
                        loc,
                        "not-comptime",
                        "expression cannot be evaluated at compile time",
                    )
        else:
            if not stack:
                return val
            cont = stack.pop()
            if isinstance(cont, KCall):
                cont.values.append(val)
                if len(cont.values) < len(cont.arg_exprs):
                    stack.append(cont)
                    expr = cont.arg_exprs[len(cont.values)]
                else:
                    val, expr = invoke(cont.target, tuple(cont.values))
            else:
                match cont:
                    case ("var", lid, rest):
                        frame[0][lid] = val
                        expr = rest
                    case ("seq", rest):
                        expr = rest
                    case ("if", then, otherwise):
                        assert isinstance(val, bool)
                        expr = then if val else otherwise
                    case ("loop", _, body):
                        stack.append(cont)
                        expr = body
                    case ("set", lid):
                        frame[0][lid] = val
                        val = None
                    case ("convert", target_prim):
                        val = eval_comptime_convert(
                            val, target_prim, elaborator.arch, loc
                        )
                    case ("return", caller, call_key):
                        active.discard(call_key)
                        frame = caller


def resolve_comptime_call(
    elaborator: Elaborator,
    node: Call | TraitCall,
    env: Mapping[GenericParam, GenericArg],
    loc: Loc,
) -> ResolvedComptimeCall:
    method_args = tuple(substitute_arg(a, env) for a in node.method_args)
    if isinstance(node, Call):
        impl = node.impl
        impl_args = tuple(substitute_arg(a, env) for a in node.impl_args)
        impl_env = dict(zip(impl.formals, impl_args, strict=True))
        return (
            node.method,
            impl,
            impl_args,
            method_args,
            substitute(impl.target, impl_env),
        )
    recv_ty = substitute(node.receiver_type, env)
    trait_ref = substitute_trait(node.trait, env)
    if free_params(recv_ty) or free_params_trait(trait_ref):
        raise UserError(
            loc, "not-comptime", "cannot evaluate generic trait call at compile time"
        )
    elaborator.ensure_trait_impls(trait_ref.decl, recv_ty)
    impl, impl_args = resolve_trait_impl(elaborator.impls_by_trait, trait_ref, recv_ty)
    method = elaborator.ensure_impl_method(impl, node.method)
    assert method is not None
    return method, impl, impl_args, method_args, recv_ty


def prim_bits(prim: vocab.PrimitiveType, arch: vocab.Arch) -> int:
    if prim == "USize":
        return vocab.ptr_bits(arch)
    return vocab.WIDTHS.get(prim, 64 if prim in ("Int64", "UInt64") else 32)


def check_comptime_int(
    value: int, prim: vocab.PrimitiveType, arch: vocab.Arch, loc: Loc
) -> int:
    if not vocab.literal_fits(value, prim, arch):
        raise UserError(loc, "literal-out-of-range", f"{value} is not a {prim}")
    return value


def eval_comptime_convert(
    val: ComptimeVal, target: vocab.PrimitiveType, arch: vocab.Arch, loc: Loc
) -> ComptimeVal:
    if not isinstance(val, int):
        raise UserError(
            loc,
            "not-comptime",
            "compile-time conversion only supports integer types and Bool",
        )
    if target == "Bool":
        return bool(val)
    return check_comptime_int(int(val), target, arch, loc)


def eval_prim_unary(
    op: vocab.UnaryOperator,
    prim: vocab.PrimitiveType,
    val: ComptimeVal,
    arch: vocab.Arch,
    loc: Loc,
) -> ComptimeVal:
    if prim not in VALUE_PARAM_PRIMS:
        raise UserError(
            loc, "not-comptime", f"compile-time evaluation does not support {prim}"
        )
    match op:
        case "!":
            assert isinstance(val, bool)
            return not val
        case "-":
            assert isinstance(val, int) and not isinstance(val, bool)
            return check_comptime_int(-val, prim, arch, loc)
        case "~":
            assert isinstance(val, int) and not isinstance(val, bool)
            if prim in vocab.UNSIGNED:
                return (~val) & ((1 << prim_bits(prim, arch)) - 1)
            return ~val


def eval_prim_binary(
    op: vocab.BinaryOperator,
    prim: vocab.PrimitiveType,
    left: ComptimeVal,
    right: ComptimeVal,
    arch: vocab.Arch,
    loc: Loc,
) -> ComptimeVal:
    if prim not in VALUE_PARAM_PRIMS:
        raise UserError(
            loc, "not-comptime", f"compile-time evaluation does not support {prim}"
        )
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    assert (
        isinstance(left, int)
        and not isinstance(left, bool)
        and isinstance(right, int)
        and not isinstance(right, bool)
    )
    match op:
        case "<":
            return left < right
        case "<=":
            return left <= right
        case ">":
            return left > right
        case ">=":
            return left >= right
        case "+":
            return check_comptime_int(left + right, prim, arch, loc)
        case "-":
            return check_comptime_int(left - right, prim, arch, loc)
        case "*":
            return check_comptime_int(left * right, prim, arch, loc)
        case "/" | "%":
            if right == 0:
                raise UserError(
                    loc, "not-comptime", "division by zero in compile-time expression"
                )
            low, _ = vocab.limits(prim, arch)
            if prim in vocab.SIGNED and left == low and right == -1:
                raise UserError(loc, "literal-out-of-range", f"{-left} is not a {prim}")
            quot = abs(left) // abs(right)
            if (left < 0) != (right < 0):
                quot = -quot
            return quot if op == "/" else left - quot * right
        case "&":
            return left & right
        case "|":
            return left | right
        case "^":
            return left ^ right
        case "<<" | ">>":
            bits = prim_bits(prim, arch)
            if not 0 <= right < bits:
                raise UserError(
                    loc,
                    "literal-out-of-range",
                    f"shift count {right} is out of range for {prim}",
                )
            return (
                check_comptime_int(left << right, prim, arch, loc)
                if op == "<<"
                else left >> right
            )


#
# Shared helpers
#


def type_children(
    left: Type, right: Type
) -> tuple[tuple[GenericArg, GenericArg], ...] | None:
    """Pair child arguments of two matching composite types, or return None."""
    match left, right:
        case DataType(decl=d1, args=a1), DataType(decl=d2, args=a2) if d1 is d2 and len(
            a1
        ) == len(a2):
            return tuple(zip(a1, a2, strict=True))
        case ArrayType(element=e1, length=n1), ArrayType(element=e2, length=n2):
            return ((e1, e2), (n1, n2))
        case SpanType(element=e1), SpanType(element=e2):
            return ((e1, e2),)
        case PtrType(kind=k1, target=t1), PtrType(kind=k2, target=t2) if k1 == k2:
            return ((t1, t2),)
        case _:
            return None


def formal_matches(
    written: GenericParam,
    required: GenericParam,
    env: Mapping[GenericParam, GenericArg],
) -> bool:
    if isinstance(written, ValueParam) and isinstance(required, ValueParam):
        return written.type == required.type
    if isinstance(written, ParamType) and isinstance(required, ParamType):
        return frozenset(written.bounds) == frozenset(
            substitute_trait(b, env) for b in required.bounds
        )
    return False


def impl_target_key(node: ast.Impl, module: Module) -> TargetKey:
    match node.type:
        case ast.PrimitiveType(name=name):
            return ("prim", name)
        case ast.IdType(name=name) if isinstance(
            decl := module.visible.get(name),
            StructDecl | ExternStructDecl | EnumDecl,
        ):
            return decl
        case ast.ArrayType():
            return "array"
        case ast.SpanType():
            return "span"
        case ast.PtrType(kind=kind):
            return ("ptr", kind)
        case _:
            return None


def type_key(type_: Type) -> TargetKey:
    match type_:
        case PrimitiveType(name=name):
            return ("prim", name)
        case DataType(decl=decl):
            return decl
        case ArrayType():
            return "array"
        case SpanType():
            return "span"
        case PtrType(kind=kind):
            return ("ptr", kind)
        case ParamType():
            return None


IMPL_DEPTH_LIMIT = 64


def is_local_type(type_: Type, module: Module) -> bool:
    if isinstance(type_, DataType):
        return type_.decl.module is module
    return is_prelude(module.name) and isinstance(
        type_, PrimitiveType | ArrayType | SpanType | PtrType
    )


def check_orphan_impl(
    module: Module, target: Type, trait: TraitRef | None, loc: Loc
) -> None:
    if trait is None:
        if not is_local_type(target, module):
            raise UserError(
                loc,
                "orphan-impl",
                "an impl belongs in the module of its type or of its trait",
            )
        return
    if trait.decl.module is module:
        return
    for arg in (target, *trait.args):
        if is_type(arg):
            if is_local_type(arg, module):
                return
            if free_params(arg):
                break
        elif isinstance(arg, ValueParam):
            break
    raise UserError(
        loc,
        "orphan-impl",
        "an impl belongs in the module of its type or of its trait",
    )


def unify_symmetric_many(
    pairs: Iterable[tuple[GenericArg, GenericArg]],
    formals: frozenset[GenericParam],
) -> dict[GenericParam, GenericArg] | None:
    sub: dict[GenericParam, GenericArg] = {}

    def resolve(arg: GenericArg) -> GenericArg:
        while isinstance(arg, ParamType | ValueParam) and arg in sub:
            arg = sub[arg]
        return arg

    def apply(arg: GenericArg) -> GenericArg:
        while (nxt := substitute_arg(arg, sub)) != arg:
            arg = nxt
        return arg

    def bind(var: GenericParam, target: GenericArg) -> bool:
        target = apply(target)
        if var == target:
            return True
        if isinstance(var, ParamType):
            if not is_type(target) or var in free_params(target):
                return False
        elif is_type(target) or var.type != target.type:
            return False
        sub[var] = target
        return True

    def go(a: GenericArg, b: GenericArg) -> bool:
        a, b = resolve(a), resolve(b)
        if a == b:
            return True
        if isinstance(a, ParamType | ValueParam) and a in formals:
            return bind(a, b)
        if isinstance(b, ParamType | ValueParam) and b in formals:
            return bind(b, a)
        if not (is_type(a) and is_type(b)):
            return False
        children = type_children(a, b)
        if children is None:
            return False
        return all(go(x, y) for x, y in children)

    if not all(go(left, right) for left, right in pairs):
        return None
    return {var: apply(val) for var, val in sub.items()}


def is_numeric_literal_expr(node: ast.ExprNode) -> bool:
    if is_numeric_literal(node):
        return True
    if isinstance(node, ast.StaticMethodCallExpr) and node.arguments:
        return all(is_numeric_literal_expr(a) for a in node.arguments)
    return False


def numeric_literal_matches(node: ast.ExprNode, target: Type) -> bool:
    if not isinstance(target, PrimitiveType):
        return False
    if isinstance(node, ast.LiteralExpr):
        if isinstance(node.value, bool):
            return False
        if isinstance(node.value, int):
            return target.name in vocab.INTEGERS
        if isinstance(node.value, float):
            return target.name in vocab.FLOATS
        return False
    if isinstance(node, ast.StaticMethodCallExpr) and node.arguments:
        return all(numeric_literal_matches(a, target) for a in node.arguments)
    return False


def type_scope(
    module: Module,
    formals: Iterable[GenericParam] = (),
    self_type: Type | None = None,
) -> dict[str, Type | Decl | ValueParam]:
    scope: dict[str, Type | Decl | ValueParam] = {
        **module.visible,
        **{f.name: f for f in formals},
    }
    if self_type is not None:
        scope["Self"] = self_type
    return scope


def deref_target(type_: Type) -> Type | None:
    if isinstance(type_, PtrType) and type_.kind in ("strong", "raw"):
        return type_.target
    return None


def auto_deref(expr: Expr) -> Expr:
    while (target := deref_target(expr.type)) is not None:
        expr = Deref(expr, target)
    return expr


def call_hit(
    hit: ResolvedCall | BoundCall,
    owner: Type,
    method_args: tuple[GenericArg, ...],
    receiver: Expr | None,
    arguments: tuple[Expr, ...],
    res_type: Type,
) -> Call | TraitCall:
    if isinstance(hit, ResolvedCall):
        impl_args = tuple(hit.impl_bound[f] for f in hit.impl.formals)
        return Call(
            hit.method,
            hit.impl,
            impl_args,
            method_args,
            receiver,
            arguments,
            res_type,
        )
    return TraitCall(
        hit.trait, hit.method.name, owner, method_args, receiver, arguments, res_type
    )


def is_prelude(module_name: str) -> bool:
    return module_name == "prelude" or module_name.startswith("prelude.")


def is_stdlib(module_name: str) -> bool:
    return (
        is_prelude(module_name)
        or module_name == "std"
        or module_name.startswith("std.")
    )


def is_numeric_literal(node: ast.ExprNode) -> bool:
    return (
        isinstance(node, ast.LiteralExpr)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    )


def place_root(expr: Expr) -> Expr:
    while True:
        match expr:
            case Field(receiver=r):
                expr = r
            case Index(receiver=r) if not isinstance(r.type, SpanType):
                expr = r
            case _:
                return expr


def is_arc_backed(expr: Expr) -> bool:
    root = place_root(expr)
    return (
        isinstance(root, Deref)
        and isinstance(root.operand.type, PtrType)
        and root.operand.type.kind == "strong"
    ) or (isinstance(root, Index) and isinstance(root.receiver.type, SpanType))


def is_raw_backed(expr: Expr) -> bool:
    root = place_root(expr)
    return (
        isinstance(root, Deref)
        and isinstance(root.operand.type, PtrType)
        and root.operand.type.kind == "raw"
    )


def place_root_local(expr: Expr) -> int | None:
    root = place_root(expr)
    return root.id if isinstance(root, Local) else None


def unique_map[T](items: Iterable[tuple[str, Loc, T]], what: str) -> dict[str, T]:
    result: dict[str, T] = {}
    for name, loc, value in items:
        if name in result:
            raise UserError(loc, "duplicate-name", f"duplicate {what} {name!r}")
        result[name] = value
    return result


def check_type_name(name: str, loc: Loc) -> None:
    if name in vocab.BUILTIN_TYPE_NAMES:
        raise UserError(
            loc, "duplicate-name", f"{name} is a type already; choose another name"
        )


def returns_extern_struct(type_: Type) -> bool:
    return is_extern_struct(type_) or extern_option_inner(type_) is not None


def cfg_matches(cfgs: tuple[ast.CfgPredicate, ...], config: vocab.BuildConfig) -> bool:
    """Validate every predicate in `cfgs` and return whether all match `config`."""
    matched = True
    for pred in cfgs:
        match pred.key:
            case "host":
                if pred.value not in vocab.TARGETS:
                    valid = ", ".join(vocab.TARGETS)
                    raise UserError(
                        pred.loc,
                        "invalid-cfg",
                        f"unknown cfg host {pred.value!r}; expected one of: {valid}",
                    )
                if pred.value != config.host:
                    matched = False
            case "arch":
                if pred.value not in vocab.ARCHES:
                    valid = ", ".join(vocab.ARCHES)
                    raise UserError(
                        pred.loc,
                        "invalid-cfg",
                        f"unknown cfg arch {pred.value!r}; expected one of: {valid}",
                    )
                if pred.value != config.arch:
                    matched = False
            case _:
                raise UserError(
                    pred.loc,
                    "invalid-cfg",
                    f"unknown cfg key {pred.key!r}; expected 'host' or 'arch'",
                )
    return matched


def select_program(program: ast.Program, config: vocab.BuildConfig) -> ast.Program:
    """Validate all `cfg(...)` predicates, filter items/imports, and drop unreachable modules."""
    filtered = {
        name: replace(
            file,
            imports=tuple(imp for imp in file.imports if cfg_matches(imp.cfgs, config)),
            definitions=tuple(
                defn for defn in file.definitions if cfg_matches(defn.cfgs, config)
            ),
        )
        for name, file in program.modules.items()
    }
    reachable: set[str] = {
        program.entry,
        *(
            name
            for name in filtered
            if name == "prelude" or name.startswith("prelude.")
        ),
    }
    queue = list(reachable)
    while queue:
        cur = queue.pop()
        for imp in filtered[cur].imports:
            if imp.module in filtered and imp.module not in reachable:
                reachable.add(imp.module)
                queue.append(imp.module)
    return ast.Program(
        program.entry,
        {name: file for name, file in filtered.items() if name in reachable},
    )


def load_included_str(file: File, path_str: str, loc: Loc) -> str:
    rel = Path(path_str)
    if not path_str or rel.is_absolute():
        raise UserError(
            loc,
            "include-failed",
            f"include_str path must be relative to the source file: {path_str!r}",
        )
    target = file.path.parent / rel
    try:
        return target.read_bytes().decode("utf-8")
    except OSError as error:
        raise UserError(
            loc, "include-failed", f"cannot read {target}: {error.strerror or error}"
        ) from None
    except UnicodeDecodeError as error:
        raise UserError(
            loc, "include-failed", f"{target} is not valid UTF-8: {error.reason}"
        ) from None
