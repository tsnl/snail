"""Typed IR and elaboration (`ast.Program -> tir.Program`).

Every name, type, bound, impl coherence rule, and pattern decision tree is
settled while constructing `tir.Program`. Nothing here knows about Wasm.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from pathlib import Path
from typing import Literal, TypeIs

from . import ast, vocab
from .excepts import InternalError, TypeCheckError, UserError
from .source import Loc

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
    "Binary",
    "Build",
    "Call",
    "CaseDecl",
    "CaseField",
    "Const",
    "Convert",
    "Decl",
    "Deref",
    "EnumDecl",
    "EnumType",
    "Expr",
    "Field",
    "FieldExpr",
    "If",
    "ImplDecl",
    "Index",
    "Jump",
    "Local",
    "Loop",
    "MethodDecl",
    "Module",
    "ParamType",
    "Place",
    "PlaceField",
    "PlaceIndex",
    "PrimitiveType",
    "Program",
    "PtrType",
    "RawAddrOf",
    "RecordType",
    "Seq",
    "Set",
    "SpanIndex",
    "SpanOf",
    "SpanType",
    "StructDecl",
    "StructType",
    "Tag",
    "TraitCall",
    "TraitDecl",
    "Type",
    "Unary",
    "Unit",
    "Unreachable",
    "Var",
    "cases_of",
    "describe",
    "elaborate",
    "extern_option_inner",
    "fields_of",
    "free_params",
    "is_extern_struct",
    "is_place",
    "map_types",
    "match_impl",
    "record_type",
    "resolve_trait_impl",
    "self_param_type",
    "substitute",
    "unify",
]


#
# Public API
#


def elaborate(program: ast.Program, entry: str, arch: vocab.Arch = "wasm32") -> Program:
    """Elaborate `program` into a fully typed, resolved `tir.Program`."""
    el = Elaborator(program, arch)
    el.declare_modules()
    el.resolve_supertraits()
    el.declare_impls()
    el.resolve_declarations()
    el.elaborate_bodies()
    main = el.resolve_entry(entry)
    return Program(main, tuple(el.impls), arch)


@dataclass(frozen=True)
class Program:
    """An elaborated program, ready to lower from its validated `entry` main method."""

    entry: MethodDecl
    impls: tuple[ImplDecl, ...]
    arch: vocab.Arch = "wasm32"


def record_type(fields: Mapping[str, Type]) -> RecordType:
    """Construct a structural record type with fields sorted by name."""
    return RecordType(tuple(Field(name, fields[name]) for name in sorted(fields)))


def map_types(type_: Type, fn: Callable[[Type], Type]) -> Type:
    """Transform `type_` bottom-up, applying `fn` to each node."""
    match type_:
        case PrimitiveType() | ParamType():
            return fn(type_)
        case ArrayType(element=element, length=length):
            return fn(ArrayType(map_types(element, fn), length))
        case SpanType(element=element):
            return fn(SpanType(map_types(element, fn)))
        case RecordType(fields=fields):
            return fn(
                RecordType(tuple(Field(f.name, map_types(f.type, fn)) for f in fields))
            )
        case StructType(decl=decl, args=args) | EnumType(decl=decl, args=args):
            return fn(nominal_type(decl, tuple(map_types(a, fn) for a in args)))
        case PtrType(kind=kind, target=target):
            return fn(PtrType(kind, map_types(target, fn)))


def substitute(type_: Type, env: Mapping[ParamType, Type]) -> Type:
    if not env:
        return type_
    return map_types(
        type_, lambda ty: env[ty] if isinstance(ty, ParamType) and ty in env else ty
    )


def free_params(type_: Type) -> frozenset[ParamType]:
    found: set[ParamType] = set()

    def collect(ty: Type) -> Type:
        if isinstance(ty, ParamType):
            found.add(ty)
        return ty

    map_types(type_, collect)
    return frozenset(found)


def unify(
    pattern: Type,
    actual: Type,
    formals: frozenset[ParamType],
    bound: Mapping[ParamType, Type],
    *,
    strict: bool = True,
) -> Mapping[ParamType, Type] | None:
    """Match `pattern` against `actual`, binding `formals` (strict or best-effort)."""

    def many(
        patterns: tuple[Type, ...],
        actuals: tuple[Type, ...],
        cur: Mapping[ParamType, Type],
    ) -> Mapping[ParamType, Type] | None:
        if len(patterns) != len(actuals):
            return None if strict else cur
        for p, a in zip(patterns, actuals, strict=True):
            nxt = unify(p, a, formals, cur, strict=strict)
            if nxt is None:
                return None
            cur = nxt
        return cur

    if isinstance(pattern, ParamType) and pattern in formals:
        if pattern in bound:
            return bound if (not strict or bound[pattern] == actual) else None
        return {**bound, pattern: actual}
    match pattern, actual:
        case (
            (StructType(decl=d1, args=a1) | EnumType(decl=d1, args=a1)),
            (StructType(decl=d2, args=a2) | EnumType(decl=d2, args=a2)),
        ) if d1 is d2:
            return many(a1, a2, bound)
        case ArrayType(element=e1, length=n1), ArrayType(element=e2, length=n2) if (
            not strict or n1 == n2
        ):
            return unify(e1, e2, formals, bound, strict=strict)
        case SpanType(element=e1), SpanType(element=e2):
            return unify(e1, e2, formals, bound, strict=strict)
        case PtrType(kind=k1, target=t1), PtrType(kind=k2, target=t2) if k1 == k2:
            return unify(t1, t2, formals, bound, strict=strict)
        case RecordType(fields=f1), RecordType(fields=f2):
            if strict:
                if tuple(f.name for f in f1) != tuple(f.name for f in f2):
                    return None
                return many(tuple(f.type for f in f1), tuple(f.type for f in f2), bound)
            by_name = {f.name: f.type for f in f2}
            for f in f1:
                if f.name in by_name:
                    bound = (
                        unify(f.type, by_name[f.name], formals, bound, strict=False)
                        or bound
                    )
            return bound
        case _ if not strict or pattern == actual:
            return bound
        case _:
            return None


def match_impl(
    impl: ImplDecl,
    receiver: Type,
    implements_fn: Callable[[Type, TraitDecl], bool],
) -> tuple[Type, ...] | None:
    formals = frozenset(impl.formals)
    bound = unify(impl.target, receiver, formals, {})
    if bound is None or any(f not in bound for f in impl.formals):
        return None
    for formal in impl.formals:
        if any(not implements_fn(bound[formal], trait) for trait in formal.bounds):
            return None
    return tuple(bound[f] for f in impl.formals)


def resolve_trait_impl(
    impls: tuple[ImplDecl, ...],
    trait: TraitDecl,
    receiver: Type,
) -> tuple[ImplDecl, tuple[Type, ...]]:
    """Find the concrete impl of `trait` for `receiver` during specialization."""

    def implements_concrete(ty: Type, tr: TraitDecl) -> bool:
        if tr.qualified == "prelude.core.Any":
            return True
        return any(
            match_impl(impl, ty, implements_concrete) is not None
            for impl in impls
            if impl.trait is tr
        )

    for impl in impls:
        if impl.trait is not trait:
            continue
        bindings = match_impl(impl, receiver, implements_concrete)
        if bindings is not None:
            return impl, bindings
    raise InternalError(f"missing impl of {trait.qualified} for {describe(receiver)}")


def describe(type_: Type, qualified: bool = False) -> str:
    """Spell a type as source would, or qualified by module for emitted names."""
    match type_:
        case PrimitiveType(name=name):
            return name
        case ArrayType(element=element, length=length):
            return f"[{length}]{describe(element, qualified)}"
        case SpanType(element=element):
            return f"[]{describe(element, qualified)}"
        case RecordType(fields=fields):
            inner = ", ".join(
                f"{f.name}: {describe(f.type, qualified)}" for f in fields
            )
            return "{" + inner + "}"
        case StructType(decl=decl, args=args) | EnumType(decl=decl, args=args):
            name = decl.qualified if qualified else decl.name
            if not args:
                return name
            spelled = ", ".join(map(partial(describe, qualified=qualified), args))
            return f"{name}<{spelled}>"
        case ParamType(name=name):
            return name
        case PtrType(kind=kind, target=target):
            prefix = PTR_PREFIXES[kind]
            return f"{prefix}{describe(target, qualified)}"


def fields_of(type_: Type) -> tuple[Field, ...]:
    match type_:
        case StructType(decl=decl, args=args):
            env = dict(zip(decl.formals, args, strict=True))
            return tuple(
                Field(name, substitute(ty, env)) for name, ty in decl.fields.items()
            )
        case RecordType(fields=fields):
            return fields
        case _:
            return ()


def is_place(expr: Expr) -> TypeIs[Place]:
    return isinstance(expr, Local | Deref | PlaceField | PlaceIndex | SpanIndex)


def self_param_type(self_kind: vocab.SelfKind, receiver: Type) -> Type:
    if self_kind in ("strong", "raw"):
        return PtrType(self_kind, receiver)
    return receiver


def cases_of(type_: EnumType) -> tuple[tuple[str, int, tuple[Field, ...]], ...]:
    env = dict(zip(type_.decl.formals, type_.args, strict=True))
    return tuple(
        (
            case.name,
            case.tag,
            tuple(Field(name, substitute(ty, env)) for name, ty in case.fields.items()),
        )
        for case in type_.decl.cases.values()
    )


#
# Modules, declarations, and types
#


@dataclass(eq=False)
class Module:
    name: str
    visible: dict[str, Decl] = field(default_factory=dict)
    impls: list[ImplDecl] = field(default_factory=list)


@dataclass(eq=False)
class StructDecl:
    name: str
    module: Module
    loc: Loc
    is_extern: bool = False
    formals: tuple[ParamType, ...] = ()
    fields: dict[str, Type] = field(default_factory=dict)

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"


@dataclass(frozen=True)
class CaseDecl:
    name: str
    tag: int
    fields: dict[str, Type]


@dataclass(eq=False)
class EnumDecl:
    name: str
    module: Module
    loc: Loc
    formals: tuple[ParamType, ...] = ()
    cases: dict[str, CaseDecl] = field(default_factory=dict)

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"


@dataclass(eq=False)
class TraitDecl:
    name: str
    module: Module
    loc: Loc
    supers: tuple[TraitDecl, ...] = ()
    self_param: ParamType = field(init=False)
    methods: dict[str, MethodDecl] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.self_param = ParamType("Self", (self,))

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"

    @property
    def required(self) -> tuple[TraitDecl, ...]:
        return (self, *self.supers)


@dataclass(eq=False)
class ImplDecl:
    module: Module
    loc: Loc
    formals: tuple[ParamType, ...]
    target: Type
    trait: TraitDecl | None
    methods: dict[str, MethodDecl] = field(default_factory=dict)


@dataclass(eq=False)
class MethodDecl:
    name: str
    loc: Loc
    module: Module
    owner: ImplDecl | TraitDecl
    formals: tuple[ParamType, ...]
    self_kind: vocab.SelfKind | None
    self_type: Type
    params: tuple[tuple[str, Type], ...]
    result: Type
    noa: bool = False
    is_intrinsic: bool = False
    link_name: str | None = None
    body: Expr | None = None
    escaped: frozenset[int] = frozenset()
    addressed: frozenset[int] = frozenset()

    @property
    def self_param_type(self) -> Type:
        assert self.self_kind is not None
        return self_param_type(self.self_kind, self.self_type)


type Decl = StructDecl | EnumDecl | TraitDecl


@dataclass(frozen=True)
class PrimitiveType:
    name: vocab.PrimitiveType


@dataclass(frozen=True)
class ArrayType:
    element: Type
    length: int


@dataclass(frozen=True)
class SpanType:
    element: Type


@dataclass(frozen=True)
class RecordType:
    fields: tuple[Field, ...]


@dataclass(frozen=True)
class StructType:
    decl: StructDecl
    args: tuple[Type, ...] = ()


@dataclass(frozen=True)
class EnumType:
    decl: EnumDecl
    args: tuple[Type, ...] = ()


@dataclass(frozen=True)
class PtrType:
    kind: vocab.PtrKind
    target: Type


@dataclass(frozen=True, eq=False)
class ParamType:
    """A rigid type parameter; compared by identity across declarations."""

    name: str
    bounds: tuple[TraitDecl, ...]


@dataclass(frozen=True)
class Field:
    name: str
    type: Type


type Type = (
    PrimitiveType
    | ArrayType
    | SpanType
    | RecordType
    | StructType
    | EnumType
    | PtrType
    | ParamType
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
class Local:
    id: int
    name: str
    type: Type


@dataclass(frozen=True)
class Const:
    value: int | float | bool | bytes
    type: PrimitiveType | SpanType


@dataclass(frozen=True)
class Unit:
    type: Type = field(default=UNIT, init=False)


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
class PlaceField:
    receiver: Place
    index: int
    type: Type


@dataclass(frozen=True)
class PlaceIndex:
    receiver: Place
    index: Expr
    type: Type


@dataclass(frozen=True)
class SpanIndex:
    receiver: Expr
    index: Expr
    type: Type


type Place = Local | Deref | PlaceField | PlaceIndex | SpanIndex


@dataclass(frozen=True)
class Set:
    target: Place
    value: Expr
    type: Type = field(default=UNIT, init=False)


@dataclass(frozen=True)
class AddrOf:
    operand: Expr
    type: PtrType


@dataclass(frozen=True)
class SpanOf:
    operand: Expr
    type: SpanType


@dataclass(frozen=True)
class RawAddrOf:
    target: Place
    type: PtrType


@dataclass(frozen=True)
class FieldExpr:
    receiver: Expr
    index: int
    type: Type


@dataclass(frozen=True)
class Tag:
    """Read the discriminant tag of an enum value."""

    subject: Expr
    type: Type = field(default=INT32, init=False)


@dataclass(frozen=True)
class CaseField:
    """Narrow an enum value to `tag` and read its field at `index`."""

    subject: Expr
    tag: int
    index: int
    type: Type


@dataclass(frozen=True)
class Index:
    receiver: Expr
    index: Expr
    type: Type


@dataclass(frozen=True)
class Unary:
    op: vocab.UnaryOperator
    operand: Expr
    type: PrimitiveType


@dataclass(frozen=True)
class Binary:
    op: vocab.BinaryOperator
    left: Expr
    right: Expr
    type: PrimitiveType


@dataclass(frozen=True)
class Convert:
    value: Expr
    type: PrimitiveType


@dataclass(frozen=True)
class Array:
    elements: tuple[Expr, ...]
    type: ArrayType


@dataclass(frozen=True)
class Build:
    """Construct a struct, record, or enum case (`fields` in source eval order)."""

    fields: tuple[tuple[int, Expr], ...]
    tag: int | None
    type: StructType | RecordType | EnumType


@dataclass(frozen=True)
class Call:
    method: MethodDecl
    impl: ImplDecl
    impl_args: tuple[Type, ...]
    method_args: tuple[Type, ...]
    receiver: Expr | None
    arguments: tuple[Expr, ...]
    type: Type


@dataclass(frozen=True)
class TraitCall:
    trait: TraitDecl
    method: str
    receiver_type: Type
    method_args: tuple[Type, ...]
    receiver: Expr | None
    arguments: tuple[Expr, ...]
    type: Type


type Expr = (
    Place
    | Const
    | Unit
    | Var
    | Seq
    | If
    | Loop
    | Jump
    | Unreachable
    | Set
    | AddrOf
    | SpanOf
    | RawAddrOf
    | FieldExpr
    | Tag
    | CaseField
    | Index
    | Unary
    | Binary
    | Convert
    | Array
    | Build
    | Call
    | TraitCall
)


#
# Elaboration (`ast.Program -> tir.Program`)
#


@dataclass
class Elaborator:
    program: ast.Program
    arch: vocab.Arch = "wasm32"
    modules: dict[str, Module] = field(default_factory=dict)
    structs: list[tuple[StructDecl, ast.Struct]] = field(default_factory=list)
    enums: list[tuple[EnumDecl, ast.Enum]] = field(default_factory=list)
    traits: list[tuple[TraitDecl, ast.Trait]] = field(default_factory=list)
    impl_nodes: list[tuple[ImplDecl, ast.Impl]] = field(default_factory=list)
    impl_defs: list[tuple[ImplDecl, tuple[ast.Def, ...]]] = field(default_factory=list)
    impls: list[ImplDecl] = field(default_factory=list)
    derived_eq: list[tuple[ImplDecl, StructDecl | EnumDecl]] = field(
        default_factory=list
    )
    ast_defs: dict[MethodDecl, ast.Def] = field(default_factory=dict)
    proving: set[tuple[Type, TraitDecl]] = field(default_factory=set)

    def declare_modules(self) -> None:
        own: dict[str, dict[str, Decl]] = {}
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
            own[name] = decls
            visible[name] = dict(decls)
            exported[name] = {
                sym: decls[sym]
                for exp in file.exports
                for sym in exp.names
                if sym in decls
            }
        prelude_file = self.program.modules["prelude"]
        prelude_names = tuple(n for e in prelude_file.exports for n in e.names)
        changed = True
        while changed:
            changed = False
            for name, file in self.program.modules.items():
                seen = visible[name]
                imports: list[tuple[str, tuple[str, ...], Loc | None]] = []
                if not is_prelude(name):
                    imports.append(("prelude", prelude_names, None))
                imports.extend((i.module, i.names, i.loc) for i in file.imports)
                for mod_name, names, loc in imports:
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
                                raise TypeCheckError(
                                    seen[sym].loc,
                                    "duplicate-name",
                                    f"{sym} is already named by the {mod_name}",
                                )
                            raise TypeCheckError(
                                loc, "duplicate-name", f"{sym} is already named"
                            )
                        seen[sym] = target
                        changed = True
                for exp in file.exports:
                    for sym in exp.names:
                        if sym in seen and sym not in exported[name]:
                            exported[name][sym] = seen[sym]
                            changed = True
        for name, file in self.program.modules.items():
            imports = []
            if not is_prelude(name):
                imports.append(("prelude", prelude_names, None))
            imports.extend((i.module, i.names, i.loc) for i in file.imports)
            for mod_name, names, loc in imports:
                if mod_name not in exported:
                    raise TypeCheckError(
                        loc or file.loc, "missing-module", f"no module {mod_name}"
                    )
                for sym in names:
                    if sym not in exported[mod_name]:
                        raise TypeCheckError(
                            loc or file.loc,
                            "missing-symbol",
                            f"{mod_name} does not export {sym}",
                        )
            for exp in file.exports:
                for sym in exp.names:
                    if sym not in visible[name]:
                        raise TypeCheckError(
                            exp.loc,
                            "missing-symbol",
                            f"{sym} is not declared in this module",
                        )
            self.modules[name].visible.update(visible[name])

    def _shell(self, node: ast.Struct | ast.Enum | ast.Trait, module: Module) -> Decl:
        check_type_name(node.name, node.loc)
        match node:
            case ast.Struct():
                decl = StructDecl(node.name, module, node.loc, is_extern=node.is_extern)
                self.structs.append((decl, node))
                return decl
            case ast.Enum():
                decl = EnumDecl(node.name, module, node.loc)
                self.enums.append((decl, node))
                return decl
            case ast.Trait():
                decl = TraitDecl(node.name, module, node.loc)
                self.traits.append((decl, node))
                return decl

    def resolve_supertraits(self) -> None:
        direct: dict[TraitDecl, tuple[TraitDecl, ...]] = {}
        for trait, node in self.traits:
            direct[trait] = tuple(
                trait_named(s, trait.module.visible) for s in node.supers
            )
        for trait, _ in self.traits:
            found: dict[TraitDecl, None] = {}
            pending = list(direct[trait])
            while pending:
                sup = pending.pop()
                if sup is not trait and sup not in found:
                    found[sup] = None
                    pending.extend(direct[sup])
            trait.supers = tuple(found)
            trait.self_param = ParamType("Self", trait.required)

    def make_formals(
        self,
        nodes: tuple[ast.Formal, ...],
        module: Module,
        forbidden: frozenset[str] = frozenset(),
    ) -> tuple[ParamType, ...]:
        parsed = unique_map(((f.name, f.loc, f) for f in nodes), "type parameter")
        result: list[ParamType] = []
        for f in parsed.values():
            check_type_name(f.name, f.loc)
            if f.name in module.visible or f.name in forbidden:
                raise TypeCheckError(
                    f.loc,
                    "duplicate-name",
                    f"{f.name} already names a type here; a type parameter"
                    " cannot take its name",
                )
            if not f.bounds:
                raise TypeCheckError(
                    f.loc,
                    "unbounded-type-parameter",
                    f"{f.name} needs a bound; write {f.name}: Any",
                )
            bounds = tuple(
                dict.fromkeys(
                    b
                    for node in f.bounds
                    for b in trait_named(node, module.visible).required
                )
            )
            result.append(ParamType(f.name, bounds))
        return tuple(result)

    def declare_impls(self) -> None:
        for decl, node in self.structs:
            decl.formals = self.make_formals(node.formals, decl.module)
        for decl, node in self.enums:
            decl.formals = self.make_formals(node.formals, decl.module)
        trait_defs = {
            trait: unique_map(((d.name, d.loc, d) for d in node.body), "method")
            for trait, node in self.traits
        }
        groups: dict[Decl, list[ImplDecl]] = {
            d: []
            for d in (
                *(s for s, _ in self.structs),
                *(e for e, _ in self.enums),
                *(tr for tr, _ in self.traits),
            )
        }
        builtin_impls: list[ImplDecl] = []
        for decl, node in (*self.structs, *self.enums):
            if not node.def_list:
                continue
            self._check_impl_defs(node.def_list, decl.module, bool(decl.formals))
            impl = ImplDecl(
                decl.module,
                node.loc,
                decl.formals,
                nominal_type(decl, decl.formals),
                None,
            )
            self.impls.append(impl)
            self.impl_defs.append((impl, node.def_list))
            groups[decl].append(impl)
        for name, file in self.program.modules.items():
            module = self.modules[name]
            for node in file.definitions:
                if not isinstance(node, ast.Impl):
                    continue
                impl = self._declare_impl(node, module, trait_defs)
                self.impls.append(impl)
                self.impl_nodes.append((impl, node))
                self.impl_defs.append((impl, node.def_list))
                if impl.trait is not None:
                    groups[impl.trait].append(impl)
                elif isinstance(node.type, ast.IdType):
                    groups[module.visible[node.type.name]].append(impl)
                else:
                    builtin_impls.append(impl)
        for decl, node in (*self.structs, *self.enums):
            if isinstance(decl, StructDecl) and decl.is_extern and node.derives:
                raise TypeCheckError(
                    node.derives[0].loc,
                    "not-derivable",
                    f"extern struct {decl.name} cannot derive traits",
                )
            for trait_node in node.derives:
                if trait_node.name not in ("PartialEq", "Eq"):
                    raise TypeCheckError(
                        trait_node.loc,
                        "not-derivable",
                        f"{trait_node.name} cannot be derived",
                    )
                trait = trait_named(trait_node, decl.module.visible)
                formals = tuple(
                    ParamType(
                        f.name, tuple(dict.fromkeys((*f.bounds, *trait.required)))
                    )
                    for f in decl.formals
                )
                target = nominal_type(decl, formals)
                impl = ImplDecl(decl.module, trait_node.loc, formals, target, trait)
                self.impls.append(impl)
                groups[trait].append(impl)
                if trait_node.name == "PartialEq":
                    self.derived_eq.append((impl, decl))
        for module in self.modules.values():
            module.impls.extend(builtin_impls)
            for decl in dict.fromkeys(module.visible.values()):
                module.impls.extend(groups[decl])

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
                    raise TypeCheckError(
                        d.loc,
                        "intrinsic-outside-stdlib",
                        "intrinsic def is only allowed in the standard library",
                    )
            elif d.link_name is not None and (d.formals or has_owner_formals):
                raise TypeCheckError(
                    d.loc,
                    "extern-signature",
                    "an extern def takes no type parameters, and neither does its impl",
                )
        return defs

    def _declare_impl(
        self,
        node: ast.Impl,
        module: Module,
        trait_defs: Mapping[TraitDecl, Mapping[str, ast.Def]],
    ) -> ImplDecl:
        defs = self._check_impl_defs(node.def_list, module, bool(node.formals))
        formals = self.make_formals(node.formals, module)
        trait = None if node.trait is None else trait_named(node.trait, module.visible)
        head = (
            module.visible.get(node.type.name)
            if isinstance(node.type, ast.IdType)
            else None
        )
        is_builtin_type = isinstance(
            node.type, ast.ArrayType | ast.PtrType | ast.PrimitiveType
        )
        if trait is None:
            if not (is_prelude(module.name) and is_builtin_type):
                if isinstance(head, StructDecl | EnumDecl) and head.module is module:
                    raise TypeCheckError(
                        node.loc,
                        "missing-trait",
                        "impl requires a trait; put inherent methods directly under"
                        " the struct or enum",
                    )
                raise TypeCheckError(
                    node.loc,
                    "orphan-impl",
                    "an impl belongs in the module of its type or of its trait",
                )
        else:
            is_prelude_builtin = is_prelude(module.name) and is_builtin_type
            if not (
                (isinstance(head, StructDecl | EnumDecl) and head.module is module)
                or trait.module is module
                or is_prelude_builtin
            ):
                raise TypeCheckError(
                    node.loc,
                    "orphan-impl",
                    "an impl belongs in the module of its type or of its trait",
                )
        if trait is not None:
            members = trait_defs[trait]
            for d in defs.values():
                if d.name not in members:
                    raise TypeCheckError(
                        d.loc,
                        "not-a-trait-method",
                        f"{d.name} is not a method of {trait.name}",
                    )
                if members[d.name].body is not None:
                    raise TypeCheckError(
                        d.loc,
                        "override",
                        f"{d.name} would override {trait.name}::{d.name}",
                    )
            for m_name, member in members.items():
                if member.body is None and m_name not in defs:
                    raise TypeCheckError(
                        node.loc,
                        "missing-implementation",
                        f"this impl does not define {m_name}",
                    )
        scope = type_scope(module, formals)
        target = self._resolve(node.type, scope, check_bounds=False)
        used = free_params(target)
        for formal, f_node in zip(formals, node.formals, strict=True):
            if formal not in used:
                raise TypeCheckError(
                    f_node.loc,
                    "unconstrained-type-parameter",
                    f"{f_node.name} does not appear in the impl's type",
                )
        return ImplDecl(module, node.loc, formals, target, trait)

    def resolve_declarations(self) -> None:
        # All impl targets now exist, so `implements()` works and bounds can be checked.
        for impl, node in self.impl_nodes:
            self._check_type_bounds(impl.target, node.type.loc)
        for decl, node in self.structs:
            decl.fields = self._resolve_fields(
                node.field_list, type_scope(decl.module, decl.formals)
            )
        for decl, node in self.enums:
            scope = type_scope(decl.module, decl.formals)
            cases = unique_map(((c.name, c.loc, c) for c in node.cases), "case")
            decl.cases = {
                c.name: CaseDecl(c.name, tag, self._resolve_fields(c.fields, scope))
                for tag, c in enumerate(cases.values())
            }
        for trait, node in self.traits:
            scope = type_scope(trait.module, self_type=trait.self_param)
            for d in node.body:
                method = self._resolve_method(
                    d, trait.module, trait, trait.self_param, scope, frozenset()
                )
                trait.methods[d.name] = method
                self.ast_defs[method] = d
        for impl, def_list in self.impl_defs:
            outer = frozenset(f.name for f in impl.formals)
            scope = type_scope(impl.module, impl.formals, impl.target)
            for d in def_list:
                method = self._resolve_method(
                    d, impl.module, impl, impl.target, scope, outer
                )
                impl.methods[d.name] = method
                self.ast_defs[method] = d
                if impl.trait is not None:
                    self._check_impl_signature(impl, method, impl.trait.methods[d.name])
        for impl, _ in self.derived_eq:
            impl.methods["eq"] = MethodDecl(
                name="eq",
                loc=impl.loc,
                module=impl.module,
                owner=impl,
                formals=(),
                self_kind="value",
                self_type=impl.target,
                params=(("other", impl.target),),
                result=BOOL,
            )
        registered: list[ImplDecl] = []
        for impl in self.impls:
            if impl.trait is not None:
                for sup in impl.trait.supers:
                    if not self.implements(impl.target, sup):
                        raise TypeCheckError(
                            impl.loc,
                            "unsatisfied-bound",
                            f"{describe(impl.target)} implements {impl.trait.name}"
                            f" but not {sup.name}, which it requires",
                        )
            self._register_impl(impl, registered)

    def _resolve_fields(
        self, fields: tuple[ast.Field, ...], scope: Mapping[str, Type | Decl]
    ) -> dict[str, Type]:
        return unique_map(
            (
                (f.declaration.name, f.loc, self.resolve(f.declaration.type, scope))
                for f in fields
            ),
            "field",
        )

    def _impls_overlap(self, earlier: ImplDecl, later: ImplDecl) -> bool:
        formals = frozenset((*earlier.formals, *later.formals))
        sub = unify_symmetric(earlier.target, later.target, formals)
        if sub is None:
            return False
        for formal in (*earlier.formals, *later.formals):
            resolved = sub.get(formal, formal)
            if free_params(resolved) & formals:
                continue
            if any(not self.implements(resolved, trait) for trait in formal.bounds):
                return False
        return True

    def _register_impl(self, later: ImplDecl, registered: list[ImplDecl]) -> None:
        """Insert `later` into the coherent impl table, rejecting overlaps on entry."""
        for earlier in registered:
            if earlier.trait is not later.trait:
                continue
            shared = tuple(
                m for name, m in later.methods.items() if name in earlier.methods
            )
            if later.trait is None and not shared:
                continue
            if not self._impls_overlap(earlier, later):
                continue
            place = earlier.loc.as_link()
            if later.trait is None:
                raise TypeCheckError(
                    shared[0].loc,
                    "duplicate-name",
                    f"duplicate method {shared[0].name!r}: the impl at"
                    f" {place} defines it for the same type",
                )
            raise TypeCheckError(
                later.loc,
                "overlapping-impls",
                f"this impl of {later.trait.name} and the one at {place}"
                " are for the same type",
            )
        registered.append(later)

    def _resolve_method(
        self,
        node: ast.Def,
        module: Module,
        owner: ImplDecl | TraitDecl,
        self_type: Type,
        outer_scope: Mapping[str, Type | Decl],
        forbidden: frozenset[str],
    ) -> MethodDecl:
        formals = self.make_formals(node.formals, module, forbidden)
        scope = {**outer_scope, **{f.name: f for f in formals}}
        params_map = unique_map(
            ((p.name, p.loc, self.resolve(p.type, scope)) for p in node.params),
            "parameter",
        )
        result = (
            UNIT if node.return_type is None else self.resolve(node.return_type, scope)
        )
        if (
            node.link_name is not None
            and not node.is_intrinsic
            and node.noa
            and returns_extern_struct(result)
        ):
            raise TypeCheckError(
                node.loc,
                "noa-violation",
                f"noa extern method {node.name!r} cannot return an extern struct",
            )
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
            is_intrinsic=node.is_intrinsic,
            link_name=node.link_name,
        )

    def _check_impl_signature(
        self,
        impl: ImplDecl,
        written: MethodDecl,
        required: MethodDecl,
    ) -> None:
        assert impl.trait is not None
        ok = (
            written.self_kind == required.self_kind
            and (written.noa or not required.noa)
            and len(written.formals) == len(required.formals)
            and len(written.params) == len(required.params)
            and all(
                frozenset(w.bounds) == frozenset(r.bounds)
                for w, r in zip(written.formals, required.formals, strict=True)
            )
        )
        if ok:
            env: dict[ParamType, Type] = {
                impl.trait.self_param: impl.target,
                **dict(zip(required.formals, written.formals, strict=True)),
            }
            req_params = tuple(substitute(ty, env) for _, ty in required.params)
            req_result = substitute(required.result, env)
            ok = (
                tuple(ty for _, ty in written.params) == req_params
                and written.result == req_result
            )
        if ok:
            return
        env_display: dict[ParamType, Type] = {impl.trait.self_param: impl.target}
        self_prefix = (
            () if required.self_kind is None else (SELF_SPELLING[required.self_kind],)
        )
        spelled = ", ".join(
            (
                *self_prefix,
                *(describe(substitute(ty, env_display)) for _, ty in required.params),
            )
        )
        result = describe(substitute(required.result, env_display))
        noa_part = " noa" if required.noa else ""
        raise TypeCheckError(
            written.loc,
            "signature-mismatch",
            f"{written.name} must take ({spelled}){noa_part} -> {result}"
            f" to implement {impl.trait.name}",
        )

    def elaborate_bodies(self) -> None:
        for method, ast_def in self.ast_defs.items():
            if ast_def.body is None:
                continue
            owner = method.owner
            outer_formals = owner.formals if isinstance(owner, ImplDecl) else ()
            types = type_scope(
                method.module, (*outer_formals, *method.formals), method.self_type
            )
            ids = count()
            values: dict[str, Expr] = {}
            if method.self_kind is not None:
                values["self"] = Local(next(ids), "self", method.self_param_type)
            for p_name, p_type in method.params:
                values[p_name] = Local(next(ids), p_name, p_type)
            body_el = BodyElaborator(
                self, method.module, types, values, ids, in_noa=method.noa
            )
            method.body = body_el.check(ast_def.body, method.result)
            method.escaped = frozenset(body_el.escaped)
            method.addressed = frozenset(body_el.addressed)
        for impl, decl in self.derived_eq:
            self._elaborate_derived_eq(impl, decl)

    def _elaborate_derived_eq(
        self, impl: ImplDecl, decl: StructDecl | EnumDecl
    ) -> None:
        ids = count()
        self_local = Local(next(ids), "self", impl.target)
        other_local = Local(next(ids), "other", impl.target)
        body_el = BodyElaborator(self, impl.module, impl.module.visible, {}, ids)

        def eq_all(pairs: Iterable[tuple[Expr, Expr]]) -> Expr:
            tests = [
                body_el.equality("==", left, right, impl.loc) for left, right in pairs
            ]
            if not tests:
                return Const(True, BOOL)
            expr = tests[-1]
            for test in reversed(tests[:-1]):
                expr = If(test, expr, Const(False, BOOL), BOOL)
            return expr

        if isinstance(decl, StructDecl):
            fields = fields_of(impl.target)
            body = eq_all(
                (PlaceField(self_local, i, f.type), PlaceField(other_local, i, f.type))
                for i, f in enumerate(fields)
            )
        else:
            assert isinstance(impl.target, EnumType)
            cases = cases_of(impl.target)
            case_exprs = [
                (
                    tag,
                    eq_all(
                        (
                            CaseField(self_local, tag, i, f.type),
                            CaseField(other_local, tag, i, f.type),
                        )
                        for i, f in enumerate(fields)
                    ),
                )
                for _, tag, fields in cases
            ]
            if len(case_exprs) == 1:
                body = case_exprs[0][1]
            else:
                tag_local = body_el.fresh_local("tag", INT32)
                chain = tag_switch(tag_local, case_exprs, BOOL)
                same_tag = Binary("==", tag_local, Tag(other_local), BOOL)
                body = Var(
                    tag_local,
                    Tag(self_local),
                    If(same_tag, chain, Const(False, BOOL), BOOL),
                    BOOL,
                )
        impl.methods["eq"].body = body
        impl.methods["eq"].escaped = frozenset(body_el.escaped)
        impl.methods["eq"].addressed = frozenset(body_el.addressed)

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
        found = self.lookup(StructType(decl), "main", decl.loc, module)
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

    def resolve(self, node: ast.TypeNode, scope: Mapping[str, Type | Decl]) -> Type:
        return self._resolve(node, scope, check_bounds=True)

    def _resolve(
        self,
        node: ast.TypeNode,
        scope: Mapping[str, Type | Decl],
        *,
        check_bounds: bool,
    ) -> Type:
        match node:
            case ast.PrimitiveType(name=name):
                return PrimitiveType(name)
            case ast.ArrayType(element=element, length=length):
                elem = self._resolve(element, scope, check_bounds=check_bounds)
                if length is None:
                    return SpanType(elem)
                if not 0 <= length.value < 2**31:
                    raise TypeCheckError(
                        node.loc,
                        "array-too-long",
                        f"an array cannot hold {length.value} values",
                    )
                return ArrayType(elem, length.value)
            case ast.RecordType(fields=fields):
                resolved = unique_map(
                    (
                        (
                            p.name,
                            p.loc,
                            self._resolve(p.type, scope, check_bounds=check_bounds),
                        )
                        for p in fields
                    ),
                    "field",
                )
                return record_type(resolved)
            case ast.PtrType(kind=kind, target=target):
                return PtrType(
                    kind, self._resolve(target, scope, check_bounds=check_bounds)
                )
            case ast.IdType(name=name, arguments=arguments):
                if name not in scope:
                    raise TypeCheckError(
                        node.loc, "missing-symbol", f"unknown type {name!r}"
                    )
                found = scope[name]
                args = tuple(
                    self._resolve(a, scope, check_bounds=check_bounds)
                    for a in arguments
                )
                return self._apply_type(
                    found, args, name, node.loc, check_bounds=check_bounds
                )

    def _apply_type(
        self,
        found: Type | Decl,
        args: tuple[Type, ...],
        name: str,
        loc: Loc,
        *,
        check_bounds: bool,
    ) -> Type:
        match found:
            case StructDecl() | EnumDecl():
                if len(args) != len(found.formals):
                    raise TypeCheckError(
                        loc,
                        "type-argument-count",
                        f"{name} expects {len(found.formals)} type arguments",
                    )
                if check_bounds:
                    self.check_bounds(found.formals, args, loc)
                return nominal_type(found, args)
            case TraitDecl():
                raise TypeCheckError(
                    loc, "trait-as-type", f"{name} is a trait, not a type"
                )
            case _ if args:
                raise TypeCheckError(
                    loc, "type-argument-count", f"{name} takes no type arguments"
                )
            case _:
                return found

    def _check_type_bounds(self, type_: Type, loc: Loc) -> None:
        def visit(ty: Type) -> Type:
            if isinstance(ty, StructType | EnumType):
                self.check_bounds(ty.decl.formals, ty.args, loc)
            return ty

        map_types(type_, visit)

    def check_bounds(
        self, formals: tuple[ParamType, ...], args: tuple[Type, ...], loc: Loc
    ) -> None:
        for formal, arg in zip(formals, args, strict=True):
            for trait in formal.bounds:
                if not self.implements(arg, trait):
                    raise TypeCheckError(
                        loc,
                        "unsatisfied-bound",
                        f"{describe(arg)} does not implement {trait.name},"
                        f" which {formal.name} requires",
                    )

    def implements(self, type_: Type, trait: TraitDecl) -> bool:
        if trait.qualified == "prelude.core.Any" or (
            isinstance(type_, ParamType) and trait in type_.bounds
        ):
            return True
        key = (type_, trait)
        if key in self.proving:
            raise TypeCheckError(
                trait.loc,
                "bound-cycle",
                f"whether {describe(type_)} implements {trait.name} depends on itself",
            )
        self.proving.add(key)
        try:
            return any(
                self.match_impl(impl, type_) is not None
                for impl in self.impls
                if impl.trait is trait
            )
        finally:
            self.proving.discard(key)

    def match_impl(self, impl: ImplDecl, receiver: Type) -> tuple[Type, ...] | None:
        return match_impl(impl, receiver, self.implements)

    def lookup(
        self,
        receiver: Type,
        name: str,
        loc: Loc,
        module: Module,
        only: TraitDecl | None = None,
    ) -> LookupHit | None:
        for is_trait in (False, True):
            found: list[LookupHit] = []
            for impl in module.impls:
                if (impl.trait is not None) != is_trait:
                    continue
                if only is not None and impl.trait is not only:
                    continue
                method = impl.methods.get(name) or (
                    impl.trait.methods.get(name) if impl.trait is not None else None
                )
                if method is None:
                    continue
                bindings = self.match_impl(impl, receiver)
                if bindings is not None:
                    found.append(ResolvedCall(method, impl, bindings))
            if is_trait and isinstance(receiver, ParamType):
                promised = tuple(
                    BoundCall(trait, trait.methods[name])
                    for trait in receiver.bounds
                    if name in trait.methods and (only is None or trait is only)
                )
                covered = {p.trait for p in promised}
                found = [
                    hit
                    for hit in found
                    if not (isinstance(hit, ResolvedCall) and hit.impl.trait in covered)
                ]
                found.extend(promised)
            if len(found) > 1:
                places = ", ".join(hit_place(h) for h in found)
                raise TypeCheckError(
                    loc,
                    "ambiguous-method",
                    f"{describe(receiver)}::{name} is ambiguous: {places}",
                )
            if found:
                return found[0]
        return None

    def prelude_trait(self, name: str) -> TraitDecl:
        decl = self.modules["prelude"].visible[name]
        assert isinstance(decl, TraitDecl)
        return decl

    def prelude_impl(self, name: str) -> ImplDecl:
        decl = self.modules["prelude"].visible[name]
        for impl in self.impls:
            if (
                impl.trait is None
                and isinstance(impl.target, StructType)
                and impl.target.decl is decl
            ):
                return impl
        raise InternalError(f"prelude.{name} impl is missing")

    def text_type(self) -> StructType:
        decl = self.modules["prelude"].visible["Text"]
        assert isinstance(decl, StructDecl)
        return StructType(decl)


@dataclass(frozen=True)
class ResolvedCall:
    method: MethodDecl
    impl: ImplDecl
    impl_args: tuple[Type, ...]


@dataclass(frozen=True)
class BoundCall:
    trait: TraitDecl
    method: MethodDecl


type LookupHit = ResolvedCall | BoundCall


def hit_place(hit: LookupHit) -> str:
    return (
        hit.impl.loc.as_link()
        if isinstance(hit, ResolvedCall)
        else hit.trait.loc.as_link()
    )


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
    types: Mapping[str, Type | Decl]
    values: Mapping[str, Expr]
    ids: Iterator[int]
    loop_frame: LoopFrame | None = None
    escaped: set[int] = field(default_factory=set)
    addressed: set[int] = field(default_factory=set)
    in_noa: bool = False

    def check_noa_call(self, method: MethodDecl, loc: Loc) -> None:
        if not self.in_noa:
            return
        if not method.noa or is_heap_alloc(method):
            raise TypeCheckError(
                loc,
                "noa-violation",
                f"noa function cannot call allocating method {method.name!r}",
            )

    def mark_escaped(self, expr: Expr) -> None:
        if (local_id := place_root_local(expr)) is not None:
            self.escaped.add(local_id)

    def mark_addressed(self, place: Place) -> None:
        if (local_id := place_root_local(place)) is not None:
            self.addressed.add(local_id)

    def make_addr_of(self, operand: Expr, loc: Loc) -> AddrOf:
        if is_raw_backed(operand):
            raise TypeCheckError(
                loc,
                "invalid-conversion",
                f"cannot convert a raw pointer place to &{describe(operand.type)}",
            )
        if self.in_noa and not is_arc_backed(operand):
            raise TypeCheckError(
                loc,
                "noa-violation",
                "cannot allocate or escape a value in a noa function",
            )
        self.mark_escaped(operand)
        return AddrOf(operand, PtrType("strong", operand.type))

    def make_raw_addr_of(self, target: Place) -> RawAddrOf:
        self.mark_addressed(target)
        return RawAddrOf(target, PtrType("raw", target.type))

    def fresh_local(self, name: str, ty: Type) -> Local:
        return Local(next(self.ids), name, ty)

    def resolve(self, node: ast.TypeNode) -> Type:
        return self.elaborator.resolve(node, self.types)

    def with_values(self, extra: Mapping[str, Expr]) -> BodyElaborator:
        return replace(self, values={**self.values, **extra})

    def lookup_value(self, name: str, loc: Loc) -> Expr:
        if name in self.values:
            return self.values[name]
        raise TypeCheckError(loc, "missing-symbol", f"unknown name {name!r}")

    def check(self, node: ast.ExprNode, expected: Type) -> Expr:
        return self.coerce(self.expr(node, expected), expected, node.loc)

    def coerce(self, value: Expr, expected: Type, loc: Loc) -> Expr:
        if value.type == expected:
            return value
        if value.type == NEVER:
            return Seq(value, Unreachable(expected), expected)
        raise TypeCheckError(
            loc,
            "type-mismatch",
            f"expected {describe(expected)}, found {describe(value.type)}",
        )

    def expr(self, node: ast.ExprNode, expected: Type | None = None) -> Expr:
        match node:
            case ast.BoolExpr(value=value):
                return Const(value, BOOL)
            case ast.IntExpr(value=value) | ast.FloatExpr(value=value):
                return self.literal(value, expected, node.loc)
            case ast.UnaryExpr() if (lit := literal_value(node)) is not None:
                return self.literal(lit, expected, node.loc)
            case ast.StringExpr(value=value):
                return self.text_const(value)
            case ast.LidExpr(name=name):
                return self.lookup_value(name, node.loc)
            case ast.ParenExpr(value=value):
                return Unit() if value is None else self.expr(value, expected)
            case ast.VarExpr():
                return self.var(node, expected)
            case ast.SequenceExpr(first=first, rest=rest):
                dropped = self.expr(first)
                then = self.expr(rest, expected)
                return Seq(dropped, then, then.type)
            case ast.AssignExpr():
                return self.assign(node)
            case ast.LoopExpr():
                return self.loop(node)
            case ast.BreakExpr() | ast.ContinueExpr():
                return self.jump(node)
            case ast.IfExpr():
                return self.if_expr(node, expected)
            case ast.UnaryExpr():
                return self.unary(node, expected)
            case ast.BinaryExpr():
                return self.binary(node, expected)
            case ast.ConversionExpr():
                return self.conversion(node)
            case ast.FmtExpr():
                return self.fmt(node)
            case ast.IncludeStrExpr():
                return self.include_str(node)
            case ast.ArrayExpr():
                return self.array(node, expected)
            case ast.RecordExpr():
                return self.record(node, expected)
            case ast.ConstructionExpr():
                return self.construct(node, expected)
            case ast.CaseExpr():
                return self.case(node, expected)
            case ast.MatchExpr():
                return self.match(node, expected)
            case ast.DotExpr():
                return self.dot(node)
            case ast.IndexExpr():
                return self.index(node)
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
                named = self.types.get(node.receiver.name)
                if isinstance(named, TraitDecl):
                    return self.call_through(named, node, expected)
                return self._lookup_and_call(
                    self.resolve(node.receiver),
                    None,
                    node.method,
                    node.type_arguments,
                    node.arguments,
                    expected,
                    node.loc,
                )

    def literal(self, value: int | float, expected: Type | None, loc: Loc) -> Const:
        if isinstance(value, float):
            ty = FLOAT32 if expected == FLOAT32 else FLOAT64
            if not vocab.float_fits(value, ty.name):
                raise TypeCheckError(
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
            raise TypeCheckError(
                loc, "literal-out-of-range", f"{value} is not a {describe(ty)}"
            )
        return Const(value, ty)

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

    def if_expr(self, node: ast.IfExpr, expected: Type | None) -> If:
        cond = self.check(node.condition, BOOL)
        if expected is not None:
            then = self.check(node.consequence, expected)
            otherwise = self.check(node.alternative, expected)
            return If(cond, then, otherwise, expected)
        then = self.expr(node.consequence)
        otherwise = self.expr(node.alternative)
        ty = otherwise.type if then.type == NEVER else then.type
        if otherwise.type not in (ty, NEVER):
            raise TypeCheckError(
                node.loc,
                "type-mismatch",
                f"branches have types {describe(then.type)}"
                f" and {describe(otherwise.type)}",
            )
        return If(
            cond,
            self.coerce(then, ty, node.consequence.loc),
            self.coerce(otherwise, ty, node.alternative.loc),
            ty,
        )

    def loop(self, node: ast.LoopExpr) -> Loop:
        frame = LoopFrame(next(self.ids))
        body = replace(self, loop_frame=frame).check(node.body, UNIT)
        return Loop(frame.label, body, UNIT if frame.broke else NEVER)

    def jump(self, node: ast.BreakExpr | ast.ContinueExpr) -> Jump:
        is_break = isinstance(node, ast.BreakExpr)
        if self.loop_frame is None:
            word = "break" if is_break else "continue"
            raise TypeCheckError(
                node.loc, "outside-loop", f"`{word}` is outside any loop"
            )
        if is_break:
            self.loop_frame.broke = True
            return Jump(self.loop_frame.label, "break")
        return Jump(self.loop_frame.label, "continue")

    def assign(self, node: ast.AssignExpr) -> Set:
        target = self.expr(node.target)
        if not is_place(target):
            raise TypeCheckError(
                node.target.loc,
                "not-assignable",
                "only a local, a field of a place, an element of a place or"
                " span, or a dereference can be set",
            )
        return Set(target, self.check(node.value, target.type))

    def deref(self, operand_node: ast.ExprNode, loc: Loc) -> Deref:
        operand = self.expr(operand_node)
        if (target := deref_target(operand.type)) is not None:
            return Deref(operand, target)
        raise undefined("*", operand.type, loc)

    def unary(self, node: ast.UnaryExpr, expected: Type | None = None) -> Expr:
        if node.operator == "&":
            inner_expected = (
                expected.target
                if isinstance(expected, PtrType) and expected.kind == "strong"
                else None
            )
            return self.make_addr_of(self.expr(node.operand, inner_expected), node.loc)
        if node.operator == "^":
            inner_expected = (
                PtrType("strong", expected.target)
                if isinstance(expected, PtrType) and expected.kind == "weak"
                else None
            )
            operand = self.expr(node.operand, inner_expected)
            if not (
                isinstance(operand.type, PtrType) and operand.type.kind == "strong"
            ):
                raise undefined("^", operand.type, node.loc)
            arc_impl = self.elaborator.prelude_impl("Arc")
            target = operand.type.target
            return Call(
                arc_impl.methods["downgrade"],
                arc_impl,
                (),
                (target,),
                None,
                (operand,),
                PtrType("weak", target),
            )
        if node.operator == "*":
            return self.deref(node.operand, node.loc)
        operand = self.expr(node.operand, expected)
        result = (
            vocab.unary_result(node.operator, operand.type.name)
            if isinstance(operand.type, PrimitiveType)
            else None
        )
        if result is not None:
            return Unary(node.operator, operand, PrimitiveType(result))
        if node.operator in UNARY_TRAITS:
            trait_name, method_name = UNARY_TRAITS[node.operator]
            hit = self.elaborator.lookup(
                operand.type,
                method_name,
                node.loc,
                self.module,
                self.elaborator.prelude_trait(trait_name),
            )
            if hit is not None:
                return self._finish_call(
                    hit, operand.type, operand, (), (), expected, node.loc
                )
        raise undefined(node.operator, operand.type, node.loc)

    def binary(self, node: ast.BinaryExpr, expected: Type | None = None) -> Expr:
        if node.operator in ("and", "or"):
            left = self.check(node.left, BOOL)
            right = self.check(node.right, BOOL)
            if node.operator == "and":
                return If(left, right, Const(False, BOOL), BOOL)
            return If(left, Const(True, BOOL), right, BOOL)
        hint = expected if node.operator in VALUE_PRESERVING_OPS else None
        if literal_value(node.left) is not None and literal_value(node.right) is None:
            right_val: Expr | None = self.expr(node.right, hint)
            left = self.check(node.left, right_val.type)
        else:
            left = self.expr(node.left, hint)
            right_val = None
        result = (
            vocab.binary_result(node.operator, left.type.name)
            if isinstance(left.type, PrimitiveType)
            else None
        )
        if result is not None:
            rhs = self.check(node.right, left.type) if right_val is None else right_val
            return Binary(node.operator, left, rhs, PrimitiveType(result))
        if node.operator in ("==", "!="):
            return self.equality(
                node.operator,
                left,
                node.right if right_val is None else right_val,
                node.loc,
            )
        if node.operator in BINARY_TRAITS:
            trait_name, method_name = BINARY_TRAITS[node.operator]
            return self._binary_trait_op(
                node.operator,
                trait_name,
                method_name,
                left,
                node.right if right_val is None else right_val,
                BOOL if trait_name == "PartialOrd" else hint,
                node.loc,
            )
        raise undefined(node.operator, left.type, node.loc)

    def equality(
        self,
        op: Literal["==", "!="],
        left: Expr,
        right: Expr | ast.ExprNode,
        loc: Loc,
    ) -> Expr:
        prim = (
            vocab.binary_result(op, left.type.name)
            if isinstance(left.type, PrimitiveType)
            else None
        )
        if prim is not None:
            rhs = self.check(right, left.type) if isinstance(right, ast.Expr) else right
            return Binary(op, left, rhs, PrimitiveType(prim))
        return self._binary_trait_op(
            op,
            "PartialEq",
            "eq" if op == "==" else "ne",
            left,
            right,
            BOOL,
            loc,
        )

    def _binary_trait_op(
        self,
        op: vocab.BinaryOperator,
        trait_name: str,
        method_name: str,
        left: Expr,
        right: Expr | ast.ExprNode,
        expected: Type | None,
        loc: Loc,
    ) -> Expr:
        hit = self.elaborator.lookup(
            left.type,
            method_name,
            loc,
            self.module,
            self.elaborator.prelude_trait(trait_name),
        )
        if hit is None:
            raise undefined(op, left.type, loc)
        if isinstance(right, ast.Expr):
            return self._finish_call(hit, left.type, left, (), (right,), expected, loc)
        assert isinstance(hit, ResolvedCall | BoundCall)
        self.check_noa_call(hit.method, loc)
        res_type = BOOL if trait_name in ("PartialEq", "PartialOrd") else left.type
        return call_hit(hit, left.type, (), left, (right,), res_type)

    def conversion(self, node: ast.ConversionExpr) -> Convert:
        value = self.expr(node.value)
        target = PrimitiveType(node.type.name)
        if not (
            isinstance(value.type, PrimitiveType)
            and vocab.can_convert(value.type.name, target.name)
        ):
            raise TypeCheckError(
                node.loc,
                "invalid-conversion",
                f"cannot convert {describe(value.type)} to {describe(target)}",
            )
        return Convert(value, target)

    def text_const(self, value: str) -> Build:
        return Build(
            ((0, Const(value.encode("utf-8"), BYTES)),),
            None,
            self.elaborator.text_type(),
        )

    def fmt(self, node: ast.FmtExpr) -> Expr:
        holes = len(node.pieces) - 1
        if len(node.arguments) != holes:
            raise TypeCheckError(
                node.loc,
                "argument-count",
                f"this format holds {holes} values, but {len(node.arguments)} follow",
            )
        text_ty = self.elaborator.text_type()
        display_trait = self.elaborator.prelude_trait("Display")
        args: list[Expr] = []
        for arg_node in node.arguments:
            value = self.expr(arg_node)
            hit = self.elaborator.lookup(
                value.type, "display", arg_node.loc, self.module, display_trait
            )
            if not isinstance(hit, ResolvedCall | BoundCall):
                raise TypeCheckError(
                    arg_node.loc,
                    "unsatisfied-bound",
                    f"{describe(value.type)} does not implement Display, which a"
                    " value in a format requires",
                )
            args.append(
                self._finish_call(hit, value.type, value, (), (), text_ty, arg_node.loc)
            )
        if not args:
            return self.text_const(node.pieces[0])
        parts: list[Expr] = []
        for i, arg in enumerate(args):
            if node.pieces[i]:
                parts.append(self.text_const(node.pieces[i]))
            parts.append(arg)
        if node.pieces[-1]:
            parts.append(self.text_const(node.pieces[-1]))
        if len(parts) == 1:
            return parts[0]
        text_impl = self.elaborator.prelude_impl("Text")
        if len(parts) == 2:
            concat_method = text_impl.methods["concat"]
            self.check_noa_call(concat_method, node.loc)
            return Call(
                concat_method,
                text_impl,
                (),
                (),
                parts[0],
                (parts[1],),
                text_ty,
            )
        join_method = text_impl.methods["join"]
        self.check_noa_call(join_method, node.loc)
        arr = Array(tuple(parts), ArrayType(text_ty, len(parts)))
        span = SpanOf(arr, SpanType(text_ty))
        return Call(join_method, text_impl, (), (), None, (span,), text_ty)

    def include_str(self, node: ast.IncludeStrExpr) -> Build:
        rel = Path(node.path)
        if not node.path or rel.is_absolute():
            raise TypeCheckError(
                node.loc,
                "include-failed",
                f"include_str path must be relative to the source file: {node.path!r}",
            )
        target = node.loc.source.path.parent / rel
        try:
            text = target.read_bytes().decode("utf-8")
        except OSError as error:
            raise TypeCheckError(
                node.loc,
                "include-failed",
                f"cannot read {target}: {error.strerror or error}",
            ) from None
        except UnicodeDecodeError as error:
            raise TypeCheckError(
                node.loc,
                "include-failed",
                f"{target} is not valid UTF-8: {error.reason}",
            ) from None
        return self.text_const(text)

    def instantiate(
        self,
        formals: tuple[ParamType, ...],
        params: tuple[Type, ...],
        result: Type,
        explicit: tuple[ast.TypeNode, ...],
        args: tuple[ast.ExprNode, ...],
        expected: Type | None,
        loc: Loc,
        what: str,
    ) -> tuple[tuple[Type, ...], tuple[Expr, ...], Type]:
        if explicit or not formals:
            if len(explicit) != len(formals):
                raise TypeCheckError(
                    loc,
                    "type-argument-count",
                    f"{what} expects {len(formals)} type arguments",
                )
            type_args = tuple(self.resolve(a) for a in explicit)
            lowered: tuple[Expr, ...] | None = None
        else:
            formal_set = frozenset(formals)
            bound: Mapping[ParamType, Type] = (
                unify(result, expected, formal_set, {}, strict=False) or {}
                if expected is not None
                else {}
            )
            inferred: list[Expr] = []
            for param, arg in zip(params, args, strict=True):
                known = free_params(param) & formal_set <= bound.keys()
                hint = substitute(param, bound) if known else None
                value = self.expr(arg, hint)
                bound = (
                    unify(param, value.type, formal_set, bound, strict=False) or bound
                )
                inferred.append(value)
            missing = tuple(f.name for f in formals if f not in bound)
            if missing:
                raise TypeCheckError(
                    loc,
                    "cannot-infer",
                    f"cannot infer {', '.join(missing)}; write the type arguments",
                )
            type_args = tuple(bound[f] for f in formals)
            lowered = tuple(inferred)
        self.elaborator.check_bounds(formals, type_args, loc)
        env = dict(zip(formals, type_args, strict=True))
        checked = (
            tuple(
                self.check(a, substitute(p, env))
                for a, p in zip(args, params, strict=True)
            )
            if lowered is None
            else tuple(
                self.coerce(v, substitute(p, env), a.loc)
                for a, v, p in zip(args, lowered, params, strict=True)
            )
        )
        return type_args, checked, substitute(result, env)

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
            raise TypeCheckError(
                node.loc, "missing-annotation", "annotate the type of an empty array"
            )
        return Array(elements, ArrayType(element, len(elements)))

    def record(self, node: ast.RecordExpr, expected: Type | None) -> Build:
        provided = unique_map(((f.name, f.loc, f.value) for f in node.fields), "field")
        wanted = (
            {f.name: f.type for f in expected.fields}
            if isinstance(expected, RecordType)
            else {}
        )
        if set(wanted) != set(provided):
            wanted = {}
        values = {
            name: (self.check(val, wanted[name]) if wanted else self.expr(val))
            for name, val in provided.items()
        }
        ty = record_type({name: expr.type for name, expr in values.items()})
        slot_by_name = {f.name: i for i, f in enumerate(ty.fields)}
        fields = tuple((slot_by_name[name], values[name]) for name in provided)
        return Build(fields, None, ty)

    def construct(self, node: ast.ConstructionExpr, expected: Type | None) -> Build:
        decl = self._lookup_type(node.type.name, node.type.loc)
        if not isinstance(decl, StructDecl):
            raise TypeCheckError(
                node.loc, "not-a-struct", "only a struct can be constructed"
            )
        if decl.is_extern:
            raise TypeCheckError(
                node.loc,
                "extern-struct-construction",
                f"extern struct {decl.name} cannot be constructed directly",
            )
        return self._build_nominal(
            node.fields,
            decl.fields,
            decl.formals,
            StructType(decl, decl.formals),
            node.type.arguments,
            expected,
            node.loc,
            decl.name,
            None,
            "construction must give exactly the declared fields",
        )

    def case(self, node: ast.CaseExpr, expected: Type | None) -> Build:
        decl = self._lookup_type(node.type.name, node.type.loc)
        if not isinstance(decl, EnumDecl):
            raise TypeCheckError(
                node.loc, "not-an-enum", f"{node.type.name} is not an enum"
            )
        if node.case not in decl.cases:
            raise TypeCheckError(
                node.loc, "missing-case", f"{node.type.name} has no case {node.case}"
            )
        case_decl = decl.cases[node.case]
        return self._build_nominal(
            node.fields,
            case_decl.fields,
            decl.formals,
            EnumType(decl, decl.formals),
            node.type.arguments,
            expected,
            node.loc,
            decl.name,
            case_decl.tag,
            f"{node.case} is built from exactly its fields:"
            f" {', '.join(case_decl.fields) or 'none'}",
        )

    def _build_nominal(
        self,
        field_nodes: tuple[ast.RecordField, ...],
        declared: Mapping[str, Type],
        formals: tuple[ParamType, ...],
        result: StructType | EnumType,
        explicit: tuple[ast.TypeNode, ...],
        expected: Type | None,
        loc: Loc,
        what: str,
        tag: int | None,
        mismatch_msg: str,
    ) -> Build:
        provided = unique_map(((f.name, f.loc, f.value) for f in field_nodes), "field")
        if set(provided) != set(declared):
            raise TypeCheckError(loc, "field-mismatch", mismatch_msg)
        params = tuple(declared[name] for name in provided)
        _, values, ty = self.instantiate(
            formals,
            params,
            result,
            explicit,
            tuple(provided.values()),
            expected,
            loc,
            what,
        )
        assert isinstance(ty, StructType | EnumType)
        slot_by_name = {name: i for i, name in enumerate(declared)}
        fields = tuple(
            (slot_by_name[name], val)
            for name, val in zip(provided, values, strict=True)
        )
        return Build(fields, tag, ty)

    def dot(self, node: ast.DotExpr) -> PlaceField | FieldExpr:
        receiver = auto_deref(self.expr(node.receiver))
        index, f = member_field(receiver.type, node)
        return field_expr(receiver, index, f.type)

    def index(self, node: ast.IndexExpr) -> PlaceIndex | SpanIndex | Index:
        receiver = auto_deref(self.expr(node.receiver))
        index = self.check(node.index, USIZE)
        element = element_type(receiver.type, node.loc)
        if isinstance(receiver.type, SpanType):
            return SpanIndex(receiver, index, element)
        if is_place(receiver):
            return PlaceIndex(receiver, index, element)
        return Index(receiver, index, element)

    def call_through(
        self,
        trait: TraitDecl,
        node: ast.StaticMethodCallExpr,
        expected: Type | None,
    ) -> Expr:
        if node.receiver.arguments or not node.arguments:
            raise TypeCheckError(
                node.loc,
                "receiver-mismatch",
                f"write {trait.name}::{node.method}(value, ...) to call the"
                " trait's method on a value",
            )
        receiver = self.expr(node.arguments[0])
        return self._lookup_and_call(
            receiver.type,
            receiver,
            node.method,
            node.type_arguments,
            node.arguments[1:],
            expected,
            node.loc,
            trait,
        )

    def _lookup_and_call(
        self,
        owner: Type,
        receiver: Expr | None,
        name: str,
        type_args: tuple[ast.TypeNode, ...],
        arguments: tuple[ast.ExprNode, ...],
        expected: Type | None,
        loc: Loc,
        only: TraitDecl | None = None,
    ) -> Expr:
        if receiver is not None and only is None and name in ("len", "span"):
            derefed = auto_deref(receiver)
            if isinstance(derefed.type, ArrayType):
                if type_args or arguments:
                    raise TypeCheckError(
                        loc,
                        "argument-count",
                        f"{name} takes a receiver and 0 arguments",
                    )
                if name == "len":
                    return Seq(derefed, Const(derefed.type.length, USIZE), USIZE)
                if is_raw_backed(derefed):
                    raise TypeCheckError(
                        loc,
                        "invalid-conversion",
                        f"cannot take a span of a raw pointer place"
                        f" {describe(derefed.type)}",
                    )
                if self.in_noa and not is_arc_backed(derefed):
                    raise TypeCheckError(
                        loc,
                        "noa-violation",
                        "cannot allocate a span in a noa function",
                    )
                self.mark_escaped(derefed)
                return SpanOf(derefed, SpanType(derefed.type.element))
        resolved = self._resolve_receiver(owner, receiver, name, loc, only)
        if resolved is None:
            raise TypeCheckError(
                loc, "missing-method", f"{describe(owner)} has no method {name!r}"
            )
        hit, hit_owner, hit_recv = resolved
        return self._finish_call(
            hit, hit_owner, hit_recv, type_args, arguments, expected, loc
        )

    def _resolve_receiver(
        self,
        owner: Type,
        receiver: Expr | None,
        name: str,
        loc: Loc,
        only: TraitDecl | None,
    ) -> tuple[LookupHit, Type, Expr | None] | None:
        hit = self.elaborator.lookup(owner, name, loc, self.module, only)
        if hit is not None:
            if receiver is not None:
                receiver = self._adapt_direct_receiver(hit, receiver, loc)
            return hit, owner, receiver
        if receiver is None:
            return None
        cur_recv, cur_owner = receiver, owner
        while (inner := deref_target(cur_owner)) is not None:
            inner_hit = self.elaborator.lookup(inner, name, loc, self.module, only)
            if inner_hit is not None:
                assert isinstance(cur_owner, PtrType)
                cur_recv = self._adapt_deref_receiver(
                    inner_hit, cur_recv, cur_owner, inner, loc
                )
                return inner_hit, inner, cur_recv
            cur_recv = Deref(cur_recv, inner)
            cur_owner = inner
        return None

    def _adapt_direct_receiver(self, hit: LookupHit, receiver: Expr, loc: Loc) -> Expr:
        kind = hit.method.self_kind
        if kind not in ("strong", "raw"):
            return receiver
        if not is_place(receiver):
            raise TypeCheckError(
                loc,
                "not-assignable",
                f"method {hit.method.name!r} takes `{SELF_SPELLING[kind]}`,"
                " which requires a place",
            )
        if kind == "raw":
            return self.make_raw_addr_of(receiver)
        if is_raw_backed(receiver):
            raise TypeCheckError(
                loc,
                "receiver-mismatch",
                f"cannot borrow a raw pointer place for `&self` method"
                f" {hit.method.name!r}; use `*self` instead",
            )
        return self.make_addr_of(receiver, loc)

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
                raise TypeCheckError(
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

    def _finish_call(
        self,
        hit: LookupHit,
        owner: Type,
        receiver: Expr | None,
        type_args: tuple[ast.TypeNode, ...],
        arguments: tuple[ast.ExprNode, ...],
        expected: Type | None,
        loc: Loc,
    ) -> Expr:
        method = hit.method
        self.check_noa_call(method, loc)
        if (method.self_kind is not None) != (receiver is not None):
            message = (
                "instance method requires a value receiver"
                if method.self_kind is not None
                else "static method requires a type receiver"
            )
            raise TypeCheckError(loc, "receiver-mismatch", message)
        if len(arguments) != len(method.params):
            raise TypeCheckError(
                loc,
                "argument-count",
                f"{method.name} expects {len(method.params)} arguments,"
                f" got {len(arguments)}",
            )
        if isinstance(hit, ResolvedCall):
            view = (
                hit.impl.trait.methods[method.name]
                if hit.impl.trait is not None
                else method
            )
            env: dict[ParamType, Type] = (
                {hit.impl.trait.self_param: owner}
                if hit.impl.trait is not None
                else dict(zip(hit.impl.formals, hit.impl_args, strict=True))
            )
        else:
            view = method
            env = {hit.trait.self_param: owner}
        params = tuple(substitute(ty, env) for _, ty in view.params)
        result = substitute(view.result, env)
        m_args, checked, res_type = self.instantiate(
            view.formals,
            params,
            result,
            type_args,
            arguments,
            expected,
            loc,
            method.name,
        )
        return call_hit(hit, owner, m_args, receiver, checked, res_type)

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
        subj_local = self.fresh_local("match", subject.type)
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
                raise TypeCheckError(
                    arm.pattern.loc,
                    "unreachable-arm",
                    "this arm never matches: the arms before it take every"
                    " value it would",
                )
        return Var(subj_local, subject, tree, final_type)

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

        def open_fields(
            cur: tuple[PatRow, ...], col: int, occ_c: Expr, tag: int | None, width: int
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
                raise TypeCheckError(loc, missing_id, missing_msg)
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
                case StructType() | RecordType() as ty if isinstance(
                    first.pats[col], PatFields
                ):
                    fields = fields_of(ty)
                    sub_occ = tuple(
                        field_expr(occ_c, i, f.type) for i, f in enumerate(fields)
                    )
                    return step(
                        before + sub_occ + after,
                        open_fields(cur_rows, col, occ_c, None, len(fields)),
                    )
                case EnumType() as ty:
                    branches = [
                        (
                            tag,
                            step(
                                before
                                + tuple(
                                    CaseField(occ_c, tag, i, f.type)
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
                    chain = tag_switch(tag_local, branches, result_type)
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
                        cond = self.equality("==", occ_c, lit.expr, loc)
                        chain = If(cond, lit_branch, chain, result_type)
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
            case ast.LiteralPattern(value=ast.ParenExpr()):
                self.coerce(Unit(), subject, node.loc)
                return PatWild(), ()
            case ast.LiteralPattern(value=ast.StringExpr(value=value)):
                expr = self.text_const(value)
                self.coerce(expr, subject, node.loc)
                return PatLit(value.encode("utf-8"), expr), ()
            case ast.LiteralPattern(value=value):
                lit = self.expr(value, subject)
                self.coerce(lit, subject, node.loc)
                assert isinstance(lit, Const)
                return PatLit(lit.value, lit), ()
            case ast.CasePattern():
                named = self._lookup_type(node.type, node.loc)
                if not isinstance(subject, EnumType) or subject.decl is not named:
                    raise TypeCheckError(
                        node.loc,
                        "pattern-mismatch",
                        f"a {describe(subject)} is never a {node.type}",
                    )
                cases = {name: (tag, fields) for name, tag, fields in cases_of(subject)}
                if node.case not in cases:
                    raise TypeCheckError(
                        node.loc,
                        "missing-case",
                        f"{describe(subject)} has no case {node.case}",
                    )
                tag, fields = cases[node.case]
                return self._field_patterns(
                    node.fields, fields, tag, f"{node.type}::{node.case}"
                )
            case ast.StructPattern():
                if node.type is None:
                    if not isinstance(subject, RecordType):
                        raise TypeCheckError(
                            node.loc,
                            "pattern-mismatch",
                            f"a {describe(subject)} is not a record",
                        )
                else:
                    named = self._lookup_type(node.type, node.loc)
                    if isinstance(named, StructDecl) and named.is_extern:
                        raise TypeCheckError(
                            node.loc,
                            "pattern-mismatch",
                            f"extern struct {named.name} cannot be destructured",
                        )
                    if not isinstance(subject, StructType) or subject.decl is not named:
                        raise TypeCheckError(
                            node.loc,
                            "pattern-mismatch",
                            f"a {describe(subject)} is never a {node.type}",
                        )
                return self._field_patterns(
                    node.fields, fields_of(subject), None, describe(subject)
                )

    def _field_patterns(
        self,
        nodes: tuple[ast.FieldPattern, ...],
        declared: tuple[Field, ...],
        tag: int | None,
        owner_name: str,
    ) -> tuple[PatFields, tuple[tuple[str, Loc, Local], ...]]:
        provided = unique_map(((f.name, f.loc, f) for f in nodes), "field")
        index_by_name = {f.name: i for i, f in enumerate(declared)}
        parts: dict[int, Pat] = {}
        bindings: list[tuple[str, Loc, Local]] = []
        for f in provided.values():
            if f.name not in index_by_name:
                raise TypeCheckError(
                    f.loc, "missing-field", f"{owner_name} has no field {f.name!r}"
                )
            idx = index_by_name[f.name]
            inner = f.pattern or ast.BindPattern(loc=f.loc, name=f.name)
            pat, sub = self._parse_pattern(inner, declared[idx].type)
            parts[idx] = pat
            bindings.extend(sub)
        return PatFields(tag, parts), tuple(bindings)

    def _lookup_type(self, name: str, loc: Loc) -> Type | Decl:
        if name not in self.types:
            raise TypeCheckError(loc, "missing-symbol", f"unknown type {name!r}")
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
    value: int | float | bool | bytes
    expr: Expr


@dataclass(frozen=True)
class PatFields:
    tag: int | None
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
# Shared helpers
#


def type_scope(
    module: Module,
    formals: Iterable[ParamType] = (),
    self_type: Type | None = None,
) -> dict[str, Type | Decl]:
    scope: dict[str, Type | Decl] = {**module.visible, **{f.name: f for f in formals}}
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


def field_expr(receiver: Expr, index: int, type_: Type) -> PlaceField | FieldExpr:
    if is_place(receiver):
        return PlaceField(receiver, index, type_)
    return FieldExpr(receiver, index, type_)


VALUE_PRESERVING_OPS: frozenset[vocab.BinaryOperator] = frozenset(
    ("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>")
)

BINARY_TRAITS: Mapping[vocab.BinaryOperator, tuple[str, str]] = {
    "+": ("Add", "add"),
    "-": ("Sub", "sub"),
    "*": ("Mul", "mul"),
    "/": ("Div", "div"),
    "%": ("Rem", "rem"),
    "&": ("BitAnd", "bit_and"),
    "|": ("BitOr", "bit_or"),
    "^": ("BitXor", "bit_xor"),
    "<<": ("Shl", "shl"),
    ">>": ("Shr", "shr"),
    "<": ("PartialOrd", "lt"),
    "<=": ("PartialOrd", "le"),
    ">": ("PartialOrd", "gt"),
    ">=": ("PartialOrd", "ge"),
}

UNARY_TRAITS: Mapping[vocab.UnaryOperator, tuple[str, str]] = {
    "-": ("Neg", "neg"),
    "!": ("Not", "not"),
    "~": ("BitNot", "bit_not"),
}


def unify_symmetric(
    left: Type, right: Type, formals: frozenset[ParamType]
) -> dict[ParamType, Type] | None:
    sub: dict[ParamType, Type] = {}

    def resolve(ty: Type) -> Type:
        while isinstance(ty, ParamType) and ty in sub:
            ty = sub[ty]
        return ty

    def apply(ty: Type) -> Type:
        return map_types(
            ty,
            lambda t: apply(sub[t]) if isinstance(t, ParamType) and t in sub else t,
        )

    def bind(var: ParamType, target: Type) -> bool:
        target = apply(target)
        if var == target:
            return True
        if var in free_params(target):
            return False
        sub[var] = target
        return True

    def go(a: Type, b: Type) -> bool:
        a, b = resolve(a), resolve(b)
        if a == b:
            return True
        if isinstance(a, ParamType) and a in formals:
            return bind(a, b)
        if isinstance(b, ParamType) and b in formals:
            return bind(b, a)
        match a, b:
            case (
                (StructType(decl=d1, args=a1) | EnumType(decl=d1, args=a1)),
                (StructType(decl=d2, args=a2) | EnumType(decl=d2, args=a2)),
            ) if d1 is d2 and len(a1) == len(a2):
                return all(go(x, y) for x, y in zip(a1, a2, strict=True))
            case ArrayType(element=e1, length=n1), ArrayType(element=e2, length=n2) if (
                n1 == n2
            ):
                return go(e1, e2)
            case SpanType(element=e1), SpanType(element=e2):
                return go(e1, e2)
            case PtrType(kind=k1, target=t1), PtrType(kind=k2, target=t2) if k1 == k2:
                return go(t1, t2)
            case RecordType(fields=f1), RecordType(fields=f2) if tuple(
                f.name for f in f1
            ) == tuple(f.name for f in f2):
                return all(go(x.type, y.type) for x, y in zip(f1, f2, strict=True))
            case _:
                return False

    if not go(left, right):
        return None
    return {var: apply(val) for var, val in sub.items()}


def tag_switch(
    tag_local: Local, branches: list[tuple[int, Expr]], result_type: Type
) -> Expr:
    chain = branches[-1][1]
    for tag, branch in reversed(branches[:-1]):
        cond = Binary("==", tag_local, Const(tag, INT32), BOOL)
        chain = If(cond, branch, chain, result_type)
    return chain


def call_hit(
    hit: ResolvedCall | BoundCall,
    owner: Type,
    method_args: tuple[Type, ...],
    receiver: Expr | None,
    arguments: tuple[Expr, ...],
    res_type: Type,
) -> Call | TraitCall:
    if isinstance(hit, ResolvedCall):
        return Call(
            hit.method,
            hit.impl,
            hit.impl_args,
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


def is_heap_alloc(method: MethodDecl) -> bool:
    return (
        method.name == "alloc"
        and isinstance(method.owner, ImplDecl)
        and isinstance(method.owner.target, StructType)
        and method.owner.target.decl.qualified == "prelude.heap.Heap"
    )


def is_arc_backed(expr: Expr) -> bool:
    while True:
        match expr:
            case Deref(operand=op):
                return isinstance(op.type, PtrType) and op.type.kind == "strong"
            case PlaceField(receiver=r) | PlaceIndex(receiver=r):
                expr = r
            case SpanIndex():
                return True
            case _:
                return False


def is_raw_backed(expr: Expr) -> bool:
    while True:
        match expr:
            case Deref(operand=op):
                return isinstance(op.type, PtrType) and op.type.kind == "raw"
            case PlaceField(receiver=r) | PlaceIndex(receiver=r):
                expr = r
            case _:
                return False


def nominal_type(
    decl: StructDecl | EnumDecl, args: tuple[Type, ...]
) -> StructType | EnumType:
    return (
        StructType(decl, args) if isinstance(decl, StructDecl) else EnumType(decl, args)
    )


def place_root_local(expr: Expr) -> int | None:
    while True:
        match expr:
            case Local(id=local_id):
                return local_id
            case PlaceField(receiver=r) | PlaceIndex(receiver=r):
                expr = r
            case _:
                return None


def unique_map[T](items: Iterable[tuple[str, Loc, T]], what: str) -> dict[str, T]:
    result: dict[str, T] = {}
    for name, loc, value in items:
        if name in result:
            raise TypeCheckError(loc, "duplicate-name", f"duplicate {what} {name!r}")
        result[name] = value
    return result


def check_type_name(name: str, loc: Loc) -> None:
    if name in vocab.BUILTIN_TYPE_NAMES:
        raise TypeCheckError(
            loc, "duplicate-name", f"{name} is a type already; choose another name"
        )


def trait_named(node: ast.TypeNode, types: Mapping[str, Decl]) -> TraitDecl:
    if isinstance(node, ast.IdType) and node.name not in types:
        raise TypeCheckError(node.loc, "missing-symbol", f"unknown trait {node.name!r}")
    found = types.get(node.name) if isinstance(node, ast.IdType) else None
    if not isinstance(found, TraitDecl) or (
        isinstance(node, ast.IdType) and node.arguments
    ):
        raise TypeCheckError(node.loc, "not-a-trait", "expected a trait")
    return found


def literal_value(node: ast.ExprNode) -> int | float | None:
    match node:
        case ast.IntExpr(value=value) | ast.FloatExpr(value=value):
            return value
        case ast.UnaryExpr(
            operator="+" | "-" as sign,
            operand=ast.IntExpr(value=value) | ast.FloatExpr(value=value),
        ):
            return -value if sign == "-" else value
        case _:
            return None


def member_field(type_: Type, node: ast.DotExpr) -> tuple[int, Field]:
    for index, f in enumerate(fields_of(type_)):
        if f.name == node.member:
            return index, f
    raise TypeCheckError(
        node.loc,
        "missing-field",
        f"{describe(type_)} has no field {node.member!r}",
    )


def element_type(type_: Type, loc: Loc) -> Type:
    if not isinstance(type_, ArrayType | SpanType):
        raise TypeCheckError(loc, "not-an-array", f"{describe(type_)} is not an array")
    return type_.element


def is_extern_struct(type_: Type) -> bool:
    return isinstance(type_, StructType) and type_.decl.is_extern


def extern_option_inner(type_: Type) -> StructType | None:
    if (
        isinstance(type_, EnumType)
        and type_.decl.qualified == "prelude.core.Option"
        and len(type_.args) == 1
        and isinstance(type_.args[0], StructType)
        and type_.args[0].decl.is_extern
    ):
        return type_.args[0]
    return None


def returns_extern_struct(type_: Type) -> bool:
    return is_extern_struct(type_) or extern_option_inner(type_) is not None


def undefined(operator: str, type_: Type, loc: Loc) -> TypeCheckError:
    return TypeCheckError(
        loc,
        "undefined-operator",
        f"operator {operator} is not defined for {describe(type_)}",
    )
