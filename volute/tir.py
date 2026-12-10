"""Typed IR and elaboration (`ast.Program -> tir.Program`).

Every name, type, bound, impl coherence rule, `noa` constraint, escape set,
and pattern decision tree is settled while constructing `tir.Program`.
Structs and enums share one `DataDecl`/`DataType` representation, and value
operators are synthesized as primitive `MethodDecl` impls rather than bespoke
IR nodes. Nothing here knows about Wasm.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from typing import Literal

from . import ast, vocab
from .excepts import InternalError, UserError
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
    "AssociatedType",
    "Build",
    "Call",
    "CaseDecl",
    "Const",
    "Convert",
    "DataDecl",
    "DataType",
    "Decl",
    "Deref",
    "Expr",
    "ExternLink",
    "Field",
    "FieldDecl",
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
    "Tag",
    "TraitCall",
    "TraitDecl",
    "TraitRef",
    "Type",
    "Unreachable",
    "Var",
    "case_fields_of",
    "cases_of",
    "describe",
    "elaborate",
    "extern_option_inner",
    "free_params",
    "is_extern_struct",
    "is_place",
    "map_types",
    "match_impl",
    "resolve_trait_impl",
    "self_param_type",
    "substitute",
    "trait_bindings",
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
    return Program(
        entry=main,
        arch=arch,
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

    def project(self, type_: AssociatedType) -> Type:
        impl, args = resolve_trait_impl(self.impls_by_trait, type_.ref, type_.owner)
        return expand_associated_type(impl, type_.name, args, self.project)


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
            return fn(DataType(decl, tuple(map_types(a, fn) for a in args)))
        case PtrType(kind=kind, target=target):
            return fn(PtrType(kind, map_types(target, fn)))
        case AssociatedType(owner=owner, ref=ref):
            args = (
                None if ref.args is None else tuple(map_types(a, fn) for a in ref.args)
            )
            return fn(
                replace(
                    type_, owner=map_types(owner, fn), ref=TraitRef(ref.trait, args)
                )
            )


def substitute(
    type_: Type,
    env: Mapping[ParamType, Type],
    project: Callable[[AssociatedType], Type] | None = None,
) -> Type:
    if not env:
        return type_

    def visit(ty: Type) -> Type:
        if isinstance(ty, ParamType):
            return env.get(ty, ty)
        if project is not None and isinstance(ty, AssociatedType):
            return project(ty)
        return ty

    return map_types(type_, visit)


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
    if isinstance(pattern, ParamType) and pattern in formals:
        if pattern in bound:
            return bound if (not strict or bound[pattern] == actual) else None
        return {**bound, pattern: actual}
    pairs = type_children(pattern, actual, strict_length=strict)
    if pairs is not None:
        cur: Mapping[ParamType, Type] = bound
        for p, a in pairs:
            nxt = unify(p, a, formals, cur, strict=strict)
            if nxt is None:
                return None
            cur = nxt
        return cur
    if not strict or pattern == actual:
        return bound
    return None


def match_impl(
    impl: ImplDecl,
    receiver: Type,
    implements_fn: Callable[[Type, TraitRef], bool],
    required: TraitRef | None,
) -> tuple[Type, ...] | None:
    formals = frozenset(impl.formals)
    bound = unify(impl.target, receiver, formals, {})
    if required is not None and bound is not None:
        assert impl.ref is not None and impl.ref.trait is required.trait
        if required.args is None and impl.ref.args is not None:
            return None
        for pattern, actual in zip(
            impl.ref.arguments(impl.target), required.arguments(receiver), strict=True
        ):
            bound = unify(pattern, actual, formals, bound)
            if bound is None:
                return None
    if bound is None or any(f not in bound for f in impl.formals):
        return None
    for formal in impl.formals:
        if any(
            not implements_fn(bound[formal], ref.instantiate(bound))
            for ref in formal.bounds
        ):
            return None
    return tuple(bound[f] for f in impl.formals)


def resolve_trait_impl(
    impls_by_trait: Mapping[TraitDecl, Iterable[ImplDecl]],
    required: TraitRef,
    receiver: Type,
) -> tuple[ImplDecl, tuple[Type, ...]]:
    """Find the concrete impl of `trait` for `receiver` during specialization."""

    def implements_concrete(ty: Type, ref: TraitRef) -> bool:
        return any(
            match_impl(impl, ty, implements_concrete, ref) is not None
            for impl in impls_by_trait.get(ref.trait, ())
        )

    for impl in impls_by_trait.get(required.trait, ()):
        bindings = match_impl(impl, receiver, implements_concrete, required)
        if bindings is not None:
            return impl, bindings
    raise InternalError(
        f"missing impl of {required.describe(qualified=True)} for {describe(receiver)}"
    )


def describe(type_: Type, qualified: bool = False) -> str:
    """Spell a type as source would, or qualified by module for emitted names."""
    match type_:
        case PrimitiveType(name=name):
            return name
        case ArrayType(element=element, length=length):
            return f"[{length}]{describe(element, qualified)}"
        case SpanType(element=element):
            return f"[]{describe(element, qualified)}"
        case DataType(decl=decl, args=args):
            name = decl.qualified if qualified else decl.name
            if not args:
                return name
            spelled = ", ".join(map(partial(describe, qualified=qualified), args))
            return f"{name}<{spelled}>"
        case ParamType(name=name):
            return name
        case PtrType(kind=kind, target=target):
            return f"{PTR_PREFIXES[kind]}{describe(target, qualified)}"
        case AssociatedType(owner=owner, ref=ref, name=name):
            qualifier = f"{ref.describe(qualified)}::" if qualified or ref.args else ""
            return f"{describe(owner, qualified)}::{qualifier}{name}"


def trait_bindings(ref: TraitRef, owner: Type) -> dict[ParamType, Type]:
    return {
        ref.trait.self_param: owner,
        **dict(zip(ref.trait.formals, ref.arguments(owner), strict=True)),
    }


def case_fields_of(
    type_: DataType, tag: int, project: Callable[[AssociatedType], Type]
) -> tuple[FieldDecl, ...]:
    env = dict(zip(type_.decl.formals, type_.args, strict=True))
    return tuple(
        FieldDecl(f.name, substitute(f.type, env, project))
        for f in type_.decl.cases[tag].fields
    )


def cases_of(
    type_: DataType, project: Callable[[AssociatedType], Type]
) -> tuple[tuple[str | None, int, tuple[FieldDecl, ...]], ...]:
    return tuple(
        (case.name, case.tag, case_fields_of(type_, case.tag, project))
        for case in type_.decl.cases
    )


def is_place(expr: Expr) -> bool:
    match expr:
        case Local() | Deref():
            return True
        case Field(receiver=r):
            return (
                isinstance(r.type, DataType) and r.type.decl.is_struct and is_place(r)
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
    return isinstance(type_, DataType) and type_.decl.is_extern


def extern_option_inner(type_: Type) -> DataType | None:
    if (
        isinstance(type_, DataType)
        and type_.decl.qualified == "prelude.core.Option"
        and len(type_.args) == 1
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
    name: str | None
    tag: int
    fields: tuple[FieldDecl, ...]


@dataclass(eq=False)
class DataDecl:
    name: str
    module: Module
    loc: Loc
    is_extern: bool = False
    formals: tuple[ParamType, ...] = ()
    cases: tuple[CaseDecl, ...] = ()

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"

    @property
    def is_struct(self) -> bool:
        return len(self.cases) == 1 and self.cases[0].name is None

    @property
    def is_enum(self) -> bool:
        return not self.is_extern and not self.is_struct

    def case_by_name(self, name: str | None) -> CaseDecl | None:
        for case in self.cases:
            if case.name == name:
                return case
        return None


@dataclass(eq=False)
class TraitDecl:
    name: str
    module: Module
    loc: Loc
    associated_types: dict[str, Loc]
    formals: tuple[ParamType, ...] = ()
    supers: tuple[TraitRef, ...] = ()
    self_param: ParamType = field(init=False)
    methods: dict[str, MethodDecl] = field(default_factory=dict)

    @property
    def qualified(self) -> str:
        return f"{self.module.name}.{self.name}"

    @property
    def arithmetic(self) -> bool:
        return (
            self.module.name == "prelude.core" and self.name in vocab.ARITHMETIC_TRAITS
        )


@dataclass(frozen=True)
class TraitRef:
    trait: TraitDecl
    # Omitted arguments select the same-type arithmetic contract.
    args: tuple[Type, ...] | None = ()

    def arguments(self, owner: Type) -> tuple[Type, ...]:
        return (owner,) if self.args is None else self.args

    def instantiate(
        self,
        env: Mapping[ParamType, Type],
        project: Callable[[AssociatedType], Type] | None = None,
    ) -> TraitRef:
        if self.args is None or not env:
            return self
        return TraitRef(
            self.trait, tuple(substitute(a, env, project) for a in self.args)
        )

    def describe(self, qualified: bool = False) -> str:
        name = self.trait.qualified if qualified else self.trait.name
        if not self.args:
            return name
        return f"{name}<{', '.join(describe(a, qualified) for a in self.args)}>"


@dataclass(eq=False)
class ImplDecl:
    module: Module
    loc: Loc
    formals: tuple[ParamType, ...]
    target: Type
    ref: TraitRef | None
    methods: dict[str, MethodDecl] = field(default_factory=dict)
    associated_types: dict[str, Type] = field(default_factory=dict)

    @property
    def trait(self) -> TraitDecl | None:
        return self.ref.trait if self.ref is not None else None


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
    formals: tuple[ParamType, ...]
    self_kind: vocab.SelfKind | None
    self_type: Type
    params: tuple[tuple[str, Type], ...]
    result: Type
    noa: bool = False
    body: MethodBody = None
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
    args: tuple[Type, ...] = ()


@dataclass(frozen=True)
class ArrayType:
    element: Type
    length: int


@dataclass(frozen=True)
class SpanType:
    element: Type


@dataclass(frozen=True)
class PtrType:
    kind: vocab.PtrKind
    target: Type


@dataclass(eq=False)
class ParamType:
    """A rigid type parameter; compared by identity across declarations."""

    name: str
    bounds: tuple[TraitRef, ...] = ()

    def promise(self, required: TraitRef) -> TraitRef | None:
        provided = None
        for ref in self.bounds:
            if ref.trait is not required.trait or ref.arguments(
                self
            ) != required.arguments(self):
                continue
            if ref.args is None:
                return ref
            if required.args is not None:
                provided = ref
        return provided


@dataclass(frozen=True)
class AssociatedType:
    owner: Type
    ref: TraitRef
    name: str
    loc: Loc = field(compare=False)


type Type = (
    PrimitiveType
    | DataType
    | ArrayType
    | SpanType
    | PtrType
    | ParamType
    | AssociatedType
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
    impl_args: tuple[Type, ...]
    method_args: tuple[Type, ...]
    receiver: Expr | None
    arguments: tuple[Expr, ...]
    type: Type


@dataclass(frozen=True)
class TraitCall:
    ref: TraitRef
    method: str
    receiver_type: Type
    method_args: tuple[Type, ...]
    receiver: Expr | None
    arguments: tuple[Expr, ...]
    type: Type


type Expr = (
    Const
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


@dataclass
class Elaborator:
    program: ast.Program
    arch: vocab.Arch = "wasm32"
    modules: dict[str, Module] = field(default_factory=dict)
    datas: list[tuple[DataDecl, ast.Data]] = field(default_factory=list)
    traits: list[tuple[TraitDecl, ast.Trait]] = field(default_factory=list)
    impl_nodes: list[tuple[ImplDecl, ast.Impl]] = field(default_factory=list)
    impls: list[ImplDecl] = field(default_factory=list)
    impls_by_trait: dict[TraitDecl, list[ImplDecl]] = field(default_factory=dict)
    type_defs: dict[ImplDecl, dict[str, ast.AssociatedTypeDef]] = field(
        default_factory=dict
    )
    resolving_type_defs: set[tuple[ImplDecl, str]] = field(default_factory=set)
    ast_defs: dict[MethodDecl, ast.Def] = field(default_factory=dict)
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

    def _shell(self, node: ast.Data | ast.Trait, module: Module) -> Decl:
        check_type_name(node.name, node.loc)
        match node:
            case ast.Data():
                decl = DataDecl(node.name, module, node.loc, is_extern=node.is_extern)
                self.datas.append((decl, node))
                return decl
            case ast.Trait():
                associated = unique_map(
                    ((t.name, t.loc, t.loc) for t in node.associated_types),
                    "associated type",
                )
                for name, loc in associated.items():
                    check_type_name(name, loc)
                decl = TraitDecl(node.name, module, node.loc, associated)
                self.traits.append((decl, node))
                return decl

    def resolve_supertraits(self) -> None:
        for decl, node in (*self.datas, *self.traits):
            decl.formals = self._declare_formals(node.formals, decl.module)
        direct: dict[TraitDecl, tuple[TraitRef, ...]] = {}
        for trait, node in self.traits:
            for sup in node.supers:
                if isinstance(sup, ast.IdType) and sup.arguments:
                    raise UserError(
                        sup.loc, "not-a-trait", "supertraits take no type arguments"
                    )
            direct[trait] = tuple(
                self.trait_ref(s, trait.module.visible, check_bounds=False)
                for s in node.supers
            )
        for trait, _ in self.traits:
            found: dict[TraitRef, None] = {}
            pending = list(direct[trait])
            while pending:
                sup = pending.pop()
                if sup.trait is not trait and sup not in found:
                    found[sup] = None
                    pending.extend(direct[sup.trait])
            trait.supers = tuple(found)
            trait.self_param = ParamType(
                "Self", (TraitRef(trait, trait.formals), *trait.supers)
            )
        for decl, node in (*self.datas, *self.traits):
            self._resolve_formal_bounds(
                decl.formals, node.formals, type_scope(decl.module, decl.formals)
            )

    def _declare_formals(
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
                raise UserError(
                    f.loc,
                    "duplicate-name",
                    f"{f.name} already names a type here; a type parameter"
                    " cannot take its name",
                )
            result.append(ParamType(f.name))
        return tuple(result)

    def _resolve_formal_bounds(
        self,
        formals: tuple[ParamType, ...],
        nodes: tuple[ast.Formal, ...],
        scope: Mapping[str, Type | Decl],
    ) -> None:
        for formal, node in zip(formals, nodes, strict=True):
            refs = (self.trait_ref(n, scope, check_bounds=False) for n in node.bounds)
            formal.bounds = tuple(
                dict.fromkeys(r for ref in refs for r in (ref, *ref.trait.supers))
            )

    def trait_ref(
        self,
        node: ast.TypeNode,
        scope: Mapping[str, Type | Decl],
        *,
        check_bounds: bool,
    ) -> TraitRef:
        trait = trait_named(node, scope)
        assert isinstance(node, ast.IdType)
        if not node.arguments and trait.arithmetic:
            return TraitRef(trait, None)
        if len(node.arguments) != len(trait.formals):
            raise UserError(
                node.loc,
                "type-argument-count",
                f"{trait.name} expects {len(trait.formals)} type arguments",
            )
        args = tuple(
            self._resolve(a, scope, check_bounds=check_bounds) for a in node.arguments
        )
        if check_bounds:
            self.check_bounds(trait.formals, args, node.loc)
        return TraitRef(trait, args)

    def declare_impls(self) -> None:
        trait_defs = {
            trait: unique_map(((d.name, d.loc, d) for d in node.body), "method")
            for trait, node in self.traits
        }
        groups: dict[Decl, list[ImplDecl]] = {
            d: [] for d in (*(s for s, _ in self.datas), *(tr for tr, _ in self.traits))
        }
        builtin_impls: list[ImplDecl] = []

        self._synthesize_primitive_impls(groups)

        for name, file in self.program.modules.items():
            module = self.modules[name]
            for node in file.definitions:
                if not isinstance(node, ast.Impl):
                    continue
                impl = self._declare_impl(node, module, trait_defs)
                self._record_impl(impl)
                self.impl_nodes.append((impl, node))
                if impl.trait is not None:
                    groups[impl.trait].append(impl)
                elif isinstance(node.type, ast.IdType):
                    groups[module.visible[node.type.name]].append(impl)
                else:
                    builtin_impls.append(impl)

        for module in self.modules.values():
            for impl in builtin_impls:
                add_module_impl(module, impl)
            for decl in dict.fromkeys(module.visible.values()):
                for impl in groups[decl]:
                    add_module_impl(module, impl)

    def _record_impl(self, impl: ImplDecl) -> None:
        self.impls.append(impl)
        if impl.trait is not None:
            self.impls_by_trait.setdefault(impl.trait, []).append(impl)

    def _synthesize_primitive_impls(self, groups: dict[Decl, list[ImplDecl]]) -> None:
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
        ) -> None:
            target = PrimitiveType(prim)
            ref = TraitRef(trait, None if trait.arithmetic else ())
            impl = ImplDecl(core, trait.loc, (), target, ref)
            if trait.arithmetic:
                impl.associated_types["Output"] = target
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
            self._record_impl(impl)
            groups[trait].append(impl)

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

    def _declare_impl(
        self,
        node: ast.Impl,
        module: Module,
        trait_defs: Mapping[TraitDecl, Mapping[str, ast.Def]],
    ) -> ImplDecl:
        defs = self._check_impl_defs(node.defs, module, bool(node.formals))
        formals = self._declare_formals(node.formals, module)
        scope = type_scope(module, formals)
        self._resolve_formal_bounds(formals, node.formals, scope)
        ref = (
            None
            if node.trait is None
            else self.trait_ref(node.trait, scope, check_bounds=False)
        )
        trait = ref.trait if ref is not None else None
        head = (
            module.visible.get(node.type.name)
            if isinstance(node.type, ast.IdType)
            else None
        )
        is_builtin_type = isinstance(
            node.type, ast.ArrayType | ast.SpanType | ast.PtrType | ast.PrimitiveType
        )
        owns_type = isinstance(head, DataDecl) and head.module is module
        owns_trait = trait is not None and trait.module is module
        owns_arg = ref is not None and any(
            isinstance(arg, DataType) and arg.decl.module is module
            for arg in ref.args or ()
        )
        if not (
            owns_type
            or owns_trait
            or owns_arg
            or (is_prelude(module.name) and is_builtin_type)
        ):
            raise UserError(
                node.loc,
                "orphan-impl",
                "an impl belongs in the module of its trait, type, or a trait argument",
            )
        if trait is not None:
            members = trait_defs[trait]
            for d in defs.values():
                if d.name not in members:
                    raise UserError(
                        d.loc,
                        "not-a-trait-method",
                        f"{d.name} is not a method of {trait.name}",
                    )
                if members[d.name].body is not None:
                    raise UserError(
                        d.loc,
                        "override",
                        f"{d.name} would override {trait.name}::{d.name}",
                    )
            for m_name, member in members.items():
                if member.body is None and m_name not in defs:
                    raise UserError(
                        node.loc,
                        "missing-implementation",
                        f"this impl does not define {m_name}",
                    )
        target = self._resolve(node.type, scope, check_bounds=False)
        used = free_params(target)
        if ref is not None:
            for arg in ref.arguments(target):
                used |= free_params(arg)
        for formal, f_node in zip(formals, node.formals, strict=True):
            if formal not in used:
                raise UserError(
                    f_node.loc,
                    "unconstrained-type-parameter",
                    f"{f_node.name} does not appear in the impl's type or trait arguments",
                )
        associated = unique_map(
            ((t.name, t.loc, t) for t in node.associated_types), "associated type"
        )
        members = {} if trait is None else trait.associated_types
        for name, member in associated.items():
            if name not in members:
                raise UserError(
                    member.loc,
                    "not-an-associated-type",
                    f"{name} is not an associated type of this impl's trait",
                )
        impl = ImplDecl(module, node.loc, formals, target, ref)
        if ref is not None and ref.args is None and "Output" not in associated:
            impl.associated_types["Output"] = target
        for name in members:
            if name not in associated and name not in impl.associated_types:
                raise UserError(
                    node.loc,
                    "missing-implementation",
                    f"this impl does not define associated type {name}",
                )
        if associated:
            self.type_defs[impl] = associated
        return impl

    def resolve_declarations(self) -> None:
        # All impl targets now exist, so `implements()` works and bounds can be checked.
        for decl, _ in (*self.datas, *self.traits):
            self._check_formal_bounds(decl.formals, decl.loc)
        for impl, node in self.impl_nodes:
            self._check_formal_bounds(impl.formals, impl.loc)
            self._check_type_bounds(impl.target, node.type.loc)
            if impl.ref is not None and node.trait is not None:
                args = impl.ref.arguments(impl.target)
                for arg in args:
                    self._check_type_bounds(arg, node.trait.loc)
                self.check_bounds(impl.ref.trait.formals, args, node.trait.loc)
        registered_by_trait: dict[TraitDecl, list[ImplDecl]] = {}
        for impl in self.impls:
            if impl.trait is None:
                continue
            for sup in impl.trait.supers:
                if not self.implements(impl.target, sup):
                    raise UserError(
                        impl.loc,
                        "unsatisfied-bound",
                        f"{describe(impl.target)} implements {impl.trait.name}"
                        f" but not {sup.describe()}, which it requires",
                    )
            self._register_impl(impl, registered_by_trait.setdefault(impl.trait, []))
        for impl, members in self.type_defs.items():
            for name in members:
                self._resolve_associated_type(impl, name)
        for decl, node in self.datas:
            scope = type_scope(decl.module, decl.formals)
            if node.is_extern:
                decl.cases = ()
            elif len(node.cases) == 1 and node.cases[0].name is None:
                fields = self._resolve_fields(node.cases[0].fields, scope)
                decl.cases = (CaseDecl(None, 0, fields),)
            else:
                unique_cases = unique_map(
                    ((c.name or "", c.loc, c) for c in node.cases), "case"
                )
                decl.cases = tuple(
                    CaseDecl(c.name, tag, self._resolve_fields(c.fields, scope))
                    for tag, c in enumerate(unique_cases.values())
                )
        for trait, node in self.traits:
            scope = type_scope(trait.module, trait.formals, trait.self_param)
            outer = frozenset(f.name for f in trait.formals)
            for d in node.body:
                method = self._resolve_method(
                    d, trait.module, trait, trait.self_param, scope, outer
                )
                trait.methods[d.name] = method
                self.ast_defs[method] = d
        for impl, node in self.impl_nodes:
            outer = frozenset(f.name for f in impl.formals)
            scope = type_scope(impl.module, impl.formals, impl.target)
            for d in node.defs:
                method = self._resolve_method(
                    d, impl.module, impl, impl.target, scope, outer
                )
                impl.methods[d.name] = method
                self.ast_defs[method] = d
                if impl.trait is not None:
                    self._check_impl_signature(impl, method, impl.trait.methods[d.name])
        registered_inherent: list[ImplDecl] = []
        for impl in self.impls:
            if impl.trait is None:
                self._register_impl(impl, registered_inherent)

    def _resolve_associated_type(self, impl: ImplDecl, name: str) -> None:
        if name in impl.associated_types:
            return
        key = (impl, name)
        member = self.type_defs[impl][name]
        if key in self.resolving_type_defs:
            raise UserError(
                member.loc, "associated-type-cycle", f"{name} depends on itself"
            )
        self.resolving_type_defs.add(key)
        try:
            scope = type_scope(impl.module, impl.formals, impl.target)
            value = self.resolve(member.value, scope)
            if (
                impl.ref is not None
                and impl.ref.args is None
                and name == "Output"
                and value != impl.target
            ):
                raise UserError(
                    member.loc,
                    "signature-mismatch",
                    "a bare arithmetic impl must return Self",
                )
            impl.associated_types[name] = value
        finally:
            self.resolving_type_defs.discard(key)

    def _resolve_fields(
        self, fields: tuple[ast.Param, ...], scope: Mapping[str, Type | Decl]
    ) -> tuple[FieldDecl, ...]:
        resolved = unique_map(
            ((p.name, p.loc, self.resolve(p.type, scope)) for p in fields), "field"
        )
        return tuple(FieldDecl(name, ty) for name, ty in resolved.items())

    def _impls_overlap(self, earlier: ImplDecl, later: ImplDecl) -> bool:
        formals = frozenset((*earlier.formals, *later.formals))
        pairs = [(earlier.target, later.target)]
        if earlier.ref is not None and later.ref is not None:
            pairs.extend(
                zip(
                    earlier.ref.arguments(earlier.target),
                    later.ref.arguments(later.target),
                    strict=True,
                )
            )
        sub = unify_symmetric(pairs, formals)
        if sub is None:
            return False
        for formal in (*earlier.formals, *later.formals):
            resolved = sub.get(formal, formal)
            if free_params(resolved) & formals:
                continue
            for ref in formal.bounds:
                obligation = ref.instantiate(sub)
                if any(free_params(a) & formals for a in obligation.args or ()):
                    continue
                if not self.implements(resolved, obligation):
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
            assert later.ref is not None
            raise UserError(
                later.loc,
                "overlapping-impls",
                f"this impl of {later.ref.describe()} for {describe(later.target)}"
                f" overlaps the one at {place}",
            )
        bucket.append(later)

    def _resolve_method(
        self,
        node: ast.Def,
        module: Module,
        owner: ImplDecl | TraitDecl,
        self_type: Type,
        outer_scope: Mapping[str, Type | Decl],
        forbidden: frozenset[str],
    ) -> MethodDecl:
        formals = self._declare_formals(node.formals, module, forbidden)
        scope = {**outer_scope, **{f.name: f for f in formals}}
        self._resolve_formal_bounds(formals, node.formals, scope)
        self._check_formal_bounds(formals, node.loc)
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
        ref = impl.ref
        assert ref is not None
        ok = (
            written.self_kind == required.self_kind
            and (written.noa or not required.noa)
            and len(written.formals) == len(required.formals)
            and len(written.params) == len(required.params)
        )
        env_display = trait_bindings(ref, impl.target)
        if ok:
            env = {
                **env_display,
                **dict(zip(required.formals, written.formals, strict=True)),
            }
            req_params = tuple(
                substitute(ty, env, self.project) for _, ty in required.params
            )
            req_result = substitute(required.result, env, self.project)
            ok = (
                tuple(ty for _, ty in written.params) == req_params
                and written.result == req_result
                and all(
                    frozenset(w.bounds)
                    == frozenset(b.instantiate(env, self.project) for b in r.bounds)
                    for w, r in zip(written.formals, required.formals, strict=True)
                )
            )
        if ok:
            return
        self_prefix = (
            () if required.self_kind is None else (SELF_SPELLING[required.self_kind],)
        )
        spelled = ", ".join(
            (
                *self_prefix,
                *(
                    describe(substitute(ty, env_display, self.project))
                    for _, ty in required.params
                ),
            )
        )
        result = describe(substitute(required.result, env_display, self.project))
        noa_part = " noa" if required.noa else ""
        raise UserError(
            written.loc,
            "signature-mismatch",
            f"{written.name} must take ({spelled}){noa_part} -> {result}"
            f" to implement {ref.describe()}",
        )

    def elaborate_bodies(self) -> None:
        for method, ast_def in self.ast_defs.items():
            if ast_def.body is None:
                continue
            owner = method.owner
            outer_formals = owner.formals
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

    def resolve_entry(self, entry: str) -> MethodDecl:
        module = self.modules[self.program.entry]
        file = self.program.modules[self.program.entry]
        decl = module.visible.get(entry)
        if (
            not isinstance(decl, DataDecl)
            or not decl.is_struct
            or decl.module is not module
            or decl.formals
        ):
            raise UserError(
                file.loc, "invalid-entry", "entry point must be a non-generic struct"
            )
        found = self.lookup(DataType(decl), "main", decl.loc, module)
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
        arc = self.modules["prelude.arc"].visible["Arc"]
        for impl in self.impls:
            if (
                impl.trait is None
                and isinstance(impl.target, DataType)
                and impl.target.decl is arc
            ):
                return impl
        raise InternalError("prelude.arc.Arc inherent impl is missing")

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
            case ast.SpanType(element=element):
                return SpanType(
                    self._resolve(element, scope, check_bounds=check_bounds)
                )
            case ast.ArrayType(element=element, length=length):
                elem = self._resolve(element, scope, check_bounds=check_bounds)
                if not 0 <= length < (1 << (vocab.ptr_bits(self.arch) - 1)):
                    raise UserError(
                        node.loc,
                        "array-too-long",
                        f"an array cannot hold {length} values",
                    )
                return ArrayType(elem, length)
            case ast.PtrType(kind=kind, target=target):
                return PtrType(
                    kind, self._resolve(target, scope, check_bounds=check_bounds)
                )
            case ast.IdType(name=name, arguments=arguments):
                if name not in scope:
                    raise UserError(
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
            case ast.AssociatedType():
                if not check_bounds:
                    raise UserError(
                        node.loc,
                        "associated-type-in-impl-target",
                        "an associated type cannot appear in an impl's target",
                    )
                return self._resolve_projection(node, scope)

    def _resolve_projection(
        self, node: ast.AssociatedType, scope: Mapping[str, Type | Decl]
    ) -> Type:
        owner = self.resolve(node.owner, scope)
        if node.trait is not None:
            candidates = (self.trait_ref(node.trait, scope, check_bounds=True),)
        else:
            bounds = owner.bounds if isinstance(owner, ParamType) else ()
            candidates = tuple(
                dict.fromkeys(
                    (
                        *bounds,
                        *(
                            TraitRef(t)
                            for t in scope.values()
                            if isinstance(t, TraitDecl) and not t.formals
                        ),
                    )
                )
            )
        applicable = list(
            dict.fromkeys(
                TraitRef(ref.trait, ref.arguments(owner))
                for ref in candidates
                if node.name in ref.trait.associated_types
                and self.implements(owner, ref)
            )
        )
        if not applicable:
            raise UserError(
                node.loc,
                "not-an-associated-type",
                f"{describe(owner)} has no associated type {node.name}",
            )
        if len(applicable) > 1:
            names = ", ".join(ref.describe() for ref in applicable)
            raise UserError(
                node.loc,
                "ambiguous-associated-type",
                f"{describe(owner)}::{node.name} is ambiguous between {names}",
            )
        return self.project(AssociatedType(owner, applicable[0], node.name, node.loc))

    def project(self, type_: AssociatedType) -> Type:
        owner, ref = type_.owner, type_.ref
        if (
            isinstance(owner, ParamType)
            and (promised := owner.promise(ref)) is not None
        ):
            return owner if promised.args is None and type_.name == "Output" else type_
        for impl in self.impls_by_trait.get(ref.trait, ()):
            args = self.match_impl(impl, owner, ref)
            if args is not None:
                self._resolve_associated_type(impl, type_.name)
                return expand_associated_type(impl, type_.name, args, self.project)
        if isinstance(owner, ParamType):
            # A partial substitution can bind operands before it binds their owner.
            return type_
        raise InternalError(
            f"cannot resolve {describe(type_, qualified=True)}", type_.loc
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
            case DataDecl():
                if len(args) != len(found.formals):
                    raise UserError(
                        loc,
                        "type-argument-count",
                        f"{name} expects {len(found.formals)} type arguments",
                    )
                if check_bounds:
                    self.check_bounds(found.formals, args, loc)
                return DataType(found, args)
            case TraitDecl():
                raise UserError(loc, "trait-as-type", f"{name} is a trait, not a type")
            case _ if args:
                raise UserError(
                    loc, "type-argument-count", f"{name} takes no type arguments"
                )
            case _:
                return found

    def _check_type_bounds(self, type_: Type, loc: Loc) -> None:
        def visit(ty: Type) -> Type:
            if isinstance(ty, DataType):
                self.check_bounds(ty.decl.formals, ty.args, loc)
            return ty

        map_types(type_, visit)

    def _check_formal_bounds(self, formals: tuple[ParamType, ...], loc: Loc) -> None:
        for formal in formals:
            for ref in formal.bounds:
                args = ref.arguments(formal)
                for arg in args:
                    self._check_type_bounds(arg, loc)
                self.check_bounds(ref.trait.formals, args, loc)

    def check_bounds(
        self,
        formals: tuple[ParamType, ...],
        args: tuple[Type, ...],
        loc: Loc,
        outer: Mapping[ParamType, Type] | None = None,
    ) -> None:
        bindings = dict(zip(formals, args, strict=True))
        env = {**(outer or {}), **bindings}
        for formal, arg in bindings.items():
            for bound in formal.bounds:
                ref = bound.instantiate(env, self.project)
                if not self.implements(arg, ref):
                    raise UserError(
                        loc,
                        "unsatisfied-bound",
                        f"{describe(arg)} does not implement {ref.describe()},"
                        f" which {formal.name} requires",
                    )

    def implements(self, type_: Type, ref: TraitRef) -> bool:
        if isinstance(type_, ParamType) and type_.promise(ref) is not None:
            return True
        key = (type_, ref)
        if key in self.proving:
            raise UserError(
                ref.trait.loc,
                "bound-cycle",
                f"whether {describe(type_)} implements {ref.describe()} depends on itself",
            )
        self.proving.add(key)
        try:
            return any(
                self.match_impl(impl, type_, ref) is not None
                for impl in self.impls_by_trait.get(ref.trait, ())
            )
        finally:
            self.proving.discard(key)

    def match_impl(
        self, impl: ImplDecl, receiver: Type, ref: TraitRef | None
    ) -> tuple[Type, ...] | None:
        return match_impl(impl, receiver, self.implements, ref)

    def arithmetic_operands(
        self, trait: TraitDecl, operand: Type, *, right: bool = False
    ) -> tuple[Type, ...]:
        found: dict[Type, None] = {}
        if not right and isinstance(operand, ParamType):
            for ref in operand.bounds:
                if ref.trait is trait:
                    found[ref.arguments(operand)[0]] = None
        for impl in self.impls_by_trait.get(trait, ()):
            assert impl.ref is not None
            formals = frozenset(impl.formals)
            (rhs,) = impl.ref.arguments(impl.target)
            known, unknown = (rhs, impl.target) if right else (impl.target, rhs)
            env = unify(known, operand, formals, {})
            if env is None:
                continue
            if free_params(unknown) & formals <= env.keys():
                inferred = substitute(unknown, env)
                left, right_type = (inferred, operand) if right else (operand, inferred)
                if (
                    self.match_impl(impl, left, TraitRef(trait, (right_type,)))
                    is not None
                ):
                    found[inferred] = None
        return tuple(found)

    def lookup(
        self,
        receiver: Type,
        name: str,
        loc: Loc,
        module: Module,
        only: TraitRef | None = None,
    ) -> LookupHit | None:
        tiers: tuple[tuple[bool, Iterable[ImplDecl]], ...]
        if only is not None:
            tiers = ((True, module.trait_impls.get(only.trait, ())),)
        else:
            all_trait = (
                impl for bucket in module.trait_impls.values() for impl in bucket
            )
            tiers = ((False, module.inherent_impls), (True, all_trait))
        for is_trait, candidates in tiers:
            found: list[LookupHit] = []
            for impl in candidates:
                trait = impl.trait
                method = impl.methods.get(name) or (
                    trait.methods.get(name) if trait is not None else None
                )
                if method is None:
                    continue
                ref = self._lookup_trait_ref(trait, only) if trait is not None else None
                if trait is not None and ref is None:
                    continue
                bindings = self.match_impl(impl, receiver, ref)
                if bindings is not None:
                    found.append(ResolvedCall(method, impl, bindings))
            if is_trait and isinstance(receiver, ParamType):
                promised: list[BoundCall] = []
                for trait in dict.fromkeys(r.trait for r in receiver.bounds):
                    ref = self._lookup_trait_ref(trait, only)
                    if (
                        ref is not None
                        and name in trait.methods
                        and (proof := receiver.promise(ref)) is not None
                    ):
                        promised.append(BoundCall(proof, trait.methods[name]))
                covered = {p.ref.trait for p in promised}
                found = [
                    hit
                    for hit in found
                    if not (isinstance(hit, ResolvedCall) and hit.impl.trait in covered)
                ]
                found.extend(promised)
            if len(found) > 1:
                places = ", ".join(hit_place(h) for h in found)
                raise UserError(
                    loc,
                    "ambiguous-method",
                    f"{describe(receiver)}::{name} is ambiguous: {places}",
                )
            if found:
                return found[0]
        return None

    def _lookup_trait_ref(
        self, trait: TraitDecl, only: TraitRef | None
    ) -> TraitRef | None:
        if only is not None:
            return only if trait is only.trait else None
        if trait.arithmetic:
            return TraitRef(trait, None)
        return None if trait.formals else TraitRef(trait)

    def text_type(self) -> DataType:
        decl = self.modules["prelude.text"].visible["Text"]
        assert isinstance(decl, DataDecl)
        return DataType(decl)

    def partial_eq_trait(self) -> TraitDecl:
        decl = self.modules["prelude.core"].visible["PartialEq"]
        assert isinstance(decl, TraitDecl)
        return decl


@dataclass(frozen=True)
class ResolvedCall:
    method: MethodDecl
    impl: ImplDecl
    impl_args: tuple[Type, ...]


@dataclass(frozen=True)
class BoundCall:
    ref: TraitRef
    method: MethodDecl


type LookupHit = ResolvedCall | BoundCall


def hit_place(hit: LookupHit) -> str:
    return (
        hit.impl.loc.as_link()
        if isinstance(hit, ResolvedCall)
        else hit.ref.trait.loc.as_link()
    )


def add_module_impl(module: Module, impl: ImplDecl) -> None:
    if impl.trait is None:
        module.inherent_impls.append(impl)
    else:
        module.trait_impls.setdefault(impl.trait, []).append(impl)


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
        err_id: Literal[
            "invalid-conversion", "receiver-mismatch"
        ] = "invalid-conversion",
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
        err_id: Literal[
            "invalid-conversion", "receiver-mismatch"
        ] = "invalid-conversion",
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
        return self.elaborator.resolve(node, self.types)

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
                return self.make_addr_of(self.expr(operand, inner_expected), node.loc)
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
                return self.index(node)
            case ast.ArrayExpr():
                return self.array(node, expected)
            case ast.BuildExpr():
                return self.build(node, expected)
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

    def assign(self, node: ast.AssignExpr) -> Set:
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
        return Array(elements, ArrayType(element, len(elements)))

    def build(self, node: ast.BuildExpr, expected: Type | None) -> Build:
        decl = self._lookup_type(node.type.name, node.type.loc)
        if node.case is None:
            if not isinstance(decl, DataDecl) or (
                not decl.is_struct and not decl.is_extern
            ):
                raise UserError(
                    node.loc, "not-a-struct", "only a struct can be constructed"
                )
            if decl.is_extern:
                raise UserError(
                    node.loc,
                    "extern-struct-construction",
                    f"extern struct {decl.name} cannot be constructed directly",
                )
            case = decl.cases[0]
            mismatch_msg = "construction must give exactly the declared fields"
        else:
            if not isinstance(decl, DataDecl) or not decl.is_enum:
                raise UserError(
                    node.loc, "not-an-enum", f"{node.type.name} is not an enum"
                )
            found = decl.case_by_name(node.case)
            if found is None:
                raise UserError(
                    node.loc,
                    "missing-case",
                    f"{node.type.name} has no case {node.case}",
                )
            case = found
            field_names = ", ".join(f.name for f in case.fields) or "none"
            mismatch_msg = (
                f"{node.case} is built from exactly its fields: {field_names}"
            )

        declared = {f.name: f.type for f in case.fields}
        provided = unique_map(((f.name, f.loc, f.value) for f in node.fields), "field")
        if set(provided) != set(declared):
            raise UserError(node.loc, "field-mismatch", mismatch_msg)
        params = tuple(declared[name] for name in provided)
        _, values, ty = self.instantiate(
            decl.formals,
            params,
            DataType(decl, decl.formals),
            node.type.arguments,
            tuple(provided.values()),
            expected,
            node.loc,
            decl.name,
        )
        assert isinstance(ty, DataType)
        slot_by_name = {f.name: i for i, f in enumerate(case.fields)}
        fields = tuple(
            (slot_by_name[name], val)
            for name, val in zip(provided, values, strict=True)
        )
        return Build(case.tag, fields, ty)

    def dot(self, node: ast.DotExpr) -> Field:
        receiver = auto_deref(self.expr(node.receiver))
        if isinstance(receiver.type, DataType) and receiver.type.decl.is_struct:
            fields = case_fields_of(receiver.type, 0, self.elaborator.project)
            for index, f in enumerate(fields):
                if f.name == node.member:
                    return Field(receiver, 0, index, f.type)
        raise UserError(
            node.loc,
            "missing-field",
            f"{describe(receiver.type)} has no field {node.member!r}",
        )

    def index(self, node: ast.IndexExpr) -> Index:
        receiver = auto_deref(self.expr(node.receiver))
        index = self.check(node.index, USIZE)
        if not isinstance(receiver.type, ArrayType | SpanType):
            raise UserError(
                node.loc, "not-an-array", f"{describe(receiver.type)} is not an array"
            )
        return Index(receiver, index, receiver.type.element)

    def static_call(
        self, node: ast.StaticMethodCallExpr, expected: Type | None
    ) -> Expr:
        named = self.types.get(node.receiver.name)
        if isinstance(named, TraitDecl):
            return self.call_through_trait(named, node, expected)
        owner = self.resolve(node.receiver)
        hit = self.elaborator.lookup(owner, node.method, node.loc, self.module)
        if len(node.arguments) == 2 and not node.type_arguments:
            trait = self._arithmetic_trait(node.method, hit)
            if trait is not None:
                left, right = node.arguments
                receiver = self.expr(left, owner)
                while (
                    receiver.type != owner
                    and (inner := deref_target(receiver.type)) is not None
                ):
                    receiver = Deref(receiver, inner)
                receiver = self.coerce(receiver, owner, left.loc)
                return self._call_arithmetic(trait, receiver, right, node.loc)
        if hit is None:
            raise UserError(
                node.loc,
                "missing-method",
                f"{describe(owner)} has no method {node.method!r}",
            )
        if hit.method.self_kind is None:
            return self._finish_call(
                hit,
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
            hit, owner, recv, node.arguments[0].loc, node.loc
        )
        return self._finish_call(
            hit,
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
        if not node.arguments:
            raise UserError(
                node.loc,
                "receiver-mismatch",
                f"write {trait.name}::{node.method}(value, ...) to call the"
                " trait's method on a value",
            )
        if (
            trait.arithmetic
            and node.method == vocab.ARITHMETIC_TRAITS[trait.name]
            and not node.receiver.arguments
            and not node.type_arguments
            and len(node.arguments) == 2
        ):
            left, right = node.arguments
            if is_numeric_literal(left) and not is_numeric_literal(right):
                rhs = self.expr(right, expected)
                hints = self.elaborator.arithmetic_operands(trait, rhs.type, right=True)
                receiver = self.expr(left, arithmetic_hint(left, rhs.type, hints))
                return self._call_arithmetic(trait, receiver, right, node.loc, rhs)
            receiver = self.expr(left, expected)
            return self._call_arithmetic(trait, receiver, right, node.loc)
        ref = self.elaborator.trait_ref(node.receiver, self.types, check_bounds=True)
        trait_method = trait.methods.get(node.method)
        self_hint = (
            expected
            if trait_method is not None
            and expected is not None
            and trait_method.result == trait.self_param
            else None
        )
        # Bidirectional literal inference for binary `(self, Self)` methods like `1 + x` or `1 < x`.
        if (
            trait_method is not None
            and len(node.arguments) == 2
            and len(trait_method.params) == 1
            and trait_method.params[0][1] == trait.self_param
            and is_numeric_literal(node.arguments[0])
            and not is_numeric_literal(node.arguments[1])
        ):
            rhs = self.expr(node.arguments[1], self_hint)
            receiver = self.check(node.arguments[0], rhs.type)
            resolved = self._resolve_receiver(
                receiver.type, receiver, node.method, node.loc, ref
            )
            if resolved is None:
                raise UserError(
                    node.loc,
                    "unsatisfied-bound",
                    f"{describe(receiver.type)} does not implement {trait.name}",
                )
            hit, hit_owner, hit_recv = resolved
            return self._finish_checked_call(
                hit, hit_owner, hit_recv, (), (rhs,), node.loc
            )
        receiver = self.expr(node.arguments[0], self_hint)
        return self._lookup_and_call(
            receiver.type,
            receiver,
            node.method,
            node.type_arguments,
            node.arguments[1:],
            expected,
            node.loc,
            ref,
        )

    def _call_arithmetic(
        self,
        trait: TraitDecl,
        receiver: Expr,
        argument: ast.ExprNode,
        loc: Loc,
        rhs: Expr | None = None,
    ) -> Expr:
        name = vocab.ARITHMETIC_TRAITS[trait.name]
        owner = auto_deref(receiver).type
        if rhs is None:
            hint = None
            current = receiver.type
            while True:
                hints = self.elaborator.arithmetic_operands(trait, current)
                if hints or (inner := deref_target(current)) is None:
                    hint = arithmetic_hint(argument, current, hints)
                    break
                current = inner
            rhs = self.expr(argument, hint)
            if rhs.type == NEVER and hint is not None:
                rhs = self.coerce(rhs, hint, argument.loc)
        ref = TraitRef(trait, (rhs.type,))
        resolved = self._resolve_receiver(receiver.type, receiver, name, loc, ref)
        if resolved is None:
            if self.elaborator.implements(owner, TraitRef(trait, None)):
                self.coerce(rhs, owner, argument.loc)
            raise UserError(
                loc,
                "unsatisfied-bound",
                f"{describe(owner)} does not implement {ref.describe()}",
            )
        hit, hit_owner, adapted = resolved
        return self._finish_checked_call(hit, hit_owner, adapted, (), (rhs,), loc)

    def _arithmetic_trait(self, name: str, hit: LookupHit | None) -> TraitDecl | None:
        if hit is not None:
            ref = hit.ref if isinstance(hit, BoundCall) else hit.impl.ref
            return ref.trait if ref is not None and ref.trait.arithmetic else None
        for trait_name, method in vocab.ARITHMETIC_TRAITS.items():
            if name == method:
                found = self.module.visible.get(trait_name)
                if isinstance(found, TraitDecl) and found.arithmetic:
                    return found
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
        type_args: tuple[ast.TypeNode, ...],
        arguments: tuple[ast.ExprNode, ...],
        expected: Type | None,
        loc: Loc,
        only: TraitRef | None = None,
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
                    return Seq(derefed, Const(derefed.type.length, USIZE), USIZE)
                self.require_arc_escapable(
                    derefed, loc, what=f"[]{describe(derefed.type.element)}"
                )
                return SpanOf(derefed, SpanType(derefed.type.element))
        resolved = self._resolve_receiver(owner, receiver, name, loc, only)
        if (
            only is None
            and receiver is not None
            and len(arguments) == 1
            and not type_args
        ):
            trait = self._arithmetic_trait(name, resolved[0] if resolved else None)
            if trait is not None:
                return self._call_arithmetic(trait, receiver, arguments[0], loc)
        if resolved is None:
            if only is not None and name in only.trait.methods:
                raise UserError(
                    loc,
                    "unsatisfied-bound",
                    f"{describe(owner)} does not implement {only.describe()}",
                )
            raise UserError(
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
        only: TraitRef | None,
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
    ) -> tuple[MethodDecl, dict[ParamType, Type]]:
        if isinstance(hit, ResolvedCall):
            env = dict(zip(hit.impl.formals, hit.impl_args, strict=True))
            if hit.impl.ref is not None:
                ref = hit.impl.ref.instantiate(env, self.elaborator.project)
                return ref.trait.methods[hit.method.name], trait_bindings(ref, owner)
            return hit.method, env
        return hit.method, trait_bindings(hit.ref, owner)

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
            raise UserError(loc, "receiver-mismatch", message)
        if len(arguments) != len(method.params):
            raise UserError(
                loc,
                "argument-count",
                f"{method.name} expects {len(method.params)} arguments,"
                f" got {len(arguments)}",
            )
        view, env = self._signature_view(hit, owner)
        project = self.elaborator.project
        params = tuple(substitute(ty, env, project) for _, ty in view.params)
        result = substitute(view.result, env, project)
        m_args, checked, res_type = self.instantiate(
            view.formals,
            params,
            result,
            type_args,
            arguments,
            expected,
            loc,
            method.name,
            env,
        )
        return call_hit(hit, owner, m_args, receiver, checked, res_type)

    def _finish_checked_call(
        self,
        hit: LookupHit,
        owner: Type,
        receiver: Expr | None,
        method_args: tuple[Type, ...],
        arguments: tuple[Expr, ...],
        loc: Loc,
    ) -> Expr:
        self.check_noa_call(hit.method, loc)
        view, env = self._signature_view(hit, owner)
        res_type = substitute(view.result, env, self.elaborator.project)
        return call_hit(hit, owner, method_args, receiver, arguments, res_type)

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
        outer: Mapping[ParamType, Type] | None = None,
    ) -> tuple[tuple[Type, ...], tuple[Expr, ...], Type]:
        project = self.elaborator.project
        if explicit or not formals:
            if len(explicit) != len(formals):
                raise UserError(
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
                hint = substitute(param, bound, project) if known else None
                value = self.expr(arg, hint)
                bound = (
                    unify(param, value.type, formal_set, bound, strict=False) or bound
                )
                inferred.append(value)
            missing = tuple(f.name for f in formals if f not in bound)
            if missing:
                raise UserError(
                    loc,
                    "cannot-infer",
                    f"cannot infer {', '.join(missing)}; write the type arguments",
                )
            type_args = tuple(bound[f] for f in formals)
            lowered = tuple(inferred)
        self.elaborator.check_bounds(formals, type_args, loc, outer)
        env = dict(zip(formals, type_args, strict=True))
        checked = (
            tuple(
                self.check(a, substitute(p, env, project))
                for a, p in zip(args, params, strict=True)
            )
            if lowered is None
            else tuple(
                self.coerce(v, substitute(p, env, project), a.loc)
                for a, v, p in zip(args, lowered, params, strict=True)
            )
        )
        return type_args, checked, substitute(result, env, project)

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
        peq = TraitRef(self.elaborator.partial_eq_trait())

        def eq_test(left: Expr, right: Expr) -> Expr:
            hit = self.elaborator.lookup(left.type, "eq", loc, self.module, peq)
            if hit is None:
                raise UserError(
                    loc,
                    "unsatisfied-bound",
                    f"{describe(left.type)} does not implement PartialEq",
                )
            return self._finish_checked_call(hit, left.type, left, (), (right,), loc)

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
                        for _, tag, fields in cases_of(ty, self.elaborator.project)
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
            case ast.NominalPattern():
                named = self._lookup_type(node.type, node.loc)
                if isinstance(named, DataDecl) and named.is_extern:
                    raise UserError(
                        node.loc,
                        "pattern-mismatch",
                        f"extern struct {named.name} cannot be destructured",
                    )
                if not isinstance(subject, DataType) or subject.decl is not named:
                    raise UserError(
                        node.loc,
                        "pattern-mismatch",
                        f"a {describe(subject)} is never a {node.type}",
                    )
                if node.case is None:
                    if not subject.decl.is_struct:
                        raise UserError(
                            node.loc,
                            "pattern-mismatch",
                            f"a {describe(subject)} is not a struct",
                        )
                    case = subject.decl.cases[0]
                    owner_name = describe(subject)
                else:
                    if not subject.decl.is_enum:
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
                    case = found
                    owner_name = f"{node.type}::{node.case}"
                return self._field_patterns(
                    node.fields,
                    case_fields_of(subject, case.tag, self.elaborator.project),
                    case.tag,
                    owner_name,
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

    def _lookup_type(self, name: str, loc: Loc) -> Type | Decl:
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
# Shared helpers
#


def expand_associated_type(
    impl: ImplDecl,
    name: str,
    args: tuple[Type, ...],
    project: Callable[[AssociatedType], Type],
) -> Type:
    env = dict(zip(impl.formals, args, strict=True))
    return substitute(impl.associated_types[name], env, project)


def type_children(
    left: Type, right: Type, *, strict_length: bool = True
) -> tuple[tuple[Type, Type], ...] | None:
    """Pair child types of two matching composite types, or return None."""
    match left, right:
        case DataType(decl=d1, args=a1), DataType(decl=d2, args=a2) if d1 is d2 and len(
            a1
        ) == len(a2):
            return tuple(zip(a1, a2, strict=True))
        case ArrayType(element=e1, length=n1), ArrayType(element=e2, length=n2) if (
            not strict_length or n1 == n2
        ):
            return ((e1, e2),)
        case SpanType(element=e1), SpanType(element=e2):
            return ((e1, e2),)
        case PtrType(kind=k1, target=t1), PtrType(kind=k2, target=t2) if k1 == k2:
            return ((t1, t2),)
        case _:
            return None


def unify_symmetric(
    pairs: Iterable[tuple[Type, Type]], formals: frozenset[ParamType]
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
        pairs = type_children(a, b)
        if pairs is None:
            return False
        return all(go(x, y) for x, y in pairs)

    if not all(go(left, right) for left, right in pairs):
        return None
    return {var: apply(val) for var, val in sub.items()}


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
        hit.ref, hit.method.name, owner, method_args, receiver, arguments, res_type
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


def arithmetic_hint(
    node: ast.ExprNode, other: Type, candidates: tuple[Type, ...]
) -> Type | None:
    numbers = arithmetic_literal_types(node)
    if numbers:
        candidates = tuple(
            ty
            for ty in candidates
            if isinstance(ty, PrimitiveType) and ty.name in numbers
        )
    if other in candidates:
        return other
    return candidates[0] if len(candidates) == 1 else None


def arithmetic_literal_types(node: ast.ExprNode) -> tuple[vocab.PrimitiveType, ...]:
    match node:
        case ast.LiteralExpr(value=float()):
            return vocab.FLOATS
        case ast.LiteralExpr(value=int() as value) if not isinstance(value, bool):
            return vocab.INTEGERS
        case ast.StaticMethodCallExpr(
            receiver=ast.IdType(name=trait_name, arguments=()),
            method=method,
            type_arguments=(),
            arguments=(left, right),
        ) if vocab.ARITHMETIC_TRAITS.get(trait_name) == method:
            types = arithmetic_literal_types(left)
            if types and types == arithmetic_literal_types(right):
                return types
        case _:
            pass
    return ()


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


def trait_named(node: ast.TypeNode, types: Mapping[str, Type | Decl]) -> TraitDecl:
    if isinstance(node, ast.IdType) and node.name not in types:
        raise UserError(node.loc, "missing-symbol", f"unknown trait {node.name!r}")
    found = types.get(node.name) if isinstance(node, ast.IdType) else None
    if not isinstance(found, TraitDecl):
        raise UserError(node.loc, "not-a-trait", "expected a trait")
    return found


def returns_extern_struct(type_: Type) -> bool:
    return is_extern_struct(type_) or extern_option_inner(type_) is not None
