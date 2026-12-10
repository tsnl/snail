"""ANF / structured MIR lowering and static ARC ownership verification (`tir.Program -> mir.Program`).

Resolves monomorphization, memory layouts, ARC plans, extern ABI, zero-size
erasure, place addressing, and explicit ARC retain/release/drop placement so
`wasm.py` never imports `tir`. Every lowered function is statically verified
for ARC balance across all exits, branches, and loop jumps.
"""

import struct
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

from . import tir, vocab
from .excepts import DiagnosticId, InternalError, UserError
from .source import Loc

__all__ = [
    "ARC_HEADER_SIZE",
    "COMPTIME_CALL_LIMIT",
    "SPECIALIZATION_LIMIT",
    "ArcArray",
    "ArcCases",
    "ArcFields",
    "ArcPlan",
    "ArcWord",
    "Assemble",
    "Binary",
    "BoundsCheck",
    "BoxArc",
    "Break",
    "Call",
    "CloneMem",
    "ConstAddr",
    "ConstScalar",
    "Continue",
    "Convert",
    "CopyScalar",
    "Drop",
    "Evaluator",
    "ExternAbi",
    "ExternDirect",
    "ExternFunc",
    "ExternOptionRef",
    "ExternRef",
    "ExtractCtrl",
    "Function",
    "If",
    "IndexAddr",
    "InitBytes",
    "IntrinsicFunc",
    "Layout",
    "LoadScalar",
    "LocalDecl",
    "Loop",
    "MakeFatPtr",
    "OffsetAddr",
    "OverwriteMem",
    "Program",
    "RetainCtrl",
    "Return",
    "Stmt",
    "Storage",
    "StoreScalar",
    "Unary",
    "Unreachable",
    "ValType",
    "align_up",
    "lower",
    "verify",
]


#
# Public API
#


def lower(program: tir.Program) -> Program:
    """Specialize reachable functions into verified ANF MIR with explicit ARC ops."""
    lowered = Lowerer(
        program.arch, program.impls_by_trait, program.arc_impl, program.entry.loc
    ).lower(program.entry)
    verify(lowered)
    return lowered


@dataclass
class Evaluator:
    """Memoized closed expressions, each lowered independently of the runtime entry."""

    arch: vocab.Arch
    impls: Mapping[tir.TraitDecl, Iterable[tir.ImplDecl]]
    arc_impl: tir.ImplDecl
    check_body: Callable[[tir.MethodDecl], None]
    results: dict[tir.Expr, int] = field(default_factory=dict)
    active: bool = False

    def evaluate(self, body: tir.Expr, loc: Loc) -> int:
        if body in self.results:
            return self.results[body]
        if self.active:
            # Lowering a method can itself need a value for a generic argument.
            raise ValueRequest(body, loc)
        pending = [ValueRequest(body, loc)]
        self.active = True
        try:
            while pending:
                query = pending[-1]
                lowerer = ConstLowerer(self.arch, self.impls, self.arc_impl, query.loc)
                try:
                    root = FnLowerer(
                        lowerer, {}, frozenset(), frozenset()
                    ).lower_function(
                        "<compile-time expression>",
                        (),
                        query.body.type,
                        query.body,
                        None,
                    )
                    self.results[query.body] = interpret(
                        root, lowerer, self.check_body, query.calls
                    )
                except ValueRequest as dependency:
                    if any(q.body == dependency.body for q in pending):
                        raise eval_error(
                            dependency.loc,
                            "comptime-cycle",
                            "this compile-time value depends on itself",
                            dependency.calls,
                        ) from None
                    pending.append(dependency)
                else:
                    pending.pop()
        finally:
            self.active = False
        return self.results[body]


def verify(program: Program) -> None:
    """Statically verify ARC ownership balance on every path of every MIR function."""
    borrow_callees = frozenset(e.name for e in program.externs)
    never_callees = frozenset(
        f.name for f in program.functions if f.returns_never
    ) | frozenset(e.name for e in program.externs if e.returns_never)
    for fn in program.functions:
        verify_function(fn, borrow_callees, never_callees)


#
# Layouts, ARC plans, locals, extern ABI, functions, and program records
#


type ValType = Literal["i32", "i64", "f32", "f64", "externref"]
type Storage = Literal["scalar", "slot", "arc", "addr"]


@dataclass(frozen=True)
class ArcWord:
    """A single ARC control-block pointer at `offset` (`weak=True` for `^T`)."""

    offset: int
    weak: bool = False


@dataclass(frozen=True)
class ArcFields:
    """ARC-bearing fields of a struct or flattened composite."""

    fields: tuple[tuple[int, ArcPlan], ...]


@dataclass(frozen=True)
class ArcArray:
    """Fixed-length array of ARC-bearing elements."""

    length: int
    stride: int
    element: ArcPlan


@dataclass(frozen=True)
class ArcCases:
    """Tagged enum whose listed `(tag, plan)` cases carry ARC references."""

    cases: tuple[tuple[int, ArcPlan], ...]


type ArcPlan = ArcWord | ArcFields | ArcArray | ArcCases


@dataclass(frozen=True)
class Layout:
    """Memory layout and structural ARC plan of a concrete Volute type."""

    size: int
    align: int
    scalar: ValType | None
    prim: vocab.PrimitiveType | None = None
    arc: ArcPlan | None = None
    case_offsets: tuple[tuple[int, ...], ...] = ()
    tag_size: int = 0

    @property
    def zero_size(self) -> bool:
        return self.size == 0

    @property
    def is_aggregate(self) -> bool:
        return self.size > 0 and self.scalar is None

    @property
    def has_arc(self) -> bool:
        return self.arc is not None

    @property
    def stride(self) -> int:
        return align_up(self.size, self.align)


@dataclass(frozen=True)
class LocalDecl:
    id: int
    name: str
    storage: Storage
    layout: Layout


@dataclass(frozen=True)
class Function:
    name: str
    locals: tuple[LocalDecl, ...]
    param_locals: tuple[int, ...]
    ret_slot: int | None
    result_scalar: ValType | None
    body: tuple[Stmt, ...]
    export: str | None = None
    returns_never: bool = False


@dataclass(frozen=True)
class IntrinsicFunc:
    name: str
    link_name: str
    params: tuple[ValType, ...]
    result: ValType | None
    returns_aggregate: bool = False
    span_drop: tuple[int, int, ArcPlan] | None = None


@dataclass(frozen=True)
class ExternDirect:
    valtype: ValType


@dataclass(frozen=True)
class ExternRef:
    type_id: int


@dataclass(frozen=True)
class ExternOptionRef:
    type_id: int
    val_offset: int


type ExternAbi = ExternDirect | ExternRef | ExternOptionRef


@dataclass(frozen=True)
class ExternFunc:
    name: str
    link_name: str
    params: tuple[ExternAbi, ...]
    result: ExternAbi | None
    returns_aggregate: bool = False
    returns_never: bool = False


@dataclass(frozen=True)
class Program:
    functions: tuple[Function, ...]
    intrinsics: tuple[IntrinsicFunc, ...]
    externs: tuple[ExternFunc, ...]
    type_names: tuple[str, ...]
    arch: vocab.Arch = "wasm32"


#
# MIR statements (ANF operands, structured control flow, explicit ownership)
#


@dataclass(frozen=True)
class ConstScalar:
    dst: int
    value: int | float | bool


@dataclass(frozen=True)
class ConstAddr:
    dst: int
    content: bytes
    align: int


@dataclass(frozen=True)
class InitBytes:
    dst: int
    content: bytes
    align: int


@dataclass(frozen=True)
class CopyScalar:
    dst: int
    src: int


@dataclass(frozen=True)
class Unary:
    dst: int
    op: vocab.UnaryOperator
    operand: int


@dataclass(frozen=True)
class Binary:
    dst: int
    op: vocab.BinaryOperator
    left: int
    right: int


@dataclass(frozen=True)
class Convert:
    dst: int
    operand: int


@dataclass(frozen=True)
class OffsetAddr:
    dst: int
    base: int
    offset: int


@dataclass(frozen=True)
class IndexAddr:
    dst: int
    base: int
    index: int
    stride: int


@dataclass(frozen=True)
class BoundsCheck:
    index: int
    limit: int
    const_limit: bool = False


@dataclass(frozen=True)
class LoadScalar:
    dst: int
    addr: int
    offset: int = 0


@dataclass(frozen=True)
class StoreScalar:
    addr: int
    src: int
    offset: int = 0


@dataclass(frozen=True)
class CloneMem:
    """Copy bytes from `src` into `dst` and retain ARC refs if `dst` has ARC."""

    dst: int
    src: int


@dataclass(frozen=True)
class OverwriteMem:
    """Drop old value at `dst_addr`, copy `src` into `dst_addr`, and consume `src`."""

    dst_addr: int
    src: int


@dataclass(frozen=True)
class BoxArc:
    """Allocate an ARC box for `dst_ctrl.layout`, moving `src` (if any) into payload."""

    dst_ctrl: int
    src: int | None
    type_id: int


@dataclass(frozen=True)
class RetainCtrl:
    """Copy `src_ctrl` to `dst_ctrl` and retain +1 strong ref on it."""

    dst_ctrl: int
    src_ctrl: int


@dataclass(frozen=True)
class ExtractCtrl:
    """Consume `&T` or `[]T` slot `src`, moving its ctrl at `offset` into `dst_ctrl`."""

    dst_ctrl: int
    src: int
    offset: int
    dst_data: int | None = None


@dataclass(frozen=True)
class MakeFatPtr:
    """Write `&T` `(data, ctrl)` or `[]T` `(data, length, ctrl)` into `dst`."""

    dst: int
    data: int | None
    ctrl: int | None
    length: int | None = None


@dataclass(frozen=True)
class Assemble:
    """Build struct/enum/array in `dst`, consuming all field/element locals."""

    dst: int
    tag: int | None
    fields: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Drop:
    """Consume and release an owned ARC control block (`arc`) or aggregate (`slot`)."""

    local: int


@dataclass(frozen=True)
class Call:
    dst: int | None
    callee: str
    args: tuple[int, ...]


@dataclass(frozen=True)
class If:
    cond: int
    then: tuple[Stmt, ...]
    otherwise: tuple[Stmt, ...]


@dataclass(frozen=True)
class Loop:
    label: int
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class Break:
    label: int


@dataclass(frozen=True)
class Continue:
    label: int


@dataclass(frozen=True)
class Return:
    value: int | None


@dataclass(frozen=True)
class Unreachable:
    pass


type Stmt = (
    ConstScalar
    | ConstAddr
    | InitBytes
    | CopyScalar
    | Unary
    | Binary
    | Convert
    | OffsetAddr
    | IndexAddr
    | BoundsCheck
    | LoadScalar
    | StoreScalar
    | CloneMem
    | OverwriteMem
    | BoxArc
    | RetainCtrl
    | ExtractCtrl
    | MakeFatPtr
    | Assemble
    | Drop
    | Call
    | If
    | Loop
    | Break
    | Continue
    | Return
    | Unreachable
)


#
# Monomorphization and layout lowering (`tir.Program -> mir.Program`)
#


@dataclass(frozen=True)
class Spec:
    method: tir.MethodDecl
    impl: tir.ImplDecl
    receiver: tir.Type
    impl_args: tuple[tir.Type, ...]
    method_args: tuple[tir.Type, ...]

    @property
    def name(self) -> str:
        via = f" as {self.impl.trait.qualified}" if self.impl.trait is not None else ""
        spelled = ", ".join(tir.describe(a, qualified=True) for a in self.method_args)
        suffix = f"<{spelled}>" if self.method_args else ""
        return (
            f"{tir.describe(self.receiver, qualified=True)}{via}"
            f".{self.method.name}{suffix}"
        )


@dataclass
class Lowerer:
    arch: vocab.Arch
    impls_by_trait: Mapping[tir.TraitDecl, Iterable[tir.ImplDecl]]
    arc_impl: tir.ImplDecl
    loc: Loc
    layouts: dict[tir.Type, Layout] = field(default_factory=dict)
    visiting: set[tir.Type] = field(default_factory=set)
    functions: list[Function] = field(default_factory=list)
    intrinsics: dict[object, IntrinsicFunc] = field(default_factory=dict)
    externs: list[ExternFunc] = field(default_factory=list)
    type_ids: dict[str, int] = field(default_factory=dict)
    type_names: list[str] = field(default_factory=list)
    started: set[str] = field(default_factory=set)
    method_counts: dict[tir.MethodDecl, int] = field(default_factory=dict)
    pending: list[Spec] = field(default_factory=list)

    @property
    def ptr_size(self) -> int:
        return vocab.ptr_bytes(self.arch)

    @property
    def ptr_vt(self) -> ValType:
        return "i64" if self.arch == "wasm64" else "i32"

    def lower(self, main: tir.MethodDecl) -> Program:
        assert isinstance(main.owner, tir.ImplDecl)
        root = Spec(main, main.owner, main.self_type, (), ())
        bytes_new = self._arc_spec("bytes_new")
        exports: dict[str, str] = {
            root.name: "main",
            bytes_new.name: "volute_bytes_new",
        }
        self.pending.extend((root, bytes_new))
        while self.pending:
            spec = self.pending.pop()
            if spec.name not in self.started:
                count = self.method_counts.get(spec.method, 0)
                if count == SPECIALIZATION_LIMIT:
                    raise UserError(
                        spec.method.loc,
                        "specialization-limit",
                        f"more than {SPECIALIZATION_LIMIT} specializations of"
                        f" {spec.method.name}; does a generic method call itself at a"
                        " growing type?",
                    )
                self.method_counts[spec.method] = count + 1
                self.started.add(spec.name)
                self._specialize(spec, export=exports.get(spec.name))
        return Program(
            functions=tuple(self.functions),
            intrinsics=tuple(self.intrinsics.values()),
            externs=tuple(self.externs),
            type_names=tuple(self.type_names),
            arch=self.arch,
        )

    def _arc_spec(self, method_name: str) -> Spec:
        arc = self.arc_impl
        return Spec(arc.methods[method_name], arc, arc.target, (), ())

    def need_arc(self, *methods: str) -> None:
        for name in methods:
            self.request(self._arc_spec(name))

    def request_arc_ops(self, plan: ArcPlan | None) -> None:
        if plan is None:
            return
        strong, weak = arc_plan_kinds(plan)
        if strong:
            self.need_arc("retain_strong", "release_strong")
        if weak:
            self.need_arc("retain_weak", "release_weak")

    def request(self, spec: Spec) -> str:
        if spec.name not in self.started:
            self.pending.append(spec)
        return spec.name

    def intern_type_name(self, name: str) -> int:
        if name not in self.type_ids:
            self.type_ids[name] = len(self.type_names)
            self.type_names.append(name)
        return self.type_ids[name]

    def intern_type(self, type_: tir.Type) -> int:
        return self.intern_type_name(tir.describe(type_, qualified=True))

    def request_intrinsic(
        self,
        key: object,
        name: str,
        link_name: str,
        params: tuple[ValType, ...],
        result: ValType | None,
        *,
        returns_aggregate: bool = False,
        span_drop: tuple[int, int, ArcPlan] | None = None,
    ) -> str:
        if key not in self.intrinsics:
            self.intrinsics[key] = IntrinsicFunc(
                name=name,
                link_name=link_name,
                params=params,
                result=result,
                returns_aggregate=returns_aggregate,
                span_drop=span_drop,
            )
            if span_drop is not None:
                self.request_arc_ops(span_drop[2])
        return self.intrinsics[key].name

    def layout_of(self, type_: tir.Type) -> Layout:
        if type_ in self.layouts:
            return self.layouts[type_]
        arch = self.arch
        ptr_size = self.ptr_size
        match type_:
            case tir.PrimitiveType(name="Unit" | "Never"):
                lay = Layout(0, 1, None)
            case tir.PrimitiveType(name=name):
                vt, size = prim_layout(name, arch)
                lay = Layout(size, size, vt, prim=name)
            case tir.PtrType(kind="raw"):
                lay = Layout(ptr_size, ptr_size, self.ptr_vt, prim="USize")
            case tir.PtrType(kind="strong"):
                lay = Layout(ptr_size * 2, ptr_size, None, arc=ArcWord(ptr_size))
            case tir.PtrType(kind="weak"):
                lay = Layout(
                    ptr_size * 2, ptr_size, None, arc=ArcWord(ptr_size, weak=True)
                )
            case tir.SpanType():
                lay = Layout(ptr_size * 3, ptr_size, None, arc=ArcWord(ptr_size * 2))
            case tir.ArrayType(element=element):
                length = type_.count
                if length >= 1 << (vocab.ptr_bits(arch) - 1):
                    raise UserError(
                        self.loc,
                        "array-too-long",
                        f"an array cannot hold {length} values",
                    )
                elem = self.layout_of(element) if length > 0 else None
                if elem is None or elem.zero_size:
                    lay = Layout(0, 1, None)
                else:
                    total = length * elem.stride
                    bits = vocab.ptr_bits(arch)
                    if total >= 1 << (bits - 1):
                        raise UserError(
                            self.loc,
                            "array-too-long",
                            f"array {tir.describe(type_)} exceeds {bits}-bit size limit",
                        )
                    arc = (
                        ArcArray(length, elem.stride, elem.arc)
                        if elem.arc is not None
                        else None
                    )
                    lay = Layout(total, elem.align, None, arc=arc)
            case tir.DataType(decl=decl) if decl.is_extern:
                lay = Layout(ptr_size, ptr_size, None, arc=ArcWord(0))
            case tir.DataType(decl=decl):
                if type_ in self.visiting:
                    raise UserError(
                        decl.loc,
                        "infinite-size",
                        f"{tir.describe(type_)} has infinite size;"
                        f" break the cycle with &{tir.describe(type_)}",
                    )
                self.visiting.add(type_)
                try:
                    lay = self._data_layout(type_)
                finally:
                    self.visiting.discard(type_)
            case _:
                raise InternalError(f"cannot lay out {type_}")
        self.layouts[type_] = lay
        self.request_arc_ops(lay.arc)
        return lay

    def _pack_fields(
        self, field_types: Iterable[tir.Type], *, start: int = 0
    ) -> tuple[tuple[int, ...], int, int, ArcPlan | None]:
        offset, max_align = start, 1
        offsets: list[int] = []
        arc_items: list[tuple[int, ArcPlan]] = []
        for ty in field_types:
            fl = self.layout_of(ty)
            offset = align_up(offset, fl.align)
            offsets.append(offset)
            if fl.arc is not None:
                append_arc_field(arc_items, offset, fl.arc)
            offset += fl.size
            max_align = max(max_align, fl.align)
        return tuple(offsets), offset, max_align, collapse_arc_fields(arc_items)

    def _data_layout(self, type_: tir.DataType) -> Layout:
        cases = tir.cases_of(type_)
        tag_size = 4 if len(cases) > 1 else 0
        max_align, max_end = (4 if tag_size else 1), tag_size
        case_offsets: list[tuple[int, ...]] = []
        arc_cases: list[tuple[int, ArcPlan]] = []
        for _, tag, fields in cases:
            offsets, end, align, arc = self._pack_fields(
                (f.type for f in fields), start=tag_size
            )
            case_offsets.append(offsets)
            max_align = max(max_align, align)
            max_end = max(max_end, end)
            if arc is not None:
                arc_cases.append((tag, arc))
        size = align_up(max_end, max_align) if max_end > 0 else 0
        if not arc_cases:
            plan: ArcPlan | None = None
        elif tag_size == 0:
            plan = arc_cases[0][1]
        else:
            plan = ArcCases(tuple(arc_cases))
        return Layout(
            size=size,
            align=max_align if size else 1,
            scalar=None,
            arc=plan,
            case_offsets=tuple(case_offsets),
            tag_size=tag_size,
        )

    def _extern_abi(self, ty: tir.Type) -> ExternAbi | None:
        lay = self.layout_of(ty)
        if lay.zero_size:
            return None
        if tir.is_extern_struct(ty):
            return ExternRef(self.intern_type(ty))
        if (inner := tir.extern_option_inner(ty)) is not None:
            return ExternOptionRef(self.intern_type(inner), lay.case_offsets[1][0])
        return ExternDirect(lay.scalar or self.ptr_vt)

    def _specialize(self, spec: Spec, export: str | None = None) -> None:
        method = spec.method
        if method.owner is spec.impl:
            env: dict[tir.ParamType, tir.Type] = {
                **dict(zip(spec.impl.formals, spec.impl_args, strict=True)),
                **dict(zip(method.formals, spec.method_args, strict=True)),
            }
        else:
            assert spec.impl.trait is not None
            env = {
                spec.impl.trait.self_param: spec.receiver,
                **dict(zip(method.formals, spec.method_args, strict=True)),
            }

        res_ty = tir.substitute(method.result, env)
        res_lay = self.layout_of(res_ty)
        param_types: list[tir.Type] = []
        if method.self_kind is not None:
            param_types.append(tir.self_param_type(method.self_kind, spec.receiver))
        param_types.extend(tir.substitute(p_type, env) for _, p_type in method.params)
        for p_ty in param_types:
            self.layout_of(p_ty)

        match method.body:
            case tir.ExternLink(link_name=link_name):
                params = tuple(
                    abi
                    for p_ty in param_types
                    if (abi := self._extern_abi(p_ty)) is not None
                )
                result = self._extern_abi(res_ty)
                if isinstance(result, ExternDirect) and res_lay.is_aggregate:
                    result = None
                self.externs.append(
                    ExternFunc(
                        name=spec.name,
                        link_name=link_name,
                        params=params,
                        result=result,
                        returns_aggregate=res_lay.is_aggregate,
                        returns_never=res_ty == tir.NEVER,
                    )
                )
            case (
                None
                | tir.IntrinsicLink()
                | tir.PrimUnary()
                | tir.PrimBinary()
                | tir.PrimConst()
            ):
                raise InternalError(f"cannot specialize method body {method.body!r}")
            case body:
                fn = FnLowerer(
                    lowerer=self,
                    env=env,
                    escaped=method.escaped,
                    addressed=method.addressed,
                ).lower_function(spec.name, tuple(param_types), res_ty, body, export)
                self.functions.append(fn)


#
# On-demand integer MIR evaluation
#


COMPTIME_CALL_LIMIT = 128


@dataclass
class ValueRequest(Exception):
    body: tir.Expr
    loc: Loc
    calls: tuple[str, ...] = ()


@dataclass
class ConstLowerer(Lowerer):
    requested: dict[str, Spec] = field(default_factory=dict)
    compiled: dict[str, Function] = field(default_factory=dict)

    def request(self, spec: Spec) -> str:
        self.requested[spec.name] = spec
        return spec.name

    def function(
        self, spec: Spec, check_body: Callable[[tir.MethodDecl], None]
    ) -> Function:
        if spec.name not in self.compiled:
            check_body(spec.method)
            self._specialize(spec)
            self.compiled[spec.name] = self.functions[-1]
        return self.compiled[spec.name]


@dataclass
class ConstBlock:
    remaining: Iterator[Stmt]
    loop: Loop | None = None


@dataclass
class ConstFrame:
    fn: Function
    dst: int | None
    locals: list[int]
    blocks: list[ConstBlock]

    @classmethod
    def enter(cls, fn: Function, dst: int | None, args: Iterable[int]) -> ConstFrame:
        values = [0] * len(fn.locals)
        for local, arg in zip(fn.param_locals, args, strict=True):
            values[local] = arg
        return cls(fn, dst, values, [ConstBlock(iter(fn.body))])

    def jump(self, stmt: Break | Continue) -> None:
        while self.blocks:
            block = self.blocks.pop()
            if block.loop is not None and block.loop.label == stmt.label:
                if isinstance(stmt, Continue):
                    self.blocks.append(ConstBlock(iter(block.loop.body), block.loop))
                return
        raise InternalError("missing compile-time MIR loop label")


def interpret(
    root: Function,
    lowerer: ConstLowerer,
    check_body: Callable[[tir.MethodDecl], None],
    outer_calls: tuple[str, ...],
) -> int:
    stack = [ConstFrame.enter(root, None, ())]

    def calls(callee: str | None = None) -> tuple[str, ...]:
        chain = (*outer_calls, *(frame.fn.name for frame in stack[1:]))
        return chain if callee is None else (*chain, callee)

    def error(id_: DiagnosticId, message: str, callee: str | None = None) -> UserError:
        return eval_error(lowerer.loc, id_, message, calls(callee))

    while stack:
        frame = stack[-1]
        block = frame.blocks[-1]
        stmt = next(block.remaining, None)
        if stmt is None:
            if block.loop is not None:
                block.remaining = iter(block.loop.body)
            else:
                frame.blocks.pop()
            continue
        values = frame.locals
        match stmt:
            case ConstScalar(dst=dst, value=int() as n):
                values[dst] = n
            case CopyScalar(dst=dst, src=src):
                values[dst] = values[src]
            case Unary(dst=dst, op=op, operand=src):
                n = values[src]
                values[dst] = int_wrap(
                    -n if op == "-" else ~n if op == "~" else int(not n),
                    frame.fn.locals[dst].layout,
                    lowerer.arch,
                )
            case Binary(dst=dst, op=op, left=left, right=right):
                prim = frame.fn.locals[left].layout.prim
                assert prim is not None
                lo, hi = vocab.limits(prim, lowerer.arch)
                a, b = values[left], values[right]
                if op in ("/", "%"):
                    if b == 0:
                        raise error("comptime-trap", "integer division by zero")
                    if op == "/" and a == lo and b == -1:
                        raise error("comptime-trap", f"{prim} division overflows")
                    q = abs(a) // abs(b)
                    if (a < 0) != (b < 0):
                        q = -q
                    value = q if op == "/" else a - q * b
                else:
                    if op in ("<<", ">>"):
                        b &= (hi - lo).bit_length() - 1
                    value = INTEGER_OPS[op](a, b)
                values[dst] = int_wrap(value, frame.fn.locals[dst].layout, lowerer.arch)
            case Convert(dst=dst, operand=src):
                if frame.fn.locals[dst].layout.prim not in vocab.INTEGERS:
                    raise error(
                        "not-comptime",
                        "only integer conversions are available at compile time",
                    )
                values[dst] = int_wrap(
                    values[src], frame.fn.locals[dst].layout, lowerer.arch
                )
            case If(cond=c, then=yes, otherwise=no):
                frame.blocks.append(ConstBlock(iter(yes if values[c] else no)))
            case Loop():
                frame.blocks.append(ConstBlock(iter(stmt.body), stmt))
            case Break() | Continue():
                frame.jump(stmt)
            case Call(dst=dst, callee=callee, args=args):
                spec = lowerer.requested.get(callee)
                if spec is None or isinstance(spec.method.body, tir.ExternLink):
                    raise error(
                        "not-comptime",
                        f"{callee} is unavailable at compile time",
                        callee,
                    )
                if len(outer_calls) + len(stack) > COMPTIME_CALL_LIMIT:
                    raise error(
                        "comptime-depth",
                        f"compile-time call depth exceeds {COMPTIME_CALL_LIMIT}",
                        callee,
                    )
                try:
                    fn = lowerer.function(spec, check_body)
                except ValueRequest as dependency:
                    dependency.calls = calls(callee)
                    raise
                if fn.ret_slot is not None or any(
                    fn.locals[p].storage != "scalar" for p in fn.param_locals
                ):
                    raise error(
                        "not-comptime",
                        f"{callee} uses an aggregate calling convention",
                        callee,
                    )
                stack.append(ConstFrame.enter(fn, dst, (values[a] for a in args)))
            case Return(value=src):
                stack.pop()
                if not stack:
                    assert src is not None
                    return values[src]
                if frame.dst is not None:
                    assert src is not None
                    stack[-1].locals[frame.dst] = values[src]
            case Unreachable():
                raise error("comptime-trap", "reached unreachable code")
            case _:
                raise error(
                    "not-comptime",
                    f"{type(stmt).__name__} is unavailable in scalar compile-time evaluation",
                )
    raise InternalError("missing return in compile-time MIR")


def eval_error(
    loc: Loc, id_: DiagnosticId, message: str, calls: tuple[str, ...]
) -> UserError:
    if len(calls) > 10:
        calls = (*calls[:3], "...", *calls[-6:])
    if calls:
        message += f" (compile-time calls: {' -> '.join(calls)})"
    return UserError(loc, id_, message)


INTEGER_OPS: Mapping[vocab.BinaryOperator, Callable[[int, int], int]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "^": lambda a, b: a ^ b,
    "<<": lambda a, b: a << b,
    ">>": lambda a, b: a >> b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


def int_wrap(value: int, layout: Layout, arch: vocab.Arch) -> int:
    prim = layout.prim
    if prim == "Bool":
        return int(bool(value))
    assert prim is not None
    lo, hi = vocab.limits(prim, arch)
    return ((value - lo) & (hi - lo)) + lo


#
# Function-body lowering (`tir.Expr -> mir.Function`)
#


class Diverged(Exception):
    """Unconditional control transfer inside `FnLowerer`."""


@dataclass
class FnLowerer:
    lowerer: Lowerer
    env: Mapping[tir.ParamType, tir.Type]
    escaped: frozenset[int]
    addressed: frozenset[int]
    locals: list[LocalDecl] = field(default_factory=list)
    tir_locals: dict[int, int | None] = field(default_factory=dict)
    stmts: list[Stmt] = field(default_factory=list)
    live: list[int] = field(default_factory=list)
    loop_depths: dict[int, int] = field(default_factory=dict)

    @property
    def ptr_size(self) -> int:
        return self.lowerer.ptr_size

    def sub(self, type_: tir.Type) -> tir.Type:
        return tir.substitute(type_, self.env)

    def layout_of(self, type_: tir.Type) -> Layout:
        return self.lowerer.layout_of(type_)

    def new_local(self, name: str, layout: Layout, storage: Storage) -> int:
        lid = len(self.locals)
        self.locals.append(LocalDecl(lid, name, storage, layout))
        return lid

    def new_value_local(self, name: str, ty: tir.Type) -> int:
        lay = self.layout_of(ty)
        assert not lay.zero_size
        return self.new_local(name, lay, "scalar" if lay.scalar is not None else "slot")

    def new_addr(self, name: str = "$addr") -> int:
        return self.new_local(name, self.layout_of(tir.USIZE), "addr")

    def new_arc(self, ty: tir.Type, name: str = "$ctrl") -> int:
        return self.new_local(name, self.layout_of(ty), "arc")

    def is_owning(self, lid: int) -> bool:
        decl = self.locals[lid]
        return decl.storage == "arc" or (decl.storage == "slot" and decl.layout.has_arc)

    def emit(self, stmt: Stmt) -> None:
        self.stmts.append(stmt)

    def emit_drops_from(self, depth: int) -> None:
        for lid in reversed(self.live[depth:]):
            self.emit(Drop(lid))

    def pop_drops(self, mark: int) -> None:
        if len(self.live) <= mark:
            return
        self.emit_drops_from(mark)
        del self.live[mark:]

    def track_if_owning(self, lid: int) -> None:
        if self.is_owning(lid):
            self.live.append(lid)

    def consume_from_live(self, lid: int) -> None:
        if not self.is_owning(lid):
            return
        for i in range(len(self.live) - 1, -1, -1):
            if self.live[i] == lid:
                del self.live[i]
                return
        raise InternalError(f"local {lid} not found in live drop stack")

    @contextmanager
    def drop_scope(self) -> Generator[None]:
        mark = len(self.live)
        try:
            yield
        except Diverged:
            del self.live[mark:]
            raise
        else:
            self.pop_drops(mark)

    def capture_block(self, fn: Callable[[], None]) -> tuple[tuple[Stmt, ...], bool]:
        saved_stmts = self.stmts
        saved_live = list(self.live)
        self.stmts = []
        self.live = list(saved_live)
        try:
            fn()
            return tuple(self.stmts), False
        except Diverged:
            return tuple(self.stmts), True
        finally:
            self.stmts = saved_stmts
            self.live = saved_live

    def _as_addr(self, lid: int) -> int:
        if self.locals[lid].storage == "addr":
            return lid
        out = self.new_addr()
        self.emit(OffsetAddr(out, lid, 0))
        return out

    def _box_into_arc(self, name: str, ty: tir.Type, src: int | None) -> int:
        self.lowerer.need_arc("retain_strong", "release_strong")
        ctrl = self.new_arc(ty, name)
        self.emit(BoxArc(ctrl, src, self.lowerer.intern_type(ty)))
        return ctrl

    def _eval_init(self, name: str, ty: tir.Type, init: int | tir.Expr | None) -> int:
        if isinstance(init, int):
            return init
        assert init is not None
        loc = self.new_value_local(name, ty)
        self._lower_into(init, loc)
        return loc

    def _bind_local(
        self,
        tir_id: int,
        name: str,
        ty: tir.Type,
        init: int | tir.Expr | None,
    ) -> None:
        """Bind parameter (`int | None`) or `var` (`tir.Expr`) into `self.tir_locals`."""
        lay = self.layout_of(ty)
        escaped = tir_id in self.escaped
        if lay.zero_size:
            if init is not None and not isinstance(init, int):
                self._lower_dropped(init)
            if escaped:
                esc = self._box_into_arc(name, ty, None)
                self.tir_locals[tir_id] = esc
                self.live.append(esc)
            else:
                self.tir_locals[tir_id] = None
            return
        if escaped:
            raw = self._eval_init(f"${name}_init", ty, init)
            esc = self._box_into_arc(name, ty, raw)
            self.tir_locals[tir_id] = esc
            self.live.append(esc)
            return
        if lay.scalar is not None and tir_id in self.addressed:
            raw = self._eval_init(f"${name}_init", ty, init)
            slot = self.new_local(name, lay, "slot")
            self.emit(StoreScalar(slot, raw))
            self.tir_locals[tir_id] = slot
            return
        var_loc = self._eval_init(name, ty, init)
        self.tir_locals[tir_id] = var_loc
        self.track_if_owning(var_loc)

    def lower_function(
        self,
        name: str,
        param_types: tuple[tir.Type, ...],
        res_ty: tir.Type,
        body: tir.Expr,
        export: str | None,
    ) -> Function:
        res_lay = self.layout_of(res_ty)
        ret_slot = (
            self.new_local("$ret", res_lay, "addr") if res_lay.is_aggregate else None
        )
        param_locals: list[int] = []
        for pid, p_ty in enumerate(param_types):
            p_lay = self.layout_of(p_ty)
            if p_lay.zero_size:
                self._bind_local(pid, f"$p{pid}", p_ty, None)
                continue
            storage: Storage = "scalar" if p_lay.scalar is not None else "slot"
            raw = self.new_local(f"$p{pid}", p_lay, storage)
            param_locals.append(raw)
            self._bind_local(pid, f"$p{pid}", p_ty, raw)

        try:
            if res_lay.zero_size:
                self._lower_dropped(body)
                self.pop_drops(0)
                self.emit(Return(None))
            elif res_lay.scalar is not None:
                res_loc = self.new_local("$res", res_lay, "scalar")
                self._lower_into(body, res_loc)
                self.pop_drops(0)
                self.emit(Return(res_loc))
            else:
                assert ret_slot is not None
                self._lower_into(body, ret_slot)
                self.pop_drops(0)
                self.emit(Return(None))
        except Diverged:
            pass

        return Function(
            name=name,
            locals=tuple(self.locals),
            param_locals=tuple(param_locals),
            ret_slot=ret_slot,
            result_scalar=res_lay.scalar,
            body=tuple(self.stmts),
            export=export,
            returns_never=res_ty == tir.NEVER,
        )

    def _lower_dropped(self, node: tir.Expr) -> None:
        concrete = self.sub(node.type)
        lay = self.layout_of(concrete)
        if lay.zero_size:
            self._lower_into(node, None)
            return
        tmp = self.new_value_local("$drop", concrete)
        self._lower_into(node, tmp)
        if self.is_owning(tmp):
            self.emit(Drop(tmp))

    def _lower_scalar(self, node: tir.Expr) -> int:
        concrete = self.sub(node.type)
        loc = self.new_local("$s", self.layout_of(concrete), "scalar")
        self._lower_into(node, loc)
        return loc

    def _emit_span(
        self, dst: int, data: int | None, ctrl: int | None, count: int
    ) -> None:
        length = self.new_local("$len", self.layout_of(tir.USIZE), "scalar")
        self.emit(ConstScalar(length, count))
        self.emit(MakeFatPtr(dst, data, ctrl, length))

    def _offset(self, base: int, off: int) -> int:
        if off == 0:
            return base
        out = self.new_addr()
        self.emit(OffsetAddr(out, base, off))
        return out

    def _index_array(self, base: int, arr_ty: tir.ArrayType, index: tir.Expr) -> int:
        idx = self._lower_scalar(index)
        self.emit(BoundsCheck(idx, arr_ty.count, const_limit=True))
        stride = self.layout_of(arr_ty.element).stride
        if stride == 0:
            return base
        out = self.new_addr()
        self.emit(IndexAddr(out, base, idx, stride))
        return out

    def _lower_into(self, node: tir.Expr, dst: int | None) -> None:
        match node:
            case tir.Const(value=None):
                return
            case tir.Const(value=bytes() as content):
                assert dst is not None
                data: int | None = None
                if content:
                    data = self.new_addr()
                    self.emit(ConstAddr(data, content, 1))
                self._emit_span(dst, data, None, len(content))
            case tir.Const(value=value):
                assert (
                    dst is not None
                    and value is not None
                    and not isinstance(value, bytes)
                )
                self.emit(ConstScalar(dst, value))
            case tir.ValueRef(arg=arg):
                value = self.sub(arg)
                assert dst is not None and isinstance(value, tir.IntArg)
                self.emit(ConstScalar(dst, value.value))
            case tir.Local(id=local_id):
                self._lower_local_read(local_id, self.sub(node.type), dst)
            case tir.Var(local=local, init=init, rest=rest):
                with self.drop_scope():
                    self._bind_local(local.id, local.name, self.sub(local.type), init)
                    self._lower_into(rest, dst)
            case tir.Seq(first=first, rest=rest):
                self._lower_dropped(first)
                self._lower_into(rest, dst)
            case tir.If(condition=cond, then=then, otherwise=otherwise):
                self._lower_if(cond, then, otherwise, dst)
            case tir.Loop(label=label, body=body):
                self._lower_loop(label, body, node.type == tir.NEVER)
            case tir.Jump(label=label, kind=kind):
                self.emit_drops_from(self.loop_depths[label])
                self.emit(Break(label) if kind == "break" else Continue(label))
                raise Diverged
            case tir.Unreachable():
                self.emit(Unreachable())
                raise Diverged
            case tir.Set(target=target, value=value):
                self._lower_set(target, value)
            case tir.AddrOf(operand=operand):
                assert dst is not None
                data, ctrl = self._lower_arc_place(operand)
                self.consume_from_live(ctrl)
                self.emit(MakeFatPtr(dst, data, ctrl))
            case tir.SpanOf(operand=operand):
                assert dst is not None
                recv_ty = self.sub(operand.type)
                assert isinstance(recv_ty, tir.ArrayType)
                if self.layout_of(recv_ty).zero_size:
                    self._lower_dropped(operand)
                    self._emit_span(dst, None, None, recv_ty.count)
                else:
                    data, ctrl = self._lower_arc_place(operand)
                    self.consume_from_live(ctrl)
                    self._emit_span(dst, data, ctrl, recv_ty.count)
            case tir.RawAddrOf():
                raise InternalError("RawAddrOf only appears as a call receiver")
            case tir.Deref() | tir.Field() | tir.Index():
                with self.drop_scope():
                    addr = self._lower_addr(node)
                    self._read_from_addr(self.sub(node.type), addr, dst)
            case tir.Tag(subject=subject):
                assert dst is not None
                self._lower_tag(subject, dst)
            case tir.Convert(value=value):
                assert dst is not None
                val = self._lower_scalar(value)
                self.emit(Convert(dst, val))
            case tir.Array():
                self._lower_array(node, self.sub(node.type), dst)
            case tir.Build():
                self._lower_build(node, self.sub(node.type), dst)
            case tir.Call() | tir.TraitCall():
                self._lower_call(node, dst)

    def _lower_local_read(
        self, tir_id: int, concrete: tir.Type, dst: int | None
    ) -> None:
        lid = self.tir_locals[tir_id]
        if lid is None:
            return
        decl = self.locals[lid]
        if decl.storage == "scalar":
            assert dst is not None
            self.emit(CopyScalar(dst, lid))
            return
        self._read_from_addr(concrete, lid, dst)

    def _read_from_addr(self, concrete: tir.Type, addr: int, dst: int | None) -> None:
        lay = self.layout_of(concrete)
        if lay.zero_size:
            return
        assert dst is not None
        if lay.scalar is not None:
            self.emit(LoadScalar(dst, addr))
        else:
            self.emit(CloneMem(dst, addr))

    def _lower_if(
        self, cond: tir.Expr, then: tir.Expr, otherwise: tir.Expr, dst: int | None
    ) -> None:
        cond_loc = self._lower_scalar(cond)
        then_stmts, then_div = self.capture_block(lambda: self._lower_into(then, dst))
        else_stmts, else_div = self.capture_block(
            lambda: self._lower_into(otherwise, dst)
        )
        self.emit(If(cond_loc, then_stmts, else_stmts))
        if then_div and else_div:
            raise Diverged

    def _lower_loop(self, label: int, body: tir.Expr, diverges: bool) -> None:
        self.loop_depths[label] = len(self.live)
        try:
            body_stmts, _ = self.capture_block(lambda: self._lower_dropped(body))
        finally:
            del self.loop_depths[label]
        self.emit(Loop(label, body_stmts))
        if diverges:
            raise Diverged

    def _lower_set(self, target: tir.Expr, value: tir.Expr) -> None:
        target_ty = self.sub(target.type)
        lay = self.layout_of(target_ty)
        if isinstance(target, tir.Local):
            lid = self.tir_locals[target.id]
            if lid is None:
                self._lower_dropped(value)
                return
            if self.locals[lid].storage == "scalar":
                self._lower_into(value, lid)
                return
        with self.drop_scope():
            addr = self._lower_addr(target)
            if lay.zero_size:
                self._lower_dropped(value)
            elif lay.scalar is not None:
                val = self._lower_scalar(value)
                self.emit(StoreScalar(addr, val))
            else:
                val = self.new_local("$rhs", lay, "slot")
                self._lower_into(value, val)
                self.emit(OverwriteMem(addr, val))

    def _lower_addr(self, node: tir.Expr) -> int:
        """Lower a place or aggregate rvalue to an address operand (`slot`/`arc`/`addr`)."""
        match node:
            case tir.Local(id=local_id):
                lid = self.tir_locals[local_id]
                if lid is None:
                    addr = self.new_addr()
                    self.emit(ConstScalar(addr, 0))
                    return addr
                if self.locals[lid].storage == "scalar":
                    raise InternalError("scalar local has no address")
                return lid
            case tir.Deref(operand=operand):
                op_ty = self.sub(operand.type)
                assert isinstance(op_ty, tir.PtrType)
                if op_ty.kind == "raw":
                    addr = self.new_addr()
                    self._lower_into(operand, addr)
                    return addr
                tmp = self.new_local("$deref", self.layout_of(op_ty), "slot")
                self._lower_into(operand, tmp)
                self.live.append(tmp)
                data = self.new_addr()
                self.emit(LoadScalar(data, tmp, 0))
                return data
            case tir.Field(receiver=receiver, tag=tag, index=index):
                recv_lay = self.layout_of(self.sub(receiver.type))
                return self._offset(
                    self._lower_addr(receiver), recv_lay.case_offsets[tag][index]
                )
            case tir.Index(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                if isinstance(recv_ty, tir.SpanType):
                    addr, _ = self._lower_span_index(receiver, recv_ty, index)
                    return addr
                assert isinstance(recv_ty, tir.ArrayType)
                return self._index_array(self._lower_addr(receiver), recv_ty, index)
            case _:
                ty = self.sub(node.type)
                lay = self.layout_of(ty)
                if lay.zero_size:
                    self._lower_dropped(node)
                    addr = self.new_addr()
                    self.emit(ConstScalar(addr, 0))
                    return addr
                raw = self._const_bytes(node, ty)
                if raw is not None:
                    addr = self.new_addr()
                    self.emit(ConstAddr(addr, raw, lay.align))
                    return addr
                assert lay.is_aggregate
                tmp = self.new_local("$rval", lay, "slot")
                self._lower_into(node, tmp)
                self.track_if_owning(tmp)
                return tmp

    def _lower_span_index(
        self, receiver: tir.Expr, recv_ty: tir.SpanType, index: tir.Expr
    ) -> tuple[int, int]:
        """Lower `span[index]`, leaving `span_slot` in `self.live` for caller."""
        span_slot = self.new_local("$span", self.layout_of(recv_ty), "slot")
        self._lower_into(receiver, span_slot)
        self.live.append(span_slot)
        idx = self._lower_scalar(index)
        limit = self.new_local("$len", self.layout_of(tir.USIZE), "scalar")
        self.emit(LoadScalar(limit, span_slot, self.ptr_size))
        self.emit(BoundsCheck(idx, limit))
        base = self.new_addr()
        self.emit(LoadScalar(base, span_slot, 0))
        stride = self.layout_of(recv_ty.element).stride
        if stride == 0:
            return base, span_slot
        out = self.new_addr()
        self.emit(IndexAddr(out, base, idx, stride))
        return out, span_slot

    def _try_arc_place(self, node: tir.Expr) -> tuple[int, int] | None:
        """If `node` is ARC-backed, return `(data_addr, ctrl)` with `ctrl` in `self.live`."""
        match node:
            case tir.Local(id=local_id) if local_id in self.escaped:
                lid = self.tir_locals[local_id]
                assert lid is not None
                ctrl = self.new_arc(self.sub(node.type))
                self.emit(RetainCtrl(ctrl, lid))
                self.live.append(ctrl)
                return self._as_addr(ctrl), ctrl
            case tir.Deref(operand=op) if self._is_strong_ptr(op.type):
                tmp = self.new_local("$ptr", self.layout_of(self.sub(op.type)), "slot")
                self._lower_into(op, tmp)
                data = self.new_addr()
                ctrl = self.new_arc(self.sub(node.type))
                self.emit(ExtractCtrl(ctrl, tmp, self.ptr_size, dst_data=data))
                self.live.append(ctrl)
                return data, ctrl
            case tir.Field(receiver=r, tag=tag, index=index):
                inner = self._try_arc_place(r)
                if inner is None:
                    return None
                off = self.layout_of(self.sub(r.type)).case_offsets[tag][index]
                return self._offset(inner[0], off), inner[1]
            case tir.Index(receiver=r, index=index):
                r_ty = self.sub(r.type)
                if isinstance(r_ty, tir.SpanType):
                    addr, span_slot = self._lower_span_index(r, r_ty, index)
                    self.consume_from_live(span_slot)
                    ctrl = self.new_arc(self.sub(node.type))
                    self.emit(ExtractCtrl(ctrl, span_slot, self.ptr_size * 2))
                    self.live.append(ctrl)
                    return self._as_addr(addr), ctrl
                assert isinstance(r_ty, tir.ArrayType)
                inner = self._try_arc_place(r)
                if inner is None:
                    return None
                return self._index_array(inner[0], r_ty, index), inner[1]
            case _:
                return None

    def _lower_arc_place(self, node: tir.Expr) -> tuple[int, int]:
        """Return `(data_addr, ctrl)` with `ctrl` pushed onto `self.live`."""
        found = self._try_arc_place(node)
        if found is not None:
            return found
        concrete = self.sub(node.type)
        lay = self.layout_of(concrete)
        if lay.zero_size:
            self._lower_dropped(node)
            ctrl = self._box_into_arc("$ctrl", concrete, None)
        else:
            val = self.new_value_local("$box", concrete)
            self._lower_into(node, val)
            ctrl = self._box_into_arc("$ctrl", concrete, val)
        self.live.append(ctrl)
        return self._as_addr(ctrl), ctrl

    def _is_strong_ptr(self, type_: tir.Type) -> bool:
        ty = self.sub(type_)
        return isinstance(ty, tir.PtrType) and ty.kind == "strong"

    def _lower_tag(self, subject: tir.Expr, dst: int) -> None:
        lay = self.layout_of(self.sub(subject.type))
        if lay.tag_size == 0:
            self._lower_dropped(subject)
            self.emit(ConstScalar(dst, 0))
            return
        with self.drop_scope():
            addr = self._lower_addr(subject)
            self.emit(LoadScalar(dst, addr, 0))

    def _lower_items(
        self,
        dst: int,
        tag: int | None,
        items: Iterable[tuple[tir.Expr, tir.Type, int]],
    ) -> None:
        mark = len(self.live)
        evaluated: list[tuple[int, int]] = []
        try:
            for expr, item_ty, offset in items:
                if self.layout_of(item_ty).zero_size:
                    self._lower_dropped(expr)
                    continue
                val = self.new_value_local("$item", item_ty)
                self._lower_into(expr, val)
                self.track_if_owning(val)
                evaluated.append((offset, val))
        except Diverged:
            del self.live[mark:]
            raise
        del self.live[mark:]
        self.emit(Assemble(dst, tag, tuple(evaluated)))

    def _lower_aggregate(
        self,
        node: tir.Build | tir.Array,
        concrete: tir.Type,
        dst: int | None,
        tag: int | None,
        items: Iterable[tuple[tir.Expr, tir.Type, int]],
    ) -> None:
        lay = self.layout_of(concrete)
        if lay.zero_size:
            for expr, _, _ in items:
                self._lower_dropped(expr)
            return
        assert dst is not None
        raw = self._const_bytes(node, concrete)
        if raw is not None:
            self.emit(InitBytes(dst, raw, lay.align))
            return
        self._lower_items(dst, tag, items)

    def _lower_build(
        self, node: tir.Build, concrete: tir.Type, dst: int | None
    ) -> None:
        assert isinstance(concrete, tir.DataType)
        lay = self.layout_of(concrete)
        declared = tir.case_fields_of(concrete, node.tag)
        offsets = lay.case_offsets[node.tag]
        self._lower_aggregate(
            node,
            concrete,
            dst,
            node.tag if lay.tag_size else None,
            ((expr, declared[idx].type, offsets[idx]) for idx, expr in node.fields),
        )

    def _lower_array(
        self, node: tir.Array, concrete: tir.Type, dst: int | None
    ) -> None:
        assert isinstance(concrete, tir.ArrayType)
        stride = self.layout_of(concrete.element).stride
        self._lower_aggregate(
            node,
            concrete,
            dst,
            None,
            ((e, concrete.element, i * stride) for i, e in enumerate(node.elements)),
        )

    def _const_bytes(self, expr: tir.Expr, concrete: tir.Type) -> bytes | None:
        lay = self.layout_of(concrete)
        if lay.has_arc:
            return None
        match expr:
            case tir.Const(value=None):
                return b""
            case tir.Const(value=value) if not isinstance(value, bytes):
                assert isinstance(concrete, tir.PrimitiveType)
                return struct.pack(prim_pack(concrete.name, self.lowerer.arch), value)
            case tir.Array(elements=elements):
                assert isinstance(concrete, tir.ArrayType)
                elem_lay = self.layout_of(concrete.element)
                pad = b"\x00" * (elem_lay.stride - elem_lay.size)
                buf = bytearray()
                for element in elements:
                    raw = self._const_bytes(element, concrete.element)
                    if raw is None:
                        return None
                    buf.extend(raw)
                    if pad:
                        buf.extend(pad)
                return bytes(buf)
            case tir.Build(tag=tag, fields=fields):
                assert isinstance(concrete, tir.DataType)
                buf = bytearray(lay.size)
                if lay.tag_size:
                    struct.pack_into("<I", buf, 0, tag)
                declared = tir.case_fields_of(concrete, tag)
                offsets = lay.case_offsets[tag]
                for idx, field_expr in fields:
                    raw = self._const_bytes(field_expr, declared[idx].type)
                    if raw is None:
                        return None
                    off = offsets[idx]
                    buf[off : off + len(raw)] = raw
                return bytes(buf)
            case _:
                return None

    def _lower_call(self, node: tir.Call | tir.TraitCall, dst: int | None) -> None:
        method_args = tuple(self.sub(a) for a in node.method_args)
        if isinstance(node, tir.Call):
            impl = node.impl
            impl_args = tuple(self.sub(a) for a in node.impl_args)
            impl_env = dict(zip(impl.formals, impl_args, strict=True))
            receiver_ty = tir.substitute(impl.target, impl_env)
            method = node.method
        else:
            receiver_ty = self.sub(node.receiver_type)
            impl, impl_args = tir.resolve_trait_impl(
                self.lowerer.impls_by_trait, node.trait, receiver_ty
            )
            method = impl.methods.get(node.method) or node.trait.methods[node.method]

        match method.body:
            case tir.PrimUnary(op=op):
                assert node.receiver is not None and dst is not None
                val = self._lower_scalar(node.receiver)
                self.emit(Unary(dst, op, val))
                return
            case tir.PrimBinary(op=op):
                assert node.receiver is not None and dst is not None
                lhs = self._lower_scalar(node.receiver)
                rhs = self._lower_scalar(node.arguments[0])
                self.emit(Binary(dst, op, lhs, rhs))
                return
            case tir.PrimConst(value=value):
                assert dst is not None
                if node.receiver is not None:
                    self._lower_dropped(node.receiver)
                for arg in node.arguments:
                    self._lower_dropped(arg)
                self.emit(ConstScalar(dst, value))
                return
            case tir.IntrinsicLink(link_name=link_name):
                self._lower_intrinsic(link_name, method_args, node, dst)
                return
            case _:
                pass

        callee = self.lowerer.request(
            Spec(method, impl, receiver_ty, impl_args, method_args)
        )
        is_extern = isinstance(method.body, tir.ExternLink)
        self._emit_call(callee, node, dst, borrow_args=is_extern)

    def _lower_intrinsic(
        self,
        link_name: str,
        method_args: tuple[tir.Type, ...],
        node: tir.Call | tir.TraitCall,
        dst: int | None,
    ) -> None:
        all_args = (
            (node.receiver, *node.arguments)
            if node.receiver is not None
            else node.arguments
        )
        if isinstance(self.lowerer, ConstLowerer) and link_name not in (
            "size_of",
            "align_of",
            "trap",
        ):
            self.emit(Call(dst, f"intrinsic {link_name}", ()))
            return
        match link_name:
            case "size_of":
                assert dst is not None
                self.emit(ConstScalar(dst, self.layout_of(method_args[0]).size))
                return
            case "align_of":
                assert dst is not None
                self.emit(ConstScalar(dst, self.layout_of(method_args[0]).align))
                return
            case "bytes_type_id":
                assert dst is not None
                self.emit(ConstScalar(dst, self.lowerer.intern_type_name("[]UInt8")))
                return
            case "span_type_id":
                assert dst is not None
                name = tir.describe(tir.SpanType(method_args[0]), qualified=True)
                self.emit(ConstScalar(dst, self.lowerer.intern_type_name(name)))
                return
            case "span_drop_fn":
                assert dst is not None
                elem_lay = self.layout_of(method_args[0])
                if elem_lay.arc is None:
                    self.emit(ConstScalar(dst, 0))
                    return
                span_drop = (elem_lay.align, elem_lay.stride, elem_lay.arc)
                key: object = ("span_drop_fn", span_drop)
                callee = self.lowerer.request_intrinsic(
                    key,
                    f"__intrinsic.span_drop_fn.{len(self.lowerer.intrinsics)}",
                    "span_drop_fn",
                    (),
                    "i32",
                    span_drop=span_drop,
                )
                self.emit(Call(dst, callee, ()))
                return
            case "trap":
                self.emit(Unreachable())
                raise Diverged
            case "id":
                assert dst is not None
                self._lower_into(all_args[0], dst)
                return
            case "word0" | "word1" | "word2":
                assert dst is not None
                word_off = int(link_name[-1]) * self.ptr_size
                with self.drop_scope():
                    addr = self._lower_addr(all_args[0])
                    self.emit(LoadScalar(dst, addr, word_off))
                return
            case _:
                pass

        res_ty = self.sub(node.type)
        res_lay = self.layout_of(res_ty)
        wasm_params: tuple[ValType, ...] = tuple(
            lay.scalar if lay.scalar is not None else self.lowerer.ptr_vt
            for a in all_args
            if not (lay := self.layout_of(self.sub(a.type))).zero_size
        )
        key = (link_name, wasm_params, res_lay.scalar, res_lay.is_aggregate)
        callee = self.lowerer.request_intrinsic(
            key,
            f"__intrinsic.{link_name}",
            link_name,
            wasm_params,
            res_lay.scalar,
            returns_aggregate=res_lay.is_aggregate,
        )
        self._emit_call(callee, node, dst, borrow_args=False)

    def _emit_call(
        self,
        callee: str,
        node: tir.Call | tir.TraitCall,
        dst: int | None,
        *,
        borrow_args: bool,
    ) -> None:
        with self.drop_scope():
            arg_ids: list[int] = []
            if isinstance(node.receiver, tir.RawAddrOf):
                raw_addr = self._as_addr(self._lower_addr(node.receiver.target))
                arg_ids.append(raw_addr)
                remaining = node.arguments
            else:
                remaining = (
                    (node.receiver, *node.arguments)
                    if node.receiver is not None
                    else node.arguments
                )
            arg_mark = len(self.live)
            for arg in remaining:
                arg_ty = self.sub(arg.type)
                if self.layout_of(arg_ty).zero_size:
                    self._lower_dropped(arg)
                    continue
                val = self.new_value_local("$arg", arg_ty)
                self._lower_into(arg, val)
                self.track_if_owning(val)
                arg_ids.append(val)
            if not borrow_args:
                del self.live[arg_mark:]
            self.emit(Call(dst, callee, tuple(arg_ids)))
            if self.sub(node.type) == tir.NEVER:
                raise Diverged


#
# Static ARC ownership verifier (`mir.Function -> None`)
#


def verify_function(
    fn: Function,
    borrow_callees: frozenset[str],
    never_callees: frozenset[str],
) -> None:
    """Verify every path balances ARC retains, moves, and drops with zero leaks."""

    def is_owning(lid: int) -> bool:
        decl = fn.locals[lid]
        return decl.storage == "arc" or (decl.storage == "slot" and decl.layout.has_arc)

    def check_id(lid: int) -> None:
        if not (0 <= lid < len(fn.locals)):
            raise InternalError(f"MIR verify ({fn.name}): invalid local {lid}")

    def own(owned: set[int], lid: int, where: str) -> None:
        check_id(lid)
        if not is_owning(lid):
            return
        if lid in owned:
            raise InternalError(
                f"MIR verify ({fn.name}): overwriting owned local {lid} at {where}"
            )
        owned.add(lid)

    def consume(owned: set[int], lid: int, where: str) -> None:
        check_id(lid)
        if not is_owning(lid):
            return
        if lid not in owned:
            raise InternalError(
                f"MIR verify ({fn.name}): use/drop of unowned local {lid} at {where}"
            )
        owned.remove(lid)

    def require_live(owned: set[int], lid: int, where: str) -> None:
        check_id(lid)
        if is_owning(lid) and lid not in owned:
            raise InternalError(
                f"MIR verify ({fn.name}): read of unowned local {lid} at {where}"
            )

    def require_addr(owned: set[int], lid: int, where: str) -> None:
        require_live(owned, lid, where)
        if fn.locals[lid].storage not in ("addr", "slot", "arc"):
            raise InternalError(
                f"MIR verify ({fn.name}): non-address local {lid} at {where}"
            )

    def walk(
        stmts: tuple[Stmt, ...],
        owned: set[int],
        loop_entry: dict[int, frozenset[int]],
        broke: set[int],
    ) -> tuple[bool, set[int]]:
        for stmt in stmts:
            match stmt:
                case ConstScalar(dst=dst) | ConstAddr(dst=dst):
                    check_id(dst)
                case InitBytes(dst=dst):
                    own(owned, dst, "InitBytes")
                case (
                    CopyScalar(dst=dst, src=src)
                    | Unary(dst=dst, operand=src)
                    | Convert(dst=dst, operand=src)
                ):
                    check_id(dst)
                    check_id(src)
                case Binary(dst=dst, left=left, right=right):
                    check_id(dst)
                    check_id(left)
                    check_id(right)
                case OffsetAddr(dst=dst, base=base):
                    check_id(dst)
                    require_addr(owned, base, "OffsetAddr")
                case IndexAddr(dst=dst, base=base, index=idx):
                    check_id(dst)
                    require_addr(owned, base, "IndexAddr")
                    check_id(idx)
                case BoundsCheck(index=idx, limit=limit, const_limit=const_limit):
                    check_id(idx)
                    if not const_limit:
                        check_id(limit)
                case LoadScalar(dst=dst, addr=addr):
                    check_id(dst)
                    require_addr(owned, addr, "LoadScalar")
                case StoreScalar(addr=addr, src=src):
                    require_addr(owned, addr, "StoreScalar")
                    check_id(src)
                case CloneMem(dst=dst, src=src):
                    require_addr(owned, src, "CloneMem")
                    own(owned, dst, "CloneMem")
                case OverwriteMem(dst_addr=dst_addr, src=src):
                    require_addr(owned, dst_addr, "OverwriteMem")
                    consume(owned, src, "OverwriteMem")
                case BoxArc(dst_ctrl=dst_ctrl, src=src):
                    if src is not None:
                        consume(owned, src, "BoxArc")
                    own(owned, dst_ctrl, "BoxArc")
                case RetainCtrl(dst_ctrl=dst_ctrl, src_ctrl=src_ctrl):
                    require_live(owned, src_ctrl, "RetainCtrl")
                    own(owned, dst_ctrl, "RetainCtrl")
                case ExtractCtrl(dst_ctrl=dst_ctrl, src=src, dst_data=dst_data):
                    if dst_data is not None:
                        check_id(dst_data)
                    consume(owned, src, "ExtractCtrl")
                    own(owned, dst_ctrl, "ExtractCtrl")
                case MakeFatPtr(dst=dst, data=data, ctrl=ctrl, length=length):
                    if data is not None:
                        check_id(data)
                    if length is not None:
                        check_id(length)
                    if ctrl is not None:
                        consume(owned, ctrl, "MakeFatPtr")
                    own(owned, dst, "MakeFatPtr")
                case Assemble(dst=dst, fields=fields):
                    for _, val in fields:
                        consume(owned, val, "Assemble")
                    own(owned, dst, "Assemble")
                case Drop(local=local):
                    consume(owned, local, "Drop")
                case Call(dst=dst, callee=callee, args=args):
                    if callee in borrow_callees:
                        for a in args:
                            require_live(owned, a, "Call(extern)")
                    else:
                        for a in args:
                            consume(owned, a, "Call")
                    if callee in never_callees:
                        return True, owned
                    if dst is not None:
                        own(owned, dst, "Call")
                case If(cond=cond, then=then, otherwise=otherwise):
                    check_id(cond)
                    t_div, t_owned = walk(then, set(owned), loop_entry, broke)
                    e_div, e_owned = walk(otherwise, set(owned), loop_entry, broke)
                    if t_div and e_div:
                        return True, owned
                    if t_div:
                        owned = e_owned
                    elif e_div:
                        owned = t_owned
                    else:
                        if t_owned != e_owned:
                            raise InternalError(
                                f"MIR verify ({fn.name}): branch ownership mismatch"
                                f" {t_owned} vs {e_owned}"
                            )
                        owned = t_owned
                case Loop(label=label, body=body):
                    expected = frozenset(owned)
                    loop_entry[label] = expected
                    b_div, b_owned = walk(body, set(owned), loop_entry, broke)
                    del loop_entry[label]
                    if not b_div and frozenset(b_owned) != expected:
                        raise InternalError(
                            f"MIR verify ({fn.name}): loop {label} leaked/consumed"
                            f" ownership {b_owned} != {expected}"
                        )
                    if label not in broke:
                        return True, owned
                    broke.discard(label)
                case Break(label=label):
                    if frozenset(owned) != loop_entry[label]:
                        raise InternalError(
                            f"MIR verify ({fn.name}): break {label} ownership mismatch"
                            f" {owned} != {loop_entry[label]}"
                        )
                    broke.add(label)
                    return True, owned
                case Continue(label=label):
                    if frozenset(owned) != loop_entry[label]:
                        raise InternalError(
                            f"MIR verify ({fn.name}): continue {label} ownership"
                            f" mismatch {owned} != {loop_entry[label]}"
                        )
                    return True, owned
                case Return(value=value):
                    if value is not None:
                        check_id(value)
                    if owned:
                        raise InternalError(
                            f"MIR verify ({fn.name}): leaked owned locals on return:"
                            f" {owned}"
                        )
                    return True, owned
                case Unreachable():
                    return True, owned
        return False, owned

    initial = {lid for lid in fn.param_locals if is_owning(lid)}
    diverged, remaining = walk(fn.body, initial, {}, set())
    if not diverged and remaining:
        raise InternalError(
            f"MIR verify ({fn.name}): leaked owned locals at end of function:"
            f" {remaining}"
        )


#
# ARC plan helpers and shared layout tables
#


SPECIALIZATION_LIMIT = 128
ARC_HEADER_SIZE = 16

PRIM_LAYOUT: Mapping[vocab.PrimitiveType, tuple[ValType, int]] = {
    "Bool": ("i32", 1),
    "UInt8": ("i32", 1),
    "Int8": ("i32", 1),
    "UInt16": ("i32", 2),
    "Int16": ("i32", 2),
    "Int32": ("i32", 4),
    "UInt32": ("i32", 4),
    "Float32": ("f32", 4),
    "Int64": ("i64", 8),
    "UInt64": ("i64", 8),
    "Float64": ("f64", 8),
}

PRIM_PACK: Mapping[vocab.PrimitiveType, str] = {
    "Bool": "<B",
    "UInt8": "<B",
    "Int8": "<b",
    "UInt16": "<H",
    "Int16": "<h",
    "Int32": "<i",
    "UInt32": "<I",
    "Float32": "<f",
    "Int64": "<q",
    "UInt64": "<Q",
    "Float64": "<d",
}


def prim_layout(name: vocab.PrimitiveType, arch: vocab.Arch) -> tuple[ValType, int]:
    if name == "USize":
        return ("i64", 8) if arch == "wasm64" else ("i32", 4)
    return PRIM_LAYOUT[name]


def prim_pack(name: vocab.PrimitiveType, arch: vocab.Arch) -> str:
    if name == "USize":
        return "<Q" if arch == "wasm64" else "<I"
    return PRIM_PACK[name]


def align_up(offset: int, align: int) -> int:
    return (offset + align - 1) & ~(align - 1)


def append_arc_field(
    items: list[tuple[int, ArcPlan]], offset: int, plan: ArcPlan
) -> None:
    match plan:
        case ArcWord(offset=inner, weak=weak):
            items.append((0, ArcWord(offset + inner, weak=weak)))
        case ArcFields(fields=sub):
            for sub_off, sub_plan in sub:
                append_arc_field(items, offset + sub_off, sub_plan)
        case _:
            items.append((offset, plan))


def collapse_arc_fields(items: list[tuple[int, ArcPlan]]) -> ArcPlan | None:
    if not items:
        return None
    if len(items) == 1 and items[0][0] == 0:
        return items[0][1]
    return ArcFields(tuple(items))


def arc_plan_kinds(plan: ArcPlan) -> tuple[bool, bool]:
    """Return `(has_strong, has_weak)` for an `ArcPlan`."""
    match plan:
        case ArcWord(weak=weak):
            return (not weak, weak)
        case ArcFields(fields=fields):
            s = w = False
            for _, sub in fields:
                sub_s, sub_w = arc_plan_kinds(sub)
                s = s or sub_s
                w = w or sub_w
            return s, w
        case ArcArray(element=elem):
            return arc_plan_kinds(elem)
        case ArcCases(cases=cases):
            s = w = False
            for _, sub in cases:
                sub_s, sub_w = arc_plan_kinds(sub)
                s = s or sub_s
                w = w or sub_w
            return s, w
