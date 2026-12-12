"""Raw ANF MIR lowering (`tir.Program -> mir.Program`).

Resolves monomorphization, natural C layouts, `BoxDesc` / `SpanBufDesc`
metadata, `RcPlan` drop trees, extern ABI, and zero-size erasure so downstream
passes (`perceus.py`, `llvm.py`) never import `tir`.
"""

import struct
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from . import tir, vocab
from .excepts import InternalError, UserError

__all__ = [
    "PTR_SIZE",
    "SPECIALIZATION_LIMIT",
    "AllocArc",
    "ArrayToSpan",
    "Assemble",
    "Await",
    "Binary",
    "BoxDesc",
    "Call",
    "CallInto",
    "ConstArc",
    "ConstBytes",
    "ConstScalar",
    "ContBind",
    "ContResume",
    "Convert",
    "Drop",
    "Dup",
    "ExternAbi",
    "ExternDirect",
    "ExternFunc",
    "ExternOptionRef",
    "ExternRef",
    "Function",
    "If",
    "IndexLoad",
    "InitBytes",
    "Layout",
    "LoadArc",
    "LoadTag",
    "LocalDecl",
    "Move",
    "Program",
    "Project",
    "RcArc",
    "RcArray",
    "RcCases",
    "RcCont",
    "RcDrop",
    "RcFields",
    "RcHostRef",
    "RcPlan",
    "RcReuse",
    "RcSpan",
    "Return",
    "SpanAlloc",
    "SpanBufDesc",
    "SpanLen",
    "SpanRaw",
    "SpanSet",
    "SpanSubspan",
    "Stmt",
    "Storage",
    "StoreArc",
    "TailCall",
    "TakeArc",
    "TaskRun",
    "TaskStart",
    "Unary",
    "Unreachable",
    "ValType",
    "WriteArcHole",
    "align_up",
    "lower",
    "prim_layout",
]


#
# Public API
#


def lower(program: tir.Program) -> Program:
    """Specialize reachable functions into raw value-level ANF MIR (no RC ops)."""
    return Lowerer(program).lower()


#
# Layouts, RC plans, heap descriptors, locals, extern ABI, and program records
#


type ValType = Literal["i32", "i64", "f32", "f64", "ptr"]
type Storage = Literal["scalar", "slot"]


@dataclass(frozen=True)
class RcArc:
    """An 8-byte stb-style `Arc<T>` pointer (`rc` at `ptr - 8`)."""

    offset: int
    box_id: int
    nullable: bool = False


@dataclass(frozen=True)
class RcSpan:
    """A 24-byte `Span<T>` descriptor (`{ data, len, box }`, `box` at `offset + 16`)."""

    offset: int
    span_id: int


@dataclass(frozen=True)
class RcHostRef:
    """An 8-byte stb-style `VoluteHostRef` pointer (`rc` at `ptr - 8`)."""

    offset: int
    nullable: bool = False


@dataclass(frozen=True)
class RcCont:
    """An 8-byte stb-style one-shot `Cont<T>` pointer (`rc` at `ptr - 8`)."""

    offset: int
    nullable: bool = False


@dataclass(frozen=True)
class RcReuse:
    """An 8-byte nullable reuse token pointing to a uniquely owned `Arc` payload buffer."""

    box_id: int


@dataclass(frozen=True)
class RcDrop:
    """A value with a `Drop::drop` impl plus any inner RC child fields."""

    drop_fn: str
    size: int
    align: int
    inner: RcPlan | None


@dataclass(frozen=True)
class RcFields:
    """RC-bearing fields of a struct or flattened composite."""

    fields: tuple[tuple[int, RcPlan], ...]


@dataclass(frozen=True)
class RcArray:
    """Fixed-length array of RC-bearing elements."""

    length: int
    stride: int
    element: RcPlan


@dataclass(frozen=True)
class RcCases:
    """Tagged enum whose listed `(tag, plan)` cases carry RC or `Drop` values."""

    cases: tuple[tuple[int, RcPlan], ...]


type RcPlan = (
    RcArc
    | RcSpan
    | RcHostRef
    | RcCont
    | RcReuse
    | RcDrop
    | RcFields
    | RcArray
    | RcCases
)


@dataclass(frozen=True)
class Layout:
    """Natural C memory layout and structural RC/Drop plan of a concrete type."""

    size: int
    align: int
    scalar: ValType | None
    prim: vocab.PrimitiveType | None = None
    rc: RcPlan | None = None
    case_offsets: tuple[tuple[int, ...], ...] = ()
    tag_size: int = 0
    nullable_null_tag: int | None = None

    @property
    def zero_size(self) -> bool:
        return self.size == 0

    @property
    def is_aggregate(self) -> bool:
        return self.size > 0 and self.scalar is None

    @property
    def has_rc(self) -> bool:
        return self.rc is not None


@dataclass(frozen=True)
class BoxDesc:
    """Heap layout of an stb-style `Arc<T>` allocation (`rc` at `ptr - 8`)."""

    id: int
    name: str
    payload: Layout
    header: int


@dataclass(frozen=True)
class SpanBufDesc:
    """Heap layout of an stb-style `ArrayBuf<T>` (`backing_len` at `-16`, `rc` at `-8`)."""

    id: int
    name: str
    element: Layout
    header: int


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
    result_rc: RcPlan | None = None
    noa: bool = False
    borrowed_params: tuple[int, ...] = ()


@dataclass(frozen=True)
class ExternDirect:
    valtype: ValType
    prim: vocab.PrimitiveType | None = None


@dataclass(frozen=True)
class ExternRef:
    pass


@dataclass(frozen=True)
class ExternOptionRef:
    pass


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
    externs: tuple[ExternFunc, ...]
    boxes: tuple[BoxDesc, ...] = ()
    span_bufs: tuple[SpanBufDesc, ...] = ()
    config: vocab.BuildConfig = vocab.DEFAULT_CONFIG


#
# MIR statements (value-level ANF; `perceus.py` turns shared `Move` into `Dup`,
# inserts `Drop`, promotes `TailCall`, and annotates `Call.live_rc`)
#


@dataclass(frozen=True)
class ConstScalar:
    dst: int
    value: int | float | bool


@dataclass(frozen=True)
class ConstBytes:
    """Write a static immortal byte span `(data, len, null)` into `dst`."""

    dst: int
    content: bytes


@dataclass(frozen=True)
class ConstArc:
    """Write a static immortal `Arc<T>` pointer (`rc = -1` in rodata) into `dst`."""

    dst: int
    content: bytes
    box_id: int


@dataclass(frozen=True)
class InitBytes:
    """Initialize a non-RC aggregate slot `dst` from constant bytes."""

    dst: int
    content: bytes
    align: int


@dataclass(frozen=True)
class Move:
    """Transfer value from `src` to `dst` without changing refcounts."""

    dst: int
    src: int


@dataclass(frozen=True)
class Dup:
    """Copy `src` into fresh local `dst` and retain all RC refs inside `dst`."""

    dst: int
    src: int


@dataclass(frozen=True)
class Drop:
    """Consume and release an owned RC/`Drop` local."""

    local: int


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
class LoadTag:
    """Read the `i32` enum discriminant tag at offset 0 of borrowed `src`."""

    dst: int
    src: int


@dataclass(frozen=True)
class Project:
    """Copy a field at byte `offset` of borrowed `src` into `dst` (retaining RC)."""

    dst: int | None
    src: int
    offset: int


@dataclass(frozen=True)
class IndexLoad:
    """Bounds-check `index` against borrowed `src` and copy element into `dst`."""

    dst: int | None
    src: int | None
    index: int
    is_span: bool
    stride: int
    array_len: int | None = None


@dataclass(frozen=True)
class Assemble:
    """Construct a struct, enum case, or fixed array in `dst`, consuming all fields."""

    dst: int
    tag: int | None
    fields: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class AllocArc:
    """Allocate (or reuse via `reuse`) an stb-style `Arc<T>` box (`rc = 1`), consuming `src`."""

    dst: int
    src: int | None
    box_id: int
    reuse: int | None = None


@dataclass(frozen=True)
class LoadArc:
    """Copy payload `T` out of borrowed `Arc<T>` `src` into `dst` (retaining RC)."""

    dst: int | None
    src: int
    box_id: int


@dataclass(frozen=True)
class TakeArc:
    """Consume `src: Arc<T>`: move out uncounted (keeping `token` or freeing) if unique, else retain+dec."""

    dst: int
    token: int | None
    src: int
    box_id: int


@dataclass(frozen=True)
class ArrayToSpan:
    """Move fixed array `src` into a fresh `ArrayBuf<T>` span in `dst`."""

    dst: int
    src: int | None
    length: int
    span_id: int


@dataclass(frozen=True)
class SpanAlloc:
    """Allocate a `Span<T>` of `count` copies of borrowed `fill` in `dst`."""

    dst: int
    count: int
    fill: int | None
    span_id: int


@dataclass(frozen=True)
class SpanLen:
    """Load `USize` length of borrowed `Span<T>` `src` into `dst`."""

    dst: int
    src: int


@dataclass(frozen=True)
class SpanRaw:
    """Load opaque `Ptr<T>` data pointer of borrowed `Span<T>` `src` into `dst`."""

    dst: int
    src: int


@dataclass(frozen=True)
class SpanSubspan:
    """Bounds-checked O(1) view of owned `Span<T>` `src` into `dst`."""

    dst: int
    src: int
    start: int
    length: int
    span_id: int


@dataclass(frozen=True)
class SpanSet:
    """Perceus COW update of owned `Span<T>` `src` at `index` with owned `value`."""

    dst: int
    src: int
    index: int
    value: int | None
    span_id: int


@dataclass(frozen=True)
class Call:
    dst: int | None
    callee: str
    args: tuple[int, ...]
    live_rc: tuple[int, ...] = ()


@dataclass(frozen=True)
class TailCall:
    """Guaranteed O(1)-stack tail call (`tail call tailcc`) consuming `args`."""

    callee: str
    args: tuple[int, ...]


@dataclass(frozen=True)
class WriteArcHole:
    """TRMC: allocate/reuse `Arc<T>` with a `NULL` hole at `hole_offset`, store it into `*out_ptr`, and yield `&box[hole_offset]` in `next_out`."""

    next_out: int
    out_ptr: int
    box_id: int
    tag: int | None
    fields: tuple[tuple[int, int], ...]
    hole_offset: int
    reuse: int | None = None


@dataclass(frozen=True)
class StoreArc:
    """TRMC base case: move owning `src: Arc<T>` into `*out_ptr`."""

    out_ptr: int
    src: int


@dataclass(frozen=True)
class CallInto:
    """TRMC wrapper call: initialize `dst: Arc<T>` to `NULL`, call `callee(&dst, *args)` with unwind cleanup on `dst`."""

    dst: int
    callee: str
    args: tuple[int, ...]
    live_rc: tuple[int, ...] = ()


@dataclass(frozen=True)
class Await:
    """Suspend current fiber, passing `Cont<T>` to `callee(*args, cont)` on trampoline."""

    dst: int | None
    callee: str
    args: tuple[int, ...]
    live_rc: tuple[int, ...] = ()
    returns_never: bool = False


@dataclass(frozen=True)
class TaskStart:
    """Create a `Task` running `entry_fn(body)` on a `stack_size`-byte fiber stack."""

    dst: int
    body: int | None
    stack_size: int
    entry_fn: str


@dataclass(frozen=True)
class TaskRun:
    """Consume and execute `task` on the fiber trampoline."""

    task: int
    live_rc: tuple[int, ...] = ()


@dataclass(frozen=True)
class ContResume:
    """Consume `cont` and `value`, resuming the suspended fiber (traps on 2nd call)."""

    cont: int
    value: int | None
    live_rc: tuple[int, ...] = ()


@dataclass(frozen=True)
class ContBind:
    """Consume `cont` and `value`, producing a `Task` that resumes the fiber."""

    dst: int
    cont: int
    value: int | None


@dataclass(frozen=True)
class If:
    cond: int
    then: tuple[Stmt, ...]
    otherwise: tuple[Stmt, ...]


@dataclass(frozen=True)
class Return:
    value: int | None


@dataclass(frozen=True)
class Unreachable:
    pass


type Stmt = (
    ConstScalar
    | ConstBytes
    | ConstArc
    | InitBytes
    | Move
    | Dup
    | Drop
    | Unary
    | Binary
    | Convert
    | LoadTag
    | Project
    | IndexLoad
    | Assemble
    | AllocArc
    | LoadArc
    | TakeArc
    | ArrayToSpan
    | SpanAlloc
    | SpanLen
    | SpanRaw
    | SpanSubspan
    | SpanSet
    | Call
    | TailCall
    | WriteArcHole
    | StoreArc
    | CallInto
    | Await
    | TaskStart
    | TaskRun
    | ContResume
    | ContBind
    | If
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
    impl_args: tuple[tir.GenericArg, ...]
    method_args: tuple[tir.GenericArg, ...]

    @property
    def name(self) -> str:
        if self.impl.trait is not None:
            impl_env = dict(zip(self.impl.formals, self.impl_args, strict=True))
            trait_ref = tir.substitute_trait(self.impl.trait, impl_env)
            via = f" as {tir.describe_trait(trait_ref, qualified=True)}"
        else:
            via = ""
        spelled = ", ".join(
            tir.describe_arg(a, qualified=True) for a in self.method_args
        )
        suffix = f"<{spelled}>" if self.method_args else ""
        return (
            f"{tir.describe(self.receiver, qualified=True)}{via}"
            f".{self.method.name}{suffix}"
        )


@dataclass
class Lowerer:
    program: tir.Program
    layouts: dict[tir.Type, Layout] = field(default_factory=dict)
    visiting: set[tir.Type] = field(default_factory=set)
    functions: list[Function] = field(default_factory=list)
    externs: list[ExternFunc] = field(default_factory=list)
    started: set[str] = field(default_factory=set)
    method_counts: dict[tir.MethodDecl, int] = field(default_factory=dict)
    pending: list[Spec] = field(default_factory=list)
    box_ids: dict[tir.Type, int] = field(default_factory=dict)
    pending_boxes: list[tir.Type] = field(default_factory=list)
    box_descs: dict[int, BoxDesc] = field(default_factory=dict)
    span_ids: dict[tir.Type, int] = field(default_factory=dict)
    pending_spans: list[tir.Type] = field(default_factory=list)
    span_descs: dict[int, SpanBufDesc] = field(default_factory=dict)

    def lower(self) -> Program:
        main = self.program.entry
        assert isinstance(main.owner, tir.ImplDecl)
        root = Spec(main, main.owner, main.self_type, (), ())
        exports: dict[str, str] = {root.name: "main"}
        self.pending.append(root)
        while self.pending or self.pending_boxes or self.pending_spans:
            while self.pending:
                spec = self.pending.pop()
                if spec.name not in self.started:
                    self._specialize(spec, export=exports.get(spec.name))
            while self.pending_boxes:
                target = self.pending_boxes.pop()
                bid = self.box_ids[target]
                if bid not in self.box_descs:
                    payload = self.layout_of(target)
                    self.box_descs[bid] = BoxDesc(
                        id=bid,
                        name=tir.describe(target, qualified=True),
                        payload=payload,
                        header=max(PTR_SIZE, payload.align),
                    )
            while self.pending_spans:
                elem_ty = self.pending_spans.pop()
                sid = self.span_ids[elem_ty]
                if sid not in self.span_descs:
                    elem = self.layout_of(elem_ty)
                    self.span_descs[sid] = SpanBufDesc(
                        id=sid,
                        name=tir.describe(elem_ty, qualified=True),
                        element=elem,
                        header=max(PTR_SIZE * 2, elem.align),
                    )
        boxes = tuple(self.box_descs[i] for i in range(len(self.box_descs)))
        span_bufs = tuple(self.span_descs[i] for i in range(len(self.span_descs)))
        return Program(
            functions=tuple(self.functions),
            externs=tuple(self.externs),
            boxes=boxes,
            span_bufs=span_bufs,
            config=self.program.config,
        )

    def request(self, spec: Spec) -> str:
        if spec.name not in self.started:
            self.pending.append(spec)
        return spec.name

    def box_id_of(self, target: tir.Type) -> int:
        if target not in self.box_ids:
            self.box_ids[target] = len(self.box_ids)
            self.pending_boxes.append(target)
        return self.box_ids[target]

    def span_id_of(self, element: tir.Type) -> int:
        if element not in self.span_ids:
            self.span_ids[element] = len(self.span_ids)
            self.pending_spans.append(element)
        return self.span_ids[element]

    def layout_of(self, type_: tir.Type) -> Layout:
        if type_ in self.layouts:
            return self.layouts[type_]
        match type_:
            case tir.PrimitiveType(name="Unit" | "Never"):
                lay = Layout(0, 1, None)
            case tir.PrimitiveType(name=name):
                vt, size = prim_layout(name)
                lay = Layout(size, size, vt, prim=name)
            case tir.SpanType(element=element):
                sid = self.span_id_of(element)
                lay = Layout(PTR_SIZE * 3, PTR_SIZE, None, rc=RcSpan(0, sid))
            case tir.ArcType(target=target):
                bid = self.box_id_of(target)
                lay = Layout(PTR_SIZE, PTR_SIZE, "ptr", rc=RcArc(0, bid))
            case tir.PtrType():
                lay = Layout(PTR_SIZE, PTR_SIZE, "ptr")
            case tir.ContType():
                lay = Layout(PTR_SIZE, PTR_SIZE, "ptr", rc=RcCont(0))
            case tir.ArrayType(element=element, length=length):
                assert isinstance(length, tir.ValueConst) and isinstance(
                    length.value, int
                )
                count = length.value
                if count >= 1 << 63:
                    raise UserError(
                        self.program.entry.loc,
                        "array-too-long",
                        f"array {tir.describe(type_)} exceeds 64-bit size limit",
                    )
                elem = self.layout_of(element) if count > 0 else None
                if elem is None or elem.zero_size:
                    lay = Layout(0, 1, None)
                else:
                    total = count * elem.size
                    if total >= 1 << 63:
                        raise UserError(
                            self.program.entry.loc,
                            "array-too-long",
                            f"array {tir.describe(type_)} exceeds 64-bit size limit",
                        )
                    rc = (
                        RcArray(count, elem.size, elem.rc)
                        if elem.rc is not None
                        else None
                    )
                    lay = Layout(total, elem.align, None, rc=rc)
            case tir.DataType(decl=tir.ExternStructDecl()):
                lay = Layout(PTR_SIZE, PTR_SIZE, "ptr", rc=RcHostRef(0))
            case tir.DataType(decl=decl):
                if type_ in self.visiting:
                    raise UserError(
                        decl.loc,
                        "infinite-size",
                        f"{tir.describe(type_)} has infinite size;"
                        f" break the cycle with Arc<{tir.describe(type_)}>",
                    )
                self.visiting.add(type_)
                try:
                    lay = self._data_layout(type_)
                finally:
                    self.visiting.discard(type_)
            case _:
                raise InternalError(f"cannot lay out {type_}")
        self.layouts[type_] = lay
        return lay

    def _pack_fields(
        self, field_types: Iterable[tir.Type], *, start: int = 0
    ) -> tuple[tuple[int, ...], int, int, RcPlan | None]:
        offset, max_align = start, 1
        offsets: list[int] = []
        rc_items: list[tuple[int, RcPlan]] = []
        for ty in field_types:
            fl = self.layout_of(ty)
            offset = align_up(offset, fl.align)
            offsets.append(offset)
            if fl.rc is not None:
                append_rc_field(rc_items, offset, fl.rc)
            offset += fl.size
            max_align = max(max_align, fl.align)
        return tuple(offsets), offset, max_align, collapse_rc_fields(rc_items)

    def _data_layout(self, type_: tir.DataType) -> Layout:
        cases = tir.cases_of(type_)
        drop_found = tir.resolve_drop_impl(
            self.program.impls_by_trait, self.program.drop_trait, type_
        )
        # Nullable-pointer optimization: 2-case enum with 1 empty case + 1 single
        # non-null RC pointer payload (and no custom `Drop`) fits in 1 scalar `ptr`.
        if len(cases) == 2 and drop_found is None:
            case_non_zero: list[list[Layout]] = [
                [fl for f in fields if not (fl := self.layout_of(f.type)).zero_size]
                for _, _, fields in cases
            ]
            for null_tag in (0, 1):
                some_tag = 1 - null_tag
                if not case_non_zero[null_tag] and len(case_non_zero[some_tag]) == 1:
                    inner_lay = case_non_zero[some_tag][0]
                    if (
                        inner_lay.scalar == "ptr"
                        and isinstance(inner_lay.rc, RcArc | RcHostRef | RcCont)
                        and not inner_lay.rc.nullable
                    ):
                        return Layout(
                            size=PTR_SIZE,
                            align=PTR_SIZE,
                            scalar="ptr",
                            rc=replace(inner_lay.rc, offset=0, nullable=True),
                            case_offsets=tuple(
                                tuple(0 for _ in fields) for _, _, fields in cases
                            ),
                            tag_size=0,
                            nullable_null_tag=null_tag,
                        )

        tag_size = 4 if len(cases) > 1 else 0
        max_align, max_end = (4 if tag_size else 1), tag_size
        case_offsets: list[tuple[int, ...]] = []
        rc_cases: list[tuple[int, RcPlan]] = []
        for _, tag, fields in cases:
            offsets, end, align, rc = self._pack_fields(
                (f.type for f in fields), start=tag_size
            )
            case_offsets.append(offsets)
            max_align = max(max_align, align)
            max_end = max(max_end, end)
            if rc is not None:
                rc_cases.append((tag, rc))
        size = align_up(max_end, max_align) if max_end > 0 else 0
        align = max_align if size else 1
        if not rc_cases:
            inner: RcPlan | None = None
        elif tag_size == 0:
            inner = rc_cases[0][1]
        else:
            inner = RcCases(tuple(rc_cases))
        if drop_found is not None:
            drop_method, drop_impl, impl_args = drop_found
            drop_name = self.request(Spec(drop_method, drop_impl, type_, impl_args, ()))
            if size == 0:
                size = 1
            plan: RcPlan | None = RcDrop(drop_name, size, align, inner)
        else:
            plan = inner
        return Layout(
            size=size,
            align=align,
            scalar=None,
            rc=plan,
            case_offsets=tuple(case_offsets),
            tag_size=tag_size,
        )

    def _extern_abi(self, ty: tir.Type) -> ExternAbi | None:
        lay = self.layout_of(ty)
        if lay.zero_size:
            return None
        if tir.is_extern_struct(ty):
            return ExternRef()
        if tir.extern_option_inner(ty) is not None:
            return ExternOptionRef()
        return ExternDirect(lay.scalar or "ptr", prim=lay.prim)

    def _specialize(self, spec: Spec, export: str | None = None) -> None:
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
        method = spec.method
        if method.owner is spec.impl:
            env: dict[tir.GenericParam, tir.GenericArg] = {
                **dict(zip(spec.impl.formals, spec.impl_args, strict=True)),
                **dict(zip(method.formals, spec.method_args, strict=True)),
            }
        else:
            assert spec.impl.trait is not None
            impl_env = dict(zip(spec.impl.formals, spec.impl_args, strict=True))
            trait_ref = tir.substitute_trait(spec.impl.trait, impl_env)
            env = {
                trait_ref.decl.self_param: spec.receiver,
                **dict(zip(trait_ref.decl.formals, trait_ref.args, strict=True)),
                **dict(zip(method.formals, spec.method_args, strict=True)),
            }

        res_ty = tir.substitute(method.result, env)
        res_lay = self.layout_of(res_ty)
        param_types: list[tir.Type] = []
        if method.has_self:
            param_types.append(spec.receiver)
        param_types.extend(tir.substitute(p_type, env) for _, p_type in method.params)
        for p_ty in param_types:
            self.layout_of(p_ty)

        is_drop_impl = (
            spec.impl.trait is not None
            and spec.impl.trait.decl is self.program.drop_trait
            and method.name == "drop"
        )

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
                fn = FnLowerer(lowerer=self, env=env).lower_function(
                    spec.name,
                    tuple(param_types),
                    res_ty,
                    body,
                    export,
                    strip_self_drop=is_drop_impl,
                    noa=method.noa,
                )
                self.functions.append(fn)


#
# Function-body lowering (`tir.Expr -> raw ANF mir.Function`)
#


class Diverged(Exception):
    """Unconditional control transfer inside `FnLowerer`."""


@dataclass
class FnLowerer:
    lowerer: Lowerer
    env: Mapping[tir.GenericParam, tir.GenericArg]
    locals: list[LocalDecl] = field(default_factory=list)
    tir_locals: dict[int, int | None] = field(default_factory=dict)
    stmts: list[Stmt] = field(default_factory=list)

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

    def emit(self, stmt: Stmt) -> None:
        self.stmts.append(stmt)

    def capture_block(self, fn: Callable[[], None]) -> tuple[tuple[Stmt, ...], bool]:
        saved_stmts = self.stmts
        self.stmts = []
        try:
            fn()
            return tuple(self.stmts), False
        except Diverged:
            return tuple(self.stmts), True
        finally:
            self.stmts = saved_stmts

    def lower_function(
        self,
        name: str,
        param_types: tuple[tir.Type, ...],
        res_ty: tir.Type,
        body: tir.Expr,
        export: str | None,
        *,
        strip_self_drop: bool = False,
        noa: bool = False,
    ) -> Function:
        res_lay = self.layout_of(res_ty)
        ret_slot = (
            self.new_local("$ret", res_lay, "slot") if res_lay.is_aggregate else None
        )
        param_locals: list[int] = []
        for pid, p_ty in enumerate(param_types):
            p_lay = self.layout_of(p_ty)
            if pid == 0 and strip_self_drop and isinstance(p_lay.rc, RcDrop):
                # Inside `T::drop(self)`, strip the outer `RcDrop` so Perceus
                # drops only `self`'s child RC fields instead of recursing.
                p_lay = replace(p_lay, rc=p_lay.rc.inner)
            if p_lay.zero_size:
                self.tir_locals[pid] = None
                continue
            storage: Storage = "scalar" if p_lay.scalar is not None else "slot"
            raw = self.new_local(f"$p{pid}", p_lay, storage)
            param_locals.append(raw)
            self.tir_locals[pid] = raw

        try:
            if res_lay.zero_size:
                self._lower_discarded(body)
                self.emit(Return(None))
            elif res_lay.scalar is not None:
                res_loc = self.new_local("$res", res_lay, "scalar")
                self._lower_into(body, res_loc)
                self.emit(Return(res_loc))
            else:
                assert ret_slot is not None
                self._lower_into(body, ret_slot)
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
            result_rc=res_lay.rc,
            noa=noa,
        )

    def _lower_discarded(self, node: tir.Expr) -> None:
        if isinstance(node, tir.Local):
            src = self.tir_locals[node.id]
            if src is not None and self.locals[src].layout.has_rc:
                src_decl = self.locals[src]
                tmp = self.new_local("$drop", src_decl.layout, src_decl.storage)
                self.emit(Move(tmp, src))
            return
        concrete = self.sub(node.type)
        lay = self.layout_of(concrete)
        if lay.zero_size:
            self._lower_into(node, None)
            return
        tmp = self.new_value_local("$drop", concrete)
        self._lower_into(node, tmp)

    def _lower_val(self, node: tir.Expr, name: str = "$v") -> int | None:
        if isinstance(node, tir.Local):
            return self.tir_locals[node.id]
        concrete = self.sub(node.type)
        lay = self.layout_of(concrete)
        if lay.zero_size:
            self._lower_into(node, None)
            return None
        tmp = self.new_value_local(name, concrete)
        self._lower_into(node, tmp)
        return tmp

    def _lower_scalar(self, node: tir.Expr) -> int:
        lid = self._lower_val(node, "$s")
        assert lid is not None
        return lid

    def _lower_into(self, node: tir.Expr, dst: int | None) -> None:
        match node:
            case tir.Const(value=None):
                return
            case tir.Const(value=bytes() as content):
                assert dst is not None
                self.emit(ConstBytes(dst, content))
            case tir.Const(value=value):
                assert (
                    dst is not None
                    and value is not None
                    and not isinstance(value, bytes)
                )
                self.emit(ConstScalar(dst, value))
            case tir.ValueRef(param=param):
                assert dst is not None
                val = self.env[param]
                assert isinstance(val, tir.ValueConst)
                self.emit(ConstScalar(dst, val.value))
            case tir.Local(id=local_id):
                src = self.tir_locals[local_id]
                if src is not None and dst is not None:
                    self.emit(Move(dst, src))
            case tir.Var(local=local, init=init, rest=rest):
                if (
                    isinstance(init, tir.Local)
                    and (src := self.tir_locals[init.id]) is not None
                ):
                    src_decl = self.locals[src]
                    lid = self.new_local(local.name, src_decl.layout, src_decl.storage)
                    self.emit(Move(lid, src))
                    self.tir_locals[local.id] = lid
                else:
                    ty = self.sub(local.type)
                    if self.layout_of(ty).zero_size:
                        self._lower_discarded(init)
                        self.tir_locals[local.id] = None
                    else:
                        lid = self.new_value_local(local.name, ty)
                        self._lower_into(init, lid)
                        self.tir_locals[local.id] = lid
                self._lower_into(rest, dst)
            case tir.Seq(first=first, rest=rest):
                self._lower_discarded(first)
                self._lower_into(rest, dst)
            case tir.If(condition=cond, then=then, otherwise=otherwise):
                self._lower_if(cond, then, otherwise, dst)
            case tir.Unreachable():
                self.emit(Unreachable())
                raise Diverged
            case tir.Field():
                self._lower_field(node, dst)
            case tir.Index(receiver=receiver, index=index):
                self._lower_index(receiver, index, dst)
            case tir.Tag(subject=subject):
                assert dst is not None
                self._lower_tag(subject, dst)
            case tir.Convert(value=value):
                assert dst is not None
                val = self._lower_scalar(value)
                self.emit(Convert(dst, val))
            case tir.Array():
                self._lower_array(node, self.sub(node.type), dst)
            case tir.ArrayToSpan(array=array):
                assert dst is not None
                arr_ty = self.sub(array.type)
                assert isinstance(arr_ty, tir.ArrayType)
                assert isinstance(arr_ty.length, tir.ValueConst) and isinstance(
                    arr_ty.length.value, int
                )
                src = self._lower_val(array, "$arr")
                sid = self.lowerer.span_id_of(arr_ty.element)
                self.emit(ArrayToSpan(dst, src, arr_ty.length.value, sid))
            case tir.Build():
                self._lower_build(node, self.sub(node.type), dst)
            case tir.Call() | tir.TraitCall():
                self._lower_call(node, dst)
            case tir.Await():
                self._lower_await(node, dst)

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

    def _lower_field(self, node: tir.Field, dst: int | None) -> None:
        # Collapse nested inline field projections into a single byte offset.
        offset = 0
        cur: tir.Expr = node
        while isinstance(cur, tir.Field):
            recv_lay = self.layout_of(self.sub(cur.receiver.type))
            offset += recv_lay.case_offsets[cur.tag][cur.index]
            cur = cur.receiver
        src = self._lower_val(cur, "$recv")
        if src is None or dst is None:
            return
        self.emit(Project(dst, src, offset))

    def _lower_index(
        self, receiver: tir.Expr, index: tir.Expr, dst: int | None
    ) -> None:
        recv_ty = self.sub(receiver.type)
        src = self._lower_val(receiver, "$seq")
        idx = self._lower_scalar(index)
        if isinstance(recv_ty, tir.SpanType):
            assert src is not None
            stride = self.layout_of(recv_ty.element).size
            self.emit(IndexLoad(dst, src, idx, is_span=True, stride=stride))
            return
        assert isinstance(recv_ty, tir.ArrayType)
        assert isinstance(recv_ty.length, tir.ValueConst) and isinstance(
            recv_ty.length.value, int
        )
        elem_lay = self.layout_of(recv_ty.element)
        if src is None:
            # Zero-size array (e.g. `[2]Unit` or `[0]Int32`): still bounds-check!
            self.emit(
                IndexLoad(
                    None,
                    None,
                    idx,
                    is_span=False,
                    stride=0,
                    array_len=recv_ty.length.value,
                )
            )
            return
        self.emit(
            IndexLoad(
                dst,
                src,
                idx,
                is_span=False,
                stride=elem_lay.size,
                array_len=recv_ty.length.value,
            )
        )

    def _lower_tag(self, subject: tir.Expr, dst: int) -> None:
        lay = self.layout_of(self.sub(subject.type))
        if lay.tag_size == 0 and lay.nullable_null_tag is None:
            self._lower_discarded(subject)
            self.emit(ConstScalar(dst, 0))
            return
        src = self._lower_val(subject, "$subj")
        assert src is not None
        self.emit(LoadTag(dst, src))

    def _lower_items(
        self,
        dst: int,
        tag: int | None,
        items: Iterable[tuple[tir.Expr, tir.Type, int]],
    ) -> None:
        evaluated: list[tuple[int, int]] = []
        for expr, item_ty, offset in items:
            if self.layout_of(item_ty).zero_size:
                self._lower_discarded(expr)
                continue
            val = self.new_value_local("$item", item_ty)
            self._lower_into(expr, val)
            evaluated.append((offset, val))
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
                self._lower_discarded(expr)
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
        has_tag = lay.tag_size > 0 or lay.nullable_null_tag is not None
        self._lower_aggregate(
            node,
            concrete,
            dst,
            node.tag if has_tag else None,
            ((expr, declared[idx].type, offsets[idx]) for idx, expr in node.fields),
        )

    def _lower_array(
        self, node: tir.Array, concrete: tir.Type, dst: int | None
    ) -> None:
        assert isinstance(concrete, tir.ArrayType)
        stride = self.layout_of(concrete.element).size
        self._lower_aggregate(
            node,
            concrete,
            dst,
            None,
            ((e, concrete.element, i * stride) for i, e in enumerate(node.elements)),
        )

    def _const_bytes(
        self, expr: tir.Expr, concrete: tir.Type, *, allow_enum_rc: bool = False
    ) -> bytes | None:
        lay = self.layout_of(concrete)
        if lay.has_rc and not (allow_enum_rc and not isinstance(lay.rc, RcDrop)):
            return None
        match expr:
            case tir.Const(value=None):
                return b""
            case tir.Const(value=value) if not isinstance(value, bytes):
                assert isinstance(concrete, tir.PrimitiveType)
                return struct.pack(PRIM_PACK[concrete.name], value)
            case tir.ValueRef(param=param):
                val = self.env[param]
                assert isinstance(val, tir.ValueConst) and isinstance(
                    concrete, tir.PrimitiveType
                )
                return struct.pack(PRIM_PACK[concrete.name], val.value)
            case tir.Array(elements=elements):
                assert isinstance(concrete, tir.ArrayType)
                buf = bytearray()
                for element in elements:
                    raw = self._const_bytes(element, concrete.element)
                    if raw is None:
                        return None
                    buf.extend(raw)
                return bytes(buf)
            case tir.Build(tag=tag, fields=fields):
                assert isinstance(concrete, tir.DataType)
                if lay.nullable_null_tag is not None:
                    if tag == lay.nullable_null_tag and not fields:
                        return b"\x00" * PTR_SIZE
                    return None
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

    def _resolve_call(
        self, node: tir.Call | tir.TraitCall
    ) -> tuple[
        tir.MethodDecl,
        tir.ImplDecl,
        tir.Type,
        tuple[tir.GenericArg, ...],
        tuple[tir.GenericArg, ...],
    ]:
        method_args = tuple(tir.substitute_arg(a, self.env) for a in node.method_args)
        if isinstance(node, tir.Call):
            impl = node.impl
            impl_args = tuple(tir.substitute_arg(a, self.env) for a in node.impl_args)
            impl_env = dict(zip(impl.formals, impl_args, strict=True))
            receiver_ty = tir.substitute(impl.target, impl_env)
            method = node.method
        else:
            receiver_ty = self.sub(node.receiver_type)
            trait_ref = tir.substitute_trait(node.trait, self.env)
            impl, impl_args = tir.resolve_trait_impl(
                self.lowerer.program.impls_by_trait, trait_ref, receiver_ty
            )
            method = (
                impl.methods.get(node.method) or trait_ref.decl.methods[node.method]
            )
        return method, impl, receiver_ty, impl_args, method_args

    def _lower_arg_list(self, node: tir.Call | tir.TraitCall) -> tuple[int, ...]:
        arg_ids: list[int] = []
        all_args = (
            (node.receiver, *node.arguments)
            if node.receiver is not None
            else node.arguments
        )
        for arg in all_args:
            arg_ty = self.sub(arg.type)
            if self.layout_of(arg_ty).zero_size:
                self._lower_discarded(arg)
                continue
            val = self._lower_val(arg, "$arg")
            assert val is not None
            arg_ids.append(val)
        return tuple(arg_ids)

    def _lower_call(self, node: tir.Call | tir.TraitCall, dst: int | None) -> None:
        method, impl, receiver_ty, impl_args, method_args = self._resolve_call(node)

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
                    self._lower_discarded(node.receiver)
                for arg in node.arguments:
                    self._lower_discarded(arg)
                self.emit(ConstScalar(dst, value))
                return
            case tir.IntrinsicLink(link_name=link_name):
                self._lower_intrinsic(link_name, receiver_ty, method_args, node, dst)
                return
            case _:
                pass

        callee = self.lowerer.request(
            Spec(method, impl, receiver_ty, impl_args, method_args)
        )
        arg_ids = self._lower_arg_list(node)
        self.emit(Call(dst, callee, arg_ids))
        if self.sub(node.type) == tir.NEVER:
            raise Diverged

    def _lower_await(self, node: tir.Await, dst: int | None) -> None:
        method, impl, receiver_ty, impl_args, method_args = self._resolve_call(
            node.call
        )
        if isinstance(method.body, tir.ExternLink | tir.IntrinsicLink):
            raise UserError(
                method.loc,
                "extern-signature",
                f"await target {method.name!r} cannot be an extern or intrinsic def",
            )
        callee = self.lowerer.request(
            Spec(method, impl, receiver_ty, impl_args, method_args)
        )
        arg_ids = self._lower_arg_list(node.call)
        is_never = self.sub(node.type) == tir.NEVER
        self.emit(Await(dst, callee, arg_ids, returns_never=is_never))
        if is_never:
            raise Diverged

    def _lower_intrinsic(
        self,
        link_name: str,
        receiver_ty: tir.Type,
        method_args: tuple[tir.GenericArg, ...],
        node: tir.Call | tir.TraitCall,
        dst: int | None,
    ) -> None:
        all_args = (
            (node.receiver, *node.arguments)
            if node.receiver is not None
            else node.arguments
        )
        match link_name:
            case "trap":
                self.emit(Unreachable())
                raise Diverged
            case "arc_new":
                assert dst is not None and isinstance(receiver_ty, tir.ArcType)
                bid = self.lowerer.box_id_of(receiver_ty.target)
                const_data = self._const_bytes(
                    all_args[0], receiver_ty.target, allow_enum_rc=True
                )
                if const_data is not None:
                    self.emit(ConstArc(dst, const_data, bid))
                    return
                src = self._lower_val(all_args[0], "$box")
                self.emit(AllocArc(dst, src, bid))
            case "arc_get":
                assert isinstance(receiver_ty, tir.ArcType)
                src = self._lower_scalar(all_args[0])
                bid = self.lowerer.box_id_of(receiver_ty.target)
                self.emit(LoadArc(dst, src, bid))
            case "span_alloc":
                assert dst is not None and isinstance(receiver_ty, tir.SpanType)
                count = self._lower_scalar(all_args[0])
                fill = self._lower_val(all_args[1], "$fill")
                sid = self.lowerer.span_id_of(receiver_ty.element)
                self.emit(SpanAlloc(dst, count, fill, sid))
            case "span_len":
                assert dst is not None
                src = self._lower_val(all_args[0], "$span")
                assert src is not None
                self.emit(SpanLen(dst, src))
            case "span_subspan":
                assert dst is not None and isinstance(receiver_ty, tir.SpanType)
                src = self._lower_val(all_args[0], "$span")
                assert src is not None
                start = self._lower_scalar(all_args[1])
                length = self._lower_scalar(all_args[2])
                sid = self.lowerer.span_id_of(receiver_ty.element)
                self.emit(SpanSubspan(dst, src, start, length, sid))
            case "span_set":
                assert dst is not None and isinstance(receiver_ty, tir.SpanType)
                src = self._lower_val(all_args[0], "$span")
                assert src is not None
                idx = self._lower_scalar(all_args[1])
                val = self._lower_val(all_args[2], "$val")
                sid = self.lowerer.span_id_of(receiver_ty.element)
                self.emit(SpanSet(dst, src, idx, val, sid))
            case "span_raw":
                assert dst is not None
                src = self._lower_val(all_args[0], "$span")
                assert src is not None
                self.emit(SpanRaw(dst, src))
            case "task_start":
                assert dst is not None and len(method_args) == 1
                body_ty = method_args[0]
                assert tir.is_type(body_ty)
                trait_ref = tir.TraitRef(self.lowerer.program.task_fn_trait, ())
                run_impl, run_impl_args = tir.resolve_trait_impl(
                    self.lowerer.program.impls_by_trait, trait_ref, body_ty
                )
                run_method = (
                    run_impl.methods.get("run") or trait_ref.decl.methods["run"]
                )
                entry_fn = self.lowerer.request(
                    Spec(run_method, run_impl, body_ty, run_impl_args, ())
                )
                body_lid = self._lower_val(all_args[0], "$body")
                stack_lid = self._lower_scalar(all_args[1])
                self.emit(TaskStart(dst, body_lid, stack_lid, entry_fn))
            case "task_run":
                task_lid = self._lower_scalar(all_args[0])
                self.emit(TaskRun(task_lid))
            case "cont_resume":
                cont_lid = self._lower_scalar(all_args[0])
                val_lid = self._lower_val(all_args[1], "$val")
                self.emit(ContResume(cont_lid, val_lid))
            case "cont_bind":
                assert dst is not None and isinstance(receiver_ty, tir.ContType)
                cont_lid = self._lower_scalar(all_args[0])
                val_lid = self._lower_val(all_args[1], "$val")
                self.emit(ContBind(dst, cont_lid, val_lid))
            case _:
                raise InternalError(f"unknown intrinsic {link_name!r}")


#
# Shared layout helpers and constants
#


SPECIALIZATION_LIMIT = 128
PTR_SIZE = 8

PRIM_LAYOUT: Mapping[vocab.PrimitiveType, tuple[ValType, int]] = {
    "Bool": ("i32", 1),
    "Int8": ("i32", 1),
    "UInt8": ("i32", 1),
    "Int16": ("i32", 2),
    "UInt16": ("i32", 2),
    "Int32": ("i32", 4),
    "UInt32": ("i32", 4),
    "Int64": ("i64", 8),
    "UInt64": ("i64", 8),
    "USize": ("i64", 8),
    "Float32": ("f32", 4),
    "Float64": ("f64", 8),
}

PRIM_PACK: Mapping[vocab.PrimitiveType, str] = {
    "Bool": "<?",
    "Int8": "<b",
    "UInt8": "<B",
    "Int16": "<h",
    "UInt16": "<H",
    "Int32": "<i",
    "UInt32": "<I",
    "Int64": "<q",
    "UInt64": "<Q",
    "USize": "<Q",
    "Float32": "<f",
    "Float64": "<d",
}


def prim_layout(name: vocab.PrimitiveType) -> tuple[ValType, int]:
    return PRIM_LAYOUT[name]


def align_up(offset: int, align: int) -> int:
    return (offset + align - 1) & ~(align - 1) if align > 1 else offset


def append_rc_field(items: list[tuple[int, RcPlan]], offset: int, plan: RcPlan) -> None:
    match plan:
        case RcArc(offset=inner, box_id=bid, nullable=nullable):
            items.append((0, RcArc(offset + inner, bid, nullable)))
        case RcSpan(offset=inner, span_id=sid):
            items.append((0, RcSpan(offset + inner, sid)))
        case RcHostRef(offset=inner, nullable=nullable):
            items.append((0, RcHostRef(offset + inner, nullable)))
        case RcCont(offset=inner, nullable=nullable):
            items.append((0, RcCont(offset + inner, nullable)))
        case RcFields(fields=sub):
            for sub_off, child in sub:
                append_rc_field(items, offset + sub_off, child)
        case _:
            items.append((offset, plan))


def collapse_rc_fields(items: list[tuple[int, RcPlan]]) -> RcPlan | None:
    if not items:
        return None
    if len(items) == 1 and items[0][0] == 0:
        return items[0][1]
    return RcFields(tuple(items))
