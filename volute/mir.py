"""ANF / structured MIR lowering and static ARC ownership verification (`tir.Program -> mir.Program`).

Resolves monomorphization, memory layouts, zero-size erasure, place addressing,
and explicit ARC retain/release/drop placement so that `wasm.py` only encodes
Wasm bytecode. Every lowered function is verified statically for ARC balance
across all normal exits, branches, and loop jumps.
"""

import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from . import tir, vocab
from .excepts import InternalError, TypeCheckError

__all__ = [
    "ARC_HEADER_SIZE",
    "RUNTIME_FUNCS",
    "SPECIALIZATION_LIMIT",
    "ArcPayloadAddr",
    "Assemble",
    "Binary",
    "BoundsCheck",
    "BoundsCheckDynamic",
    "BoxArc",
    "Break",
    "Call",
    "CloneMem",
    "ConstAddr",
    "ConstBytes",
    "ConstScalar",
    "Continue",
    "Convert",
    "CopyScalar",
    "DropCtrl",
    "DropVal",
    "ExternFunc",
    "ExtractPtr",
    "ExtractSpanCtrl",
    "Function",
    "If",
    "IndexAddr",
    "InitBytes",
    "IntrinsicFunc",
    "Layout",
    "LoadScalar",
    "LoadWord",
    "LocalDecl",
    "Loop",
    "MakePtr",
    "MakeSpan",
    "MakeZeroSpan",
    "MoveToRet",
    "OffsetAddr",
    "OverwriteMem",
    "Program",
    "ReadTag",
    "RetainCtrl",
    "Return",
    "SlotAddr",
    "Stmt",
    "Storage",
    "StoreScalar",
    "Unary",
    "Unreachable",
    "ValType",
    "align_up",
    "lower",
    "prim_spec",
    "verify",
]


#
# Public API
#


def lower(program: tir.Program) -> Program:
    """Specialize reachable functions into verified ANF MIR with explicit ARC ops."""
    lowered = Lowerer(program).lower()
    verify(lowered)
    return lowered


def verify(program: Program) -> None:
    """Statically verify ARC ownership balance on every path of every MIR function."""
    for fn in program.functions:
        verify_function(fn, program.layouts)


#
# Layouts, locals, functions, and program records
#


type ValType = Literal["i32", "i64", "f32", "f64", "externref"]
type Storage = Literal["zero", "scalar", "slot", "arc", "addr"]


@dataclass(frozen=True)
class Layout:
    """Memory layout of a concrete Volute type in linear memory."""

    size: int
    align: int
    scalar: ValType | None
    has_arc: bool
    field_offsets: tuple[int, ...] = ()
    case_offsets: tuple[tuple[int, ...], ...] = ()
    tag_size: int = 0

    @property
    def zero_size(self) -> bool:
        return self.size == 0

    @property
    def is_aggregate(self) -> bool:
        return self.size > 0 and self.scalar is None

    @property
    def stride(self) -> int:
        return align_up(self.size, self.align)


@dataclass(frozen=True)
class LocalDecl:
    id: int
    name: str
    type: tir.Type
    storage: Storage


@dataclass(frozen=True)
class Function:
    name: str
    locals: tuple[LocalDecl, ...]
    param_locals: tuple[int, ...]
    ret_slot: int | None
    result_type: tir.Type
    body: tuple[Stmt, ...]
    export: str | None = None


@dataclass(frozen=True)
class IntrinsicFunc:
    name: str
    link_name: str
    type_args: tuple[tir.Type, ...]
    param_types: tuple[tir.Type, ...]
    result_type: tir.Type


@dataclass(frozen=True)
class ExternFunc:
    name: str
    link_name: str
    param_types: tuple[tir.Type, ...]
    result_type: tir.Type


@dataclass(frozen=True)
class Program:
    functions: tuple[Function, ...]
    intrinsics: tuple[IntrinsicFunc, ...]
    externs: tuple[ExternFunc, ...]
    layouts: Mapping[tir.Type, Layout]
    arch: vocab.Arch = "wasm32"


#
# MIR statements (ANF operands, structured control flow, explicit ownership)
#


@dataclass(frozen=True)
class ConstScalar:
    dst: int
    value: int | float | bool
    type: tir.PrimitiveType


@dataclass(frozen=True)
class ConstBytes:
    dst: int
    content: bytes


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
    prim: vocab.PrimitiveType
    operand: int


@dataclass(frozen=True)
class Binary:
    dst: int
    op: vocab.BinaryOperator
    prim: vocab.PrimitiveType
    left: int
    right: int


@dataclass(frozen=True)
class Convert:
    dst: int
    src_prim: vocab.PrimitiveType
    dst_prim: vocab.PrimitiveType
    operand: int


@dataclass(frozen=True)
class SlotAddr:
    dst: int
    slot: int


@dataclass(frozen=True)
class ArcPayloadAddr:
    dst: int
    ctrl: int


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
    length: int


@dataclass(frozen=True)
class BoundsCheckDynamic:
    index: int
    span_slot: int


@dataclass(frozen=True)
class LoadWord:
    dst: int
    base: int
    offset: int


@dataclass(frozen=True)
class LoadScalar:
    dst: int
    addr: int
    type: tir.Type


@dataclass(frozen=True)
class StoreScalar:
    addr: int
    src: int
    type: tir.Type


@dataclass(frozen=True)
class ReadTag:
    dst: int
    addr: int


@dataclass(frozen=True)
class CloneMem:
    """Copy bytes from `src` into `dst` and retain ARC refs if `type` has ARC."""

    dst: int
    src: int
    type: tir.Type


@dataclass(frozen=True)
class MoveToRet:
    """Move owned aggregate `src` into the function's `ret_slot`, consuming `src`."""

    src: int
    type: tir.Type


@dataclass(frozen=True)
class OverwriteMem:
    """Drop old value at `dst_addr`, copy `src` into `dst_addr`, and consume `src`."""

    dst_addr: int
    src: int
    type: tir.Type


@dataclass(frozen=True)
class BoxArc:
    """Allocate an ARC box for `type`, moving `src` (if any) into its payload."""

    dst_ctrl: int
    src: int | None
    type: tir.Type


@dataclass(frozen=True)
class RetainCtrl:
    """Copy `src_ctrl` to `dst_ctrl` and retain +1 strong ref on it."""

    dst_ctrl: int
    src_ctrl: int


@dataclass(frozen=True)
class ExtractPtr:
    """Consume `&T` slot `src_ptr` into `(dst_data, dst_ctrl)` owning its strong ref."""

    dst_data: int
    dst_ctrl: int
    src_ptr: int


@dataclass(frozen=True)
class ExtractSpanCtrl:
    """Consume `[]T` slot `src_span` into `dst_ctrl` owning its strong ref."""

    dst_ctrl: int
    src_span: int


@dataclass(frozen=True)
class MakePtr:
    """Consume `ctrl` into `&T` slot `dst` with `(data, ctrl)`."""

    dst: int
    data: int
    ctrl: int


@dataclass(frozen=True)
class MakeSpan:
    """Consume `ctrl` into `[]T` slot `dst` with `(data, length, ctrl)`."""

    dst: int
    data: int
    length: int
    ctrl: int


@dataclass(frozen=True)
class MakeZeroSpan:
    """Write a zero-size `(0, length, 0)` span into `dst`."""

    dst: int
    length: int


@dataclass(frozen=True)
class Assemble:
    """Build struct/record/enum/array in `dst`, consuming all field/element locals."""

    dst: int
    tag: int | None
    fields: tuple[tuple[int, int, tir.Type], ...]


@dataclass(frozen=True)
class DropVal:
    """Consume and release an owned aggregate ARC slot."""

    slot: int
    type: tir.Type


@dataclass(frozen=True)
class DropCtrl:
    """Consume and release an owned ARC control block (`ctrl`)."""

    ctrl: int


@dataclass(frozen=True)
class Call:
    dst: int | None
    callee: str
    args: tuple[int, ...]
    is_extern: bool
    result_type: tir.Type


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
    | ConstBytes
    | ConstAddr
    | InitBytes
    | CopyScalar
    | Unary
    | Binary
    | Convert
    | SlotAddr
    | ArcPayloadAddr
    | OffsetAddr
    | IndexAddr
    | BoundsCheck
    | BoundsCheckDynamic
    | LoadWord
    | LoadScalar
    | StoreScalar
    | ReadTag
    | CloneMem
    | MoveToRet
    | OverwriteMem
    | BoxArc
    | RetainCtrl
    | ExtractPtr
    | ExtractSpanCtrl
    | MakePtr
    | MakeSpan
    | MakeZeroSpan
    | Assemble
    | DropVal
    | DropCtrl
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
    program: tir.Program
    layouts: dict[tir.Type, Layout] = field(default_factory=dict)
    visiting: set[tir.Type] = field(default_factory=set)
    functions: list[Function] = field(default_factory=list)
    intrinsics: list[IntrinsicFunc] = field(default_factory=list)
    externs: list[ExternFunc] = field(default_factory=list)
    started: set[str] = field(default_factory=set)
    method_counts: dict[tir.MethodDecl, int] = field(default_factory=dict)
    pending: list[Spec] = field(default_factory=list)

    def lower(self) -> Program:
        main = self.program.entry
        assert isinstance(main.owner, tir.ImplDecl)
        root = Spec(main, main.owner, main.self_type, (), ())
        impls = {
            q: self._prelude_impl(q)
            for q in dict.fromkeys(q for q, _, _ in RUNTIME_FUNCS)
        }
        exports: dict[str, str] = {root.name: "main"}
        self.pending.append(root)
        for qual, method_name, export in RUNTIME_FUNCS:
            impl = impls[qual]
            spec = Spec(impl.methods[method_name], impl, impl.target, (), ())
            self.pending.append(spec)
            if export is not None:
                exports[spec.name] = export
        while self.pending:
            spec = self.pending.pop()
            if spec.name not in self.started:
                self._specialize(spec, export=exports.get(spec.name))
        return Program(
            tuple(self.functions),
            tuple(self.intrinsics),
            tuple(self.externs),
            self.layouts,
            self.program.arch,
        )

    def _prelude_impl(self, qualified: str) -> tir.ImplDecl:
        for impl in self.program.impls:
            if (
                impl.trait is None
                and isinstance(impl.target, tir.StructType)
                and impl.target.decl.qualified == qualified
            ):
                return impl
        raise InternalError(f"{qualified} impl is missing")

    def request(self, spec: Spec) -> str:
        if spec.name not in self.started:
            self.pending.append(spec)
        return spec.name

    def layout_of(self, type_: tir.Type) -> Layout:
        if type_ in self.layouts:
            return self.layouts[type_]
        arch = self.program.arch
        ptr_size = vocab.ptr_bytes(arch)
        ptr_vt: ValType = "i64" if arch == "wasm64" else "i32"
        match type_:
            case tir.PrimitiveType(name="Unit" | "Never"):
                lay = Layout(0, 1, None, False)
            case tir.PrimitiveType(name=name):
                vt, size, _, _ = prim_spec(name, arch)
                lay = Layout(size, size, vt, False)
            case tir.PtrType(kind="raw"):
                lay = Layout(ptr_size, ptr_size, ptr_vt, False)
            case tir.PtrType(kind="strong" | "weak"):
                lay = Layout(ptr_size * 2, ptr_size, None, True)
            case tir.SpanType():
                lay = Layout(ptr_size * 3, ptr_size, None, True)
            case tir.ArrayType(element=element, length=length):
                elem = self.layout_of(element) if length > 0 else None
                if elem is None or elem.zero_size:
                    lay = Layout(0, 1, None, False)
                else:
                    total = length * elem.stride
                    bits = vocab.ptr_bits(arch)
                    if total >= 1 << (bits - 1):
                        raise TypeCheckError(
                            self.program.entry.loc,
                            "array-too-long",
                            f"array {tir.describe(type_)} exceeds {bits}-bit size limit",
                        )
                    lay = Layout(total, elem.align, None, elem.has_arc)
            case tir.RecordType(fields=fields):
                lay = self._struct_layout(tuple(f.type for f in fields))
            case tir.StructType(decl=decl) if decl.is_extern:
                lay = Layout(ptr_size, ptr_size, None, True)
            case tir.StructType(decl=decl) | tir.EnumType(decl=decl):
                if type_ in self.visiting:
                    raise TypeCheckError(
                        decl.loc,
                        "infinite-size",
                        f"{tir.describe(type_)} has infinite size;"
                        f" break the cycle with &{tir.describe(type_)}",
                    )
                self.visiting.add(type_)
                try:
                    lay = (
                        self._struct_layout(tuple(f.type for f in tir.fields_of(type_)))
                        if isinstance(type_, tir.StructType)
                        else self._enum_layout(type_)
                    )
                finally:
                    self.visiting.discard(type_)
            case _:
                raise InternalError(f"cannot lay out {type_}")
        self.layouts[type_] = lay
        return lay

    def _pack_fields(
        self, field_types: Iterable[tir.Type], *, start: int = 0
    ) -> tuple[tuple[int, ...], int, int, bool]:
        offset, max_align, has_arc = start, 1, False
        offsets: list[int] = []
        for ty in field_types:
            fl = self.layout_of(ty)
            offset = align_up(offset, fl.align)
            offsets.append(offset)
            offset += fl.size
            max_align = max(max_align, fl.align)
            has_arc = has_arc or fl.has_arc
        return tuple(offsets), offset, max_align, has_arc

    def _struct_layout(self, field_types: tuple[tir.Type, ...]) -> Layout:
        offsets, end, max_align, has_arc = self._pack_fields(field_types)
        size = align_up(end, max_align) if end > 0 else 0
        return Layout(
            size, max_align if size else 1, None, has_arc, field_offsets=offsets
        )

    def _enum_layout(self, type_: tir.EnumType) -> Layout:
        cases = tir.cases_of(type_)
        tag_size = 4 if len(cases) > 1 else 0
        max_align, max_end, has_arc = (4 if tag_size else 1), tag_size, False
        case_offsets: list[tuple[int, ...]] = []
        for _, _, fields in cases:
            offsets, end, align, arc = self._pack_fields(
                (f.type for f in fields), start=tag_size
            )
            case_offsets.append(offsets)
            max_align = max(max_align, align)
            max_end = max(max_end, end)
            has_arc = has_arc or arc
        size = align_up(max_end, max_align) if max_end > 0 else 0
        return Layout(
            size,
            max_align if size else 1,
            None,
            has_arc,
            case_offsets=tuple(case_offsets),
            tag_size=tag_size,
        )

    def _specialize(self, spec: Spec, export: str | None = None) -> None:
        count = self.method_counts.get(spec.method, 0)
        if count == SPECIALIZATION_LIMIT:
            raise TypeCheckError(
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
        self.layout_of(res_ty)
        param_types: list[tir.Type] = []
        if method.self_kind is not None:
            param_types.append(tir.self_param_type(method.self_kind, spec.receiver))
        param_types.extend(tir.substitute(p_type, env) for _, p_type in method.params)
        for p_ty in param_types:
            self.layout_of(p_ty)

        if method.body is None:
            link_name = method.link_name or ""
            if method.is_intrinsic:
                for a in spec.method_args:
                    self.layout_of(a)
                self.intrinsics.append(
                    IntrinsicFunc(
                        spec.name,
                        link_name,
                        spec.method_args,
                        tuple(param_types),
                        res_ty,
                    )
                )
            else:
                self.externs.append(
                    ExternFunc(spec.name, link_name, tuple(param_types), res_ty)
                )
            return

        fn = FnLowerer(
            lowerer=self,
            env=env,
            escaped=method.escaped,
            addressed=method.addressed,
        ).lower_function(spec.name, tuple(param_types), res_ty, method.body, export)
        self.functions.append(fn)


#
# Function-body lowering (`tir.Expr -> mir.Function`)
#


@dataclass
class FnLowerer:
    lowerer: Lowerer
    env: Mapping[tir.ParamType, tir.Type]
    escaped: frozenset[int]
    addressed: frozenset[int]
    locals: list[LocalDecl] = field(default_factory=list)
    tir_locals: dict[int, int] = field(default_factory=dict)
    stmts: list[Stmt] = field(default_factory=list)
    live: list[int] = field(default_factory=list)
    loop_depths: dict[int, int] = field(default_factory=dict)
    diverged: bool = False

    def sub(self, type_: tir.Type) -> tir.Type:
        return tir.substitute(type_, self.env)

    def layout_of(self, type_: tir.Type) -> Layout:
        return self.lowerer.layout_of(type_)

    def new_local(self, name: str, ty: tir.Type, storage: Storage) -> int:
        self.layout_of(ty)
        lid = len(self.locals)
        self.locals.append(LocalDecl(lid, name, ty, storage))
        return lid

    def new_value_local(self, name: str, ty: tir.Type) -> int:
        lay = self.layout_of(ty)
        if lay.zero_size:
            return self.new_local(name, ty, "zero")
        if lay.scalar is not None:
            return self.new_local(name, ty, "scalar")
        return self.new_local(name, ty, "slot")

    def new_addr(self, name: str = "$addr") -> int:
        return self.new_local(name, tir.USIZE, "addr")

    def new_arc(self, ty: tir.Type, name: str = "$ctrl") -> int:
        return self.new_local(name, ty, "arc")

    def is_owning(self, lid: int) -> bool:
        decl = self.locals[lid]
        return decl.storage == "arc" or (
            decl.storage == "slot" and self.layout_of(decl.type).has_arc
        )

    def emit(self, stmt: Stmt) -> None:
        self.stmts.append(stmt)

    def emit_drop_local(self, lid: int) -> None:
        decl = self.locals[lid]
        if decl.storage == "arc":
            self.emit(DropCtrl(lid))
        elif decl.storage == "slot" and self.layout_of(decl.type).has_arc:
            self.emit(DropVal(lid, decl.type))

    def emit_drops_from(self, depth: int) -> None:
        for lid in reversed(self.live[depth:]):
            self.emit_drop_local(lid)

    def pop_drops(self, mark: int) -> None:
        if len(self.live) <= mark:
            return
        self.emit_drops_from(mark)
        del self.live[mark:]

    def track_if_owning(self, lid: int) -> None:
        if self.is_owning(lid):
            self.live.append(lid)

    def consume_from_live(self, lid: int) -> None:
        if self.is_owning(lid):
            for i in range(len(self.live) - 1, -1, -1):
                if self.live[i] == lid:
                    del self.live[i]
                    return
            raise InternalError(f"local {lid} not found in live drop stack")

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
            self.new_local("$ret", res_ty, "addr") if res_lay.is_aggregate else None
        )
        param_locals: list[int] = []
        for pid, p_ty in enumerate(param_types):
            p_lay = self.layout_of(p_ty)
            if p_lay.zero_size:
                if pid in self.escaped:
                    esc = self.new_arc(p_ty, f"$p{pid}_arc")
                    self.emit(BoxArc(esc, None, p_ty))
                    self.tir_locals[pid] = esc
                    self.live.append(esc)
                else:
                    self.tir_locals[pid] = self.new_local(f"$p{pid}", p_ty, "zero")
                continue
            raw_storage: Storage = "scalar" if p_lay.scalar is not None else "slot"
            raw = self.new_local(f"$p{pid}", p_ty, raw_storage)
            param_locals.append(raw)
            if pid in self.escaped:
                esc = self.new_arc(p_ty, f"$p{pid}_arc")
                self.emit(BoxArc(esc, raw, p_ty))
                self.tir_locals[pid] = esc
                self.live.append(esc)
            elif p_lay.scalar is not None and pid in self.addressed:
                slot = self.new_local(f"$p{pid}_slot", p_ty, "slot")
                addr = self.new_addr()
                self.emit(SlotAddr(addr, slot))
                self.emit(StoreScalar(addr, raw, p_ty))
                self.tir_locals[pid] = slot
            else:
                self.tir_locals[pid] = raw
                self.track_if_owning(raw)

        if res_lay.zero_size:
            self._lower_dropped(body)
            if not self.diverged:
                self.pop_drops(0)
                self.emit(Return(None))
        elif res_lay.scalar is not None:
            res_loc = self.new_local("$res", res_ty, "scalar")
            self._lower_into(body, res_loc)
            if not self.diverged:
                self.pop_drops(0)
                self.emit(Return(res_loc))
        else:
            res_loc = self.new_local("$res", res_ty, "slot")
            self._lower_into(body, res_loc)
            if not self.diverged:
                self.emit(MoveToRet(res_loc, res_ty))
                self.pop_drops(0)
                self.emit(Return(None))

        return Function(
            name=name,
            locals=tuple(self.locals),
            param_locals=tuple(param_locals),
            ret_slot=ret_slot,
            result_type=res_ty,
            body=tuple(self.stmts),
            export=export,
        )

    def _lower_dropped(self, node: tir.Expr) -> None:
        concrete = self.sub(node.type)
        lay = self.layout_of(concrete)
        if lay.zero_size:
            self._lower_into(node, None)
            return
        tmp = self.new_value_local("$drop", concrete)
        self._lower_into(node, tmp)
        if not self.diverged and self.is_owning(tmp):
            self.emit_drop_local(tmp)

    def _lower_scalar(self, node: tir.Expr) -> int:
        concrete = self.sub(node.type)
        loc = self.new_local("$s", concrete, "scalar")
        self._lower_into(node, loc)
        return loc

    def _lower_into(self, node: tir.Expr, dst: int | None) -> None:
        match node:
            case tir.Unit():
                return
            case tir.Const(value=value, type=ty):
                if isinstance(value, bytes):
                    assert dst is not None
                    self.emit(ConstBytes(dst, value))
                else:
                    assert isinstance(ty, tir.PrimitiveType) and dst is not None
                    self.emit(ConstScalar(dst, value, ty))
            case tir.Local(id=local_id):
                self._lower_local_read(local_id, self.sub(node.type), dst)
            case tir.Var(local=local, init=init, rest=rest):
                self._lower_var(local, init, rest, dst)
            case tir.Seq(first=first, rest=rest):
                self._lower_dropped(first)
                if not self.diverged:
                    self._lower_into(rest, dst)
            case tir.If(condition=cond, then=then, otherwise=otherwise):
                self._lower_if(cond, then, otherwise, dst)
            case tir.Loop(label=label, body=body):
                self._lower_loop(label, body, node.type == tir.NEVER)
            case tir.Jump(label=label, kind=kind):
                self.emit_drops_from(self.loop_depths[label])
                self.emit(Break(label) if kind == "break" else Continue(label))
                self.diverged = True
            case tir.Unreachable():
                self.emit(Unreachable())
                self.diverged = True
            case tir.Set(target=target, value=value):
                self._lower_set(target, value)
            case tir.AddrOf(operand=operand):
                assert dst is not None
                data, ctrl = self._lower_arc_place(operand)
                if not self.diverged:
                    self.consume_from_live(ctrl)
                    self.emit(MakePtr(dst, data, ctrl))
            case tir.SpanOf(operand=operand):
                assert dst is not None
                recv_ty = self.sub(operand.type)
                assert isinstance(recv_ty, tir.ArrayType)
                if self.layout_of(recv_ty).zero_size:
                    self._lower_dropped(operand)
                    if not self.diverged:
                        self.emit(MakeZeroSpan(dst, recv_ty.length))
                else:
                    data, ctrl = self._lower_arc_place(operand)
                    if not self.diverged:
                        len_loc = self.new_local("$len", tir.USIZE, "scalar")
                        self.emit(ConstScalar(len_loc, recv_ty.length, tir.USIZE))
                        self.consume_from_live(ctrl)
                        self.emit(MakeSpan(dst, data, len_loc, ctrl))
            case tir.RawAddrOf():
                raise InternalError("RawAddrOf only appears as a call receiver")
            case tir.Deref() | tir.PlaceField() | tir.PlaceIndex() | tir.SpanIndex():
                mark = len(self.live)
                addr = self._lower_place_addr(node)
                if not self.diverged:
                    self._read_from_addr(self.sub(node.type), addr, dst)
                    self.pop_drops(mark)
            case tir.FieldExpr(receiver=receiver, index=index):
                self._lower_field_read(receiver, index, self.sub(node.type), dst)
            case tir.Index(receiver=receiver, index=index):
                self._lower_index_read(receiver, index, self.sub(node.type), dst)
            case tir.Tag(subject=subject):
                assert dst is not None
                self._lower_tag(subject, dst)
            case tir.CaseField(subject=subject, tag=tag, index=index):
                self._lower_case_field(subject, tag, index, dst)
            case tir.Unary(op=op, operand=operand):
                assert isinstance(operand.type, tir.PrimitiveType) and dst is not None
                val = self._lower_scalar(operand)
                if not self.diverged:
                    self.emit(Unary(dst, op, operand.type.name, val))
            case tir.Binary(op=op, left=left, right=right):
                assert isinstance(left.type, tir.PrimitiveType) and dst is not None
                lhs = self._lower_scalar(left)
                if not self.diverged:
                    rhs = self._lower_scalar(right)
                    if not self.diverged:
                        self.emit(Binary(dst, op, left.type.name, lhs, rhs))
            case tir.Convert(value=value, type=target):
                assert isinstance(value.type, tir.PrimitiveType) and dst is not None
                val = self._lower_scalar(value)
                if not self.diverged:
                    self.emit(Convert(dst, value.type.name, target.name, val))
            case tir.Array():
                self._lower_array(node, self.sub(node.type), dst)
            case tir.Build(fields=fields, tag=tag, type=ty):
                self._lower_build(fields, tag, self.sub(ty), dst)
            case tir.Call() | tir.TraitCall():
                self._lower_call(node, dst)

    def _lower_local_read(
        self, tir_id: int, concrete: tir.Type, dst: int | None
    ) -> None:
        lid = self.tir_locals[tir_id]
        decl = self.locals[lid]
        match decl.storage:
            case "zero":
                return
            case "scalar":
                assert dst is not None
                self.emit(CopyScalar(dst, lid))
            case "slot":
                addr = self.new_addr()
                self.emit(SlotAddr(addr, lid))
                self._read_from_addr(concrete, addr, dst)
            case "arc":
                if not self.layout_of(concrete).zero_size:
                    addr = self.new_addr()
                    self.emit(ArcPayloadAddr(addr, lid))
                    self._read_from_addr(concrete, addr, dst)
            case "addr":
                raise InternalError("unexpected addr storage for local")

    def _read_from_addr(self, concrete: tir.Type, addr: int, dst: int | None) -> None:
        lay = self.layout_of(concrete)
        if lay.zero_size:
            return
        assert dst is not None
        if lay.scalar is not None:
            self.emit(LoadScalar(dst, addr, concrete))
        else:
            self.emit(CloneMem(dst, addr, concrete))

    def _lower_var(
        self,
        local: tir.Local,
        init: tir.Expr,
        rest: tir.Expr,
        dst: int | None,
    ) -> None:
        local_ty = self.sub(local.type)
        lay = self.layout_of(local_ty)
        mark = len(self.live)
        escaped = local.id in self.escaped

        if lay.zero_size:
            self._lower_dropped(init)
            if self.diverged:
                return
            if escaped:
                esc = self.new_arc(local_ty, local.name)
                self.emit(BoxArc(esc, None, local_ty))
                self.tir_locals[local.id] = esc
                self.live.append(esc)
            else:
                self.tir_locals[local.id] = self.new_local(local.name, local_ty, "zero")
        elif escaped:
            tmp = self.new_value_local(f"${local.name}_init", local_ty)
            self._lower_into(init, tmp)
            if self.diverged:
                return
            esc = self.new_arc(local_ty, local.name)
            self.emit(BoxArc(esc, tmp, local_ty))
            self.tir_locals[local.id] = esc
            self.live.append(esc)
        elif lay.scalar is not None and local.id in self.addressed:
            tmp = self.new_local(f"${local.name}_init", local_ty, "scalar")
            self._lower_into(init, tmp)
            if self.diverged:
                return
            slot = self.new_local(local.name, local_ty, "slot")
            addr = self.new_addr()
            self.emit(SlotAddr(addr, slot))
            self.emit(StoreScalar(addr, tmp, local_ty))
            self.tir_locals[local.id] = slot
        else:
            var_loc = self.new_value_local(local.name, local_ty)
            self._lower_into(init, var_loc)
            if self.diverged:
                return
            self.tir_locals[local.id] = var_loc
            self.track_if_owning(var_loc)

        self._lower_into(rest, dst)
        if self.diverged:
            del self.live[mark:]
        else:
            self.pop_drops(mark)

    def _lower_if(
        self, cond: tir.Expr, then: tir.Expr, otherwise: tir.Expr, dst: int | None
    ) -> None:
        cond_loc = self._lower_scalar(cond)
        if self.diverged:
            return
        saved_stmts = self.stmts
        saved_live = list(self.live)

        self.stmts = []
        self.live = list(saved_live)
        self.diverged = False
        self._lower_into(then, dst)
        then_stmts = tuple(self.stmts)
        then_div = self.diverged

        self.stmts = []
        self.live = list(saved_live)
        self.diverged = False
        self._lower_into(otherwise, dst)
        else_stmts = tuple(self.stmts)
        else_div = self.diverged

        self.stmts = saved_stmts
        self.live = saved_live
        self.emit(If(cond_loc, then_stmts, else_stmts))
        self.diverged = then_div and else_div

    def _lower_loop(self, label: int, body: tir.Expr, diverges: bool) -> None:
        saved_stmts = self.stmts
        saved_live = list(self.live)
        self.loop_depths[label] = len(self.live)

        self.stmts = []
        self.diverged = False
        self._lower_dropped(body)
        body_stmts = tuple(self.stmts)

        del self.loop_depths[label]
        self.stmts = saved_stmts
        self.live = saved_live
        self.emit(Loop(label, body_stmts))
        self.diverged = diverges

    def _lower_set(self, target: tir.Place, value: tir.Expr) -> None:
        target_ty = self.sub(target.type)
        lay = self.layout_of(target_ty)
        if isinstance(target, tir.Local):
            lid = self.tir_locals[target.id]
            storage = self.locals[lid].storage
            if storage == "zero":
                self._lower_dropped(value)
                return
            if storage == "scalar":
                self._lower_into(value, lid)
                return
        mark = len(self.live)
        addr = self._lower_place_addr(target)
        if self.diverged:
            del self.live[mark:]
            return
        if lay.zero_size:
            self._lower_dropped(value)
            if self.diverged:
                del self.live[mark:]
            else:
                self.pop_drops(mark)
            return
        if lay.scalar is not None:
            val = self._lower_scalar(value)
            if self.diverged:
                del self.live[mark:]
                return
            self.emit(StoreScalar(addr, val, target_ty))
            self.pop_drops(mark)
            return
        val = self.new_local("$rhs", target_ty, "slot")
        self._lower_into(value, val)
        if self.diverged:
            del self.live[mark:]
            return
        self.emit(OverwriteMem(addr, val, target_ty))
        self.pop_drops(mark)

    def _lower_place_addr(self, node: tir.Place) -> int:
        match node:
            case tir.Local(id=local_id):
                lid = self.tir_locals[local_id]
                decl = self.locals[lid]
                addr = self.new_addr()
                match decl.storage:
                    case "zero":
                        self.emit(ConstScalar(addr, 0, tir.USIZE))
                    case "slot":
                        self.emit(SlotAddr(addr, lid))
                    case "arc":
                        self.emit(ArcPayloadAddr(addr, lid))
                    case _:
                        raise InternalError("scalar local has no address")
                return addr
            case tir.Deref(operand=operand):
                op_ty = self.sub(operand.type)
                assert isinstance(op_ty, tir.PtrType)
                if op_ty.kind == "raw":
                    return self._lower_scalar(operand)
                tmp = self.new_local("$deref", op_ty, "slot")
                self._lower_into(operand, tmp)
                if self.diverged:
                    return self.new_addr()
                self.live.append(tmp)
                slot_addr = self.new_addr()
                self.emit(SlotAddr(slot_addr, tmp))
                data_addr = self.new_addr()
                self.emit(LoadWord(data_addr, slot_addr, 0))
                return data_addr
            case tir.PlaceField(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                recv_lay = self.layout_of(recv_ty)
                base = self._lower_place_addr(receiver)
                if self.diverged:
                    return base
                off = recv_lay.field_offsets[index]
                if off == 0:
                    return base
                out = self.new_addr()
                self.emit(OffsetAddr(out, base, off))
                return out
            case tir.PlaceIndex(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                assert isinstance(recv_ty, tir.ArrayType)
                recv_lay = self.layout_of(recv_ty)
                base = self._lower_place_addr(receiver)
                if self.diverged:
                    return base
                idx = self._lower_scalar(index)
                if self.diverged:
                    return base
                self.emit(BoundsCheck(idx, recv_ty.length))
                if recv_lay.zero_size:
                    return base
                stride = self.layout_of(recv_ty.element).stride
                out = self.new_addr()
                self.emit(IndexAddr(out, base, idx, stride))
                return out
            case tir.SpanIndex(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                assert isinstance(recv_ty, tir.SpanType)
                addr, _ = self._lower_span_index(receiver, recv_ty, index)
                return addr

    def _lower_span_index(
        self, receiver: tir.Expr, recv_ty: tir.SpanType, index: tir.Expr
    ) -> tuple[int, int]:
        """Lower `span[index]`, keeping `span_slot` in `self.live` for caller."""
        span_slot = self.new_local("$span", recv_ty, "slot")
        self._lower_into(receiver, span_slot)
        if self.diverged:
            return self.new_addr(), span_slot
        self.live.append(span_slot)
        idx = self._lower_scalar(index)
        if self.diverged:
            return self.new_addr(), span_slot
        self.emit(BoundsCheckDynamic(idx, span_slot))
        slot_addr = self.new_addr()
        self.emit(SlotAddr(slot_addr, span_slot))
        base = self.new_addr()
        self.emit(LoadWord(base, slot_addr, 0))
        stride = self.layout_of(recv_ty.element).stride
        if stride == 0:
            return base, span_slot
        out = self.new_addr()
        self.emit(IndexAddr(out, base, idx, stride))
        return out, span_slot

    def _lower_rvalue_addr(self, expr: tir.Expr, ty: tir.Type, lay: Layout) -> int:
        if lay.zero_size:
            self._lower_dropped(expr)
            addr = self.new_addr()
            if not self.diverged:
                self.emit(ConstScalar(addr, 0, tir.USIZE))
            return addr
        raw = self._const_bytes(expr, ty)
        if raw is not None:
            addr = self.new_addr()
            self.emit(ConstAddr(addr, raw, lay.align))
            return addr
        tmp = self.new_local("$rval", ty, "slot")
        self._lower_into(expr, tmp)
        if self.diverged:
            return self.new_addr()
        self.track_if_owning(tmp)
        addr = self.new_addr()
        self.emit(SlotAddr(addr, tmp))
        return addr

    def _lower_field_read(
        self, receiver: tir.Expr, index: int, field_ty: tir.Type, dst: int | None
    ) -> None:
        recv_ty = self.sub(receiver.type)
        recv_lay = self.layout_of(recv_ty)
        mark = len(self.live)
        base = self._lower_rvalue_addr(receiver, recv_ty, recv_lay)
        if self.diverged:
            del self.live[mark:]
            return
        off = recv_lay.field_offsets[index]
        if off == 0:
            addr = base
        else:
            addr = self.new_addr()
            self.emit(OffsetAddr(addr, base, off))
        self._read_from_addr(field_ty, addr, dst)
        self.pop_drops(mark)

    def _lower_index_read(
        self, receiver: tir.Expr, index: tir.Expr, elem_ty: tir.Type, dst: int | None
    ) -> None:
        recv_ty = self.sub(receiver.type)
        assert isinstance(recv_ty, tir.ArrayType)
        recv_lay = self.layout_of(recv_ty)
        mark = len(self.live)
        base = self._lower_rvalue_addr(receiver, recv_ty, recv_lay)
        if self.diverged:
            del self.live[mark:]
            return
        idx = self._lower_scalar(index)
        if self.diverged:
            del self.live[mark:]
            return
        self.emit(BoundsCheck(idx, recv_ty.length))
        stride = self.layout_of(recv_ty.element).stride
        if stride == 0:
            addr = base
        else:
            addr = self.new_addr()
            self.emit(IndexAddr(addr, base, idx, stride))
        self._read_from_addr(elem_ty, addr, dst)
        self.pop_drops(mark)

    def _try_arc_place(self, node: tir.Expr) -> tuple[int, int] | None:
        """If `node` is ARC-backed, return `(data_addr, ctrl)` with `ctrl` in `self.live`."""
        match node:
            case tir.Local(id=local_id) if local_id in self.escaped:
                lid = self.tir_locals[local_id]
                ctrl = self.new_arc(self.sub(node.type))
                self.emit(RetainCtrl(ctrl, lid))
                self.live.append(ctrl)
                data = self.new_addr()
                self.emit(ArcPayloadAddr(data, ctrl))
                return data, ctrl
            case tir.Deref(operand=op) if self._is_strong_ptr(op.type):
                op_ty = self.sub(op.type)
                tmp = self.new_local("$ptr", op_ty, "slot")
                self._lower_into(op, tmp)
                if self.diverged:
                    return self.new_addr(), self.new_arc(self.sub(node.type))
                data = self.new_addr()
                ctrl = self.new_arc(self.sub(node.type))
                self.emit(ExtractPtr(data, ctrl, tmp))
                self.live.append(ctrl)
                return data, ctrl
            case tir.PlaceField(receiver=r, index=index):
                inner = self._try_arc_place(r)
                if inner is None:
                    return None
                if self.diverged:
                    return inner
                off = self.layout_of(self.sub(r.type)).field_offsets[index]
                if off == 0:
                    return inner
                out = self.new_addr()
                self.emit(OffsetAddr(out, inner[0], off))
                return out, inner[1]
            case tir.SpanIndex(receiver=r, index=index):
                r_ty = self.sub(r.type)
                assert isinstance(r_ty, tir.SpanType)
                addr, span_slot = self._lower_span_index(r, r_ty, index)
                if self.diverged:
                    return addr, self.new_arc(self.sub(node.type))
                self.consume_from_live(span_slot)
                ctrl = self.new_arc(self.sub(node.type))
                self.emit(ExtractSpanCtrl(ctrl, span_slot))
                self.live.append(ctrl)
                return addr, ctrl
            case tir.PlaceIndex(receiver=r, index=index):
                r_ty = self.sub(r.type)
                assert isinstance(r_ty, tir.ArrayType)
                inner = self._try_arc_place(r)
                if inner is None:
                    return None
                if self.diverged:
                    return inner
                idx = self._lower_scalar(index)
                if self.diverged:
                    return inner
                self.emit(BoundsCheck(idx, r_ty.length))
                stride = self.layout_of(r_ty.element).stride
                if stride == 0:
                    return inner
                out = self.new_addr()
                self.emit(IndexAddr(out, inner[0], idx, stride))
                return out, inner[1]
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
            if self.diverged:
                return self.new_addr(), self.new_arc(concrete)
            ctrl = self.new_arc(concrete)
            self.emit(BoxArc(ctrl, None, concrete))
        else:
            val = self.new_value_local("$box", concrete)
            self._lower_into(node, val)
            if self.diverged:
                return self.new_addr(), self.new_arc(concrete)
            ctrl = self.new_arc(concrete)
            self.emit(BoxArc(ctrl, val, concrete))
        self.live.append(ctrl)
        data = self.new_addr()
        self.emit(ArcPayloadAddr(data, ctrl))
        return data, ctrl

    def _is_strong_ptr(self, type_: tir.Type) -> bool:
        ty = self.sub(type_)
        return isinstance(ty, tir.PtrType) and ty.kind == "strong"

    def _lower_tag(self, subject: tir.Expr, dst: int) -> None:
        subj_ty = self.sub(subject.type)
        assert isinstance(subj_ty, tir.EnumType)
        lay = self.layout_of(subj_ty)
        if lay.tag_size == 0:
            self._lower_dropped(subject)
            if not self.diverged:
                self.emit(ConstScalar(dst, 0, tir.INT32))
            return
        mark = len(self.live)
        addr = (
            self._lower_place_addr(subject)
            if tir.is_place(subject)
            else self._lower_rvalue_addr(subject, subj_ty, lay)
        )
        if self.diverged:
            del self.live[mark:]
            return
        self.emit(ReadTag(dst, addr))
        self.pop_drops(mark)

    def _lower_case_field(
        self, subject: tir.Expr, tag: int, index: int, dst: int | None
    ) -> None:
        subj_ty = self.sub(subject.type)
        assert isinstance(subj_ty, tir.EnumType)
        lay = self.layout_of(subj_ty)
        field_ty = next(fs for _, t, fs in tir.cases_of(subj_ty) if t == tag)[
            index
        ].type
        if self.layout_of(field_ty).zero_size:
            self._lower_dropped(subject)
            return
        mark = len(self.live)
        base = (
            self._lower_place_addr(subject)
            if tir.is_place(subject)
            else self._lower_rvalue_addr(subject, subj_ty, lay)
        )
        if self.diverged:
            del self.live[mark:]
            return
        off = lay.case_offsets[tag][index]
        if off == 0:
            addr = base
        else:
            addr = self.new_addr()
            self.emit(OffsetAddr(addr, base, off))
        self._read_from_addr(field_ty, addr, dst)
        self.pop_drops(mark)

    def _lower_items(
        self,
        dst: int,
        tag: int | None,
        items: Iterable[tuple[tir.Expr, tir.Type, int]],
    ) -> None:
        mark = len(self.live)
        evaluated: list[tuple[int, int, tir.Type]] = []
        for expr, item_ty, offset in items:
            if self.layout_of(item_ty).zero_size:
                self._lower_dropped(expr)
                if self.diverged:
                    del self.live[mark:]
                    return
                continue
            val = self.new_value_local("$item", item_ty)
            self._lower_into(expr, val)
            if self.diverged:
                del self.live[mark:]
                return
            self.track_if_owning(val)
            evaluated.append((offset, val, item_ty))
        del self.live[mark:]
        self.emit(Assemble(dst, tag, tuple(evaluated)))

    def _lower_build(
        self,
        fields: tuple[tuple[int, tir.Expr], ...],
        tag: int | None,
        concrete: tir.Type,
        dst: int | None,
    ) -> None:
        lay = self.layout_of(concrete)
        if lay.zero_size:
            for _, e in fields:
                self._lower_dropped(e)
                if self.diverged:
                    return
            return
        assert dst is not None
        if isinstance(concrete, tir.EnumType):
            assert tag is not None
            declared = next(fs for _, t, fs in tir.cases_of(concrete) if t == tag)
            offsets = lay.case_offsets[tag]
            emit_tag = tag if lay.tag_size else None
        else:
            declared = tir.fields_of(concrete)
            offsets = lay.field_offsets
            emit_tag = None
        self._lower_items(
            dst,
            emit_tag,
            ((expr, declared[idx].type, offsets[idx]) for idx, expr in fields),
        )

    def _const_bytes(self, expr: tir.Expr, concrete: tir.Type) -> bytes | None:
        lay = self.layout_of(concrete)
        if lay.has_arc:
            return None
        match expr:
            case tir.Unit():
                return b""
            case tir.Const(value=value) if not isinstance(value, bytes):
                assert isinstance(concrete, tir.PrimitiveType)
                return struct.pack(
                    prim_pack(concrete.name, self.lowerer.program.arch), value
                )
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
            case tir.Build(fields=fields, tag=tag):
                buf = bytearray(lay.size)
                if isinstance(concrete, tir.EnumType):
                    assert tag is not None
                    if lay.tag_size:
                        struct.pack_into("<I", buf, 0, tag)
                    declared = next(
                        fs for _, t, fs in tir.cases_of(concrete) if t == tag
                    )
                    offsets = lay.case_offsets[tag]
                else:
                    declared = tir.fields_of(concrete)
                    offsets = lay.field_offsets
                for idx, field_expr in fields:
                    raw = self._const_bytes(field_expr, declared[idx].type)
                    if raw is None:
                        return None
                    off = offsets[idx]
                    buf[off : off + len(raw)] = raw
                return bytes(buf)
            case _:
                return None

    def _lower_array(
        self, node: tir.Array, concrete: tir.Type, dst: int | None
    ) -> None:
        assert isinstance(concrete, tir.ArrayType)
        lay = self.layout_of(concrete)
        if lay.zero_size:
            for e in node.elements:
                self._lower_dropped(e)
                if self.diverged:
                    return
            return
        assert dst is not None
        raw = self._const_bytes(node, concrete)
        if raw is not None:
            self.emit(InitBytes(dst, raw, lay.align))
            return
        stride = self.layout_of(concrete.element).stride
        self._lower_items(
            dst,
            None,
            ((e, concrete.element, i * stride) for i, e in enumerate(node.elements)),
        )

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
                self.lowerer.program.impls, node.trait, receiver_ty
            )
            method = impl.methods.get(node.method) or node.trait.methods[node.method]
        callee = self.lowerer.request(
            Spec(method, impl, receiver_ty, impl_args, method_args)
        )
        is_extern = method.body is None
        borrow_mark = len(self.live)
        arg_ids: list[int] = []
        if isinstance(node.receiver, tir.RawAddrOf):
            raw_addr = self._lower_place_addr(node.receiver.target)
            if self.diverged:
                del self.live[borrow_mark:]
                return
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
                if self.diverged:
                    del self.live[borrow_mark:]
                    return
                continue
            val = self.new_value_local("$arg", arg_ty)
            self._lower_into(arg, val)
            if self.diverged:
                del self.live[borrow_mark:]
                return
            self.track_if_owning(val)
            arg_ids.append(val)

        if not is_extern:
            del self.live[arg_mark:]

        res_ty = self.sub(node.type)
        self.emit(Call(dst, callee, tuple(arg_ids), is_extern, res_ty))
        if res_ty == tir.NEVER:
            del self.live[borrow_mark:]
            self.diverged = True
        else:
            self.pop_drops(borrow_mark)


#
# Static ARC ownership verifier (`mir.Function -> None`)
#


def verify_function(fn: Function, layouts: Mapping[tir.Type, Layout]) -> None:
    """Verify every path balances ARC retains, moves, and drops with zero leaks."""

    def is_owning(lid: int) -> bool:
        decl = fn.locals[lid]
        return decl.storage == "arc" or (
            decl.storage == "slot" and layouts[decl.type].has_arc
        )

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
                case ConstBytes(dst=dst):
                    own(owned, dst, "ConstBytes")
                case InitBytes(dst=dst):
                    own(owned, dst, "InitBytes")
                case CopyScalar(dst=dst, src=src):
                    check_id(dst)
                    check_id(src)
                case Unary(dst=dst, operand=op) | Convert(dst=dst, operand=op):
                    check_id(dst)
                    check_id(op)
                case Binary(dst=dst, left=left, right=right):
                    check_id(dst)
                    check_id(left)
                    check_id(right)
                case SlotAddr(dst=dst, slot=slot):
                    check_id(dst)
                    require_live(owned, slot, "SlotAddr")
                case ArcPayloadAddr(dst=dst, ctrl=ctrl):
                    check_id(dst)
                    require_live(owned, ctrl, "ArcPayloadAddr")
                case OffsetAddr(dst=dst, base=base) | LoadWord(dst=dst, base=base):
                    check_id(dst)
                    check_id(base)
                case IndexAddr(dst=dst, base=base, index=idx):
                    check_id(dst)
                    check_id(base)
                    check_id(idx)
                case BoundsCheck(index=idx):
                    check_id(idx)
                case BoundsCheckDynamic(index=idx, span_slot=span):
                    check_id(idx)
                    require_live(owned, span, "BoundsCheckDynamic")
                case LoadScalar(dst=dst, addr=addr) | ReadTag(dst=dst, addr=addr):
                    check_id(dst)
                    check_id(addr)
                case StoreScalar(addr=addr, src=src):
                    check_id(addr)
                    check_id(src)
                case CloneMem(dst=dst, src=src):
                    check_id(src)
                    own(owned, dst, "CloneMem")
                case MoveToRet(src=src):
                    consume(owned, src, "MoveToRet")
                case OverwriteMem(dst_addr=dst_addr, src=src):
                    check_id(dst_addr)
                    consume(owned, src, "OverwriteMem")
                case BoxArc(dst_ctrl=dst_ctrl, src=src):
                    if src is not None:
                        consume(owned, src, "BoxArc")
                    own(owned, dst_ctrl, "BoxArc")
                case RetainCtrl(dst_ctrl=dst_ctrl, src_ctrl=src_ctrl):
                    require_live(owned, src_ctrl, "RetainCtrl")
                    own(owned, dst_ctrl, "RetainCtrl")
                case ExtractPtr(dst_data=dst_data, dst_ctrl=dst_ctrl, src_ptr=src_ptr):
                    check_id(dst_data)
                    consume(owned, src_ptr, "ExtractPtr")
                    own(owned, dst_ctrl, "ExtractPtr")
                case ExtractSpanCtrl(dst_ctrl=dst_ctrl, src_span=src_span):
                    consume(owned, src_span, "ExtractSpanCtrl")
                    own(owned, dst_ctrl, "ExtractSpanCtrl")
                case MakePtr(dst=dst, data=data, ctrl=ctrl):
                    check_id(data)
                    consume(owned, ctrl, "MakePtr")
                    own(owned, dst, "MakePtr")
                case MakeSpan(dst=dst, data=data, length=length, ctrl=ctrl):
                    check_id(data)
                    check_id(length)
                    consume(owned, ctrl, "MakeSpan")
                    own(owned, dst, "MakeSpan")
                case MakeZeroSpan(dst=dst):
                    own(owned, dst, "MakeZeroSpan")
                case Assemble(dst=dst, fields=fields):
                    for _, val, _ in fields:
                        consume(owned, val, "Assemble")
                    own(owned, dst, "Assemble")
                case DropVal(slot=slot):
                    consume(owned, slot, "DropVal")
                case DropCtrl(ctrl=ctrl):
                    consume(owned, ctrl, "DropCtrl")
                case Call(dst=dst, args=args, is_extern=is_extern, result_type=res_ty):
                    if is_extern:
                        for a in args:
                            require_live(owned, a, "Call(extern)")
                    else:
                        for a in args:
                            consume(owned, a, "Call")
                    if res_ty == tir.NEVER:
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
# Shared layout tables and constants
#


SPECIALIZATION_LIMIT = 128

ARC_HEADER_SIZE = 16

# (prelude_struct, method_name, wasm_export)
RUNTIME_FUNCS: tuple[tuple[str, str, str | None], ...] = (
    ("prelude.heap.Heap", "alloc", None),
    ("prelude.heap.Heap", "free", None),
    ("prelude.arc.Arc", "alloc", None),
    ("prelude.arc.Arc", "retain_strong", None),
    ("prelude.arc.Arc", "retain_weak", None),
    ("prelude.arc.Arc", "release_weak", None),
    ("prelude.arc.Arc", "release_strong", None),
    ("prelude.arc.Arc", "bytes_new", "volute_bytes_new"),
)

# (valtype, size_and_align, load_op, store_op)
PRIMS: Mapping[vocab.PrimitiveType, tuple[ValType, int, bytes, bytes]] = {
    "Bool": ("i32", 1, b"\x2d\x00\x00", b"\x3a\x00\x00"),
    "UInt8": ("i32", 1, b"\x2d\x00\x00", b"\x3a\x00\x00"),
    "Int8": ("i32", 1, b"\x2c\x00\x00", b"\x3a\x00\x00"),
    "UInt16": ("i32", 2, b"\x2f\x01\x00", b"\x3b\x01\x00"),
    "Int16": ("i32", 2, b"\x2e\x01\x00", b"\x3b\x01\x00"),
    "Int32": ("i32", 4, b"\x28\x02\x00", b"\x36\x02\x00"),
    "UInt32": ("i32", 4, b"\x28\x02\x00", b"\x36\x02\x00"),
    "Float32": ("f32", 4, b"\x2a\x02\x00", b"\x38\x02\x00"),
    "Int64": ("i64", 8, b"\x29\x03\x00", b"\x37\x03\x00"),
    "UInt64": ("i64", 8, b"\x29\x03\x00", b"\x37\x03\x00"),
    "Float64": ("f64", 8, b"\x2b\x03\x00", b"\x39\x03\x00"),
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


def prim_spec(
    name: vocab.PrimitiveType, arch: vocab.Arch
) -> tuple[ValType, int, bytes, bytes]:
    if name == "USize":
        return PRIMS["UInt64" if arch == "wasm64" else "UInt32"]
    return PRIMS[name]


def prim_pack(name: vocab.PrimitiveType, arch: vocab.Arch) -> str:
    if name == "USize":
        return "<Q" if arch == "wasm64" else "<I"
    return PRIM_PACK[name]


def align_up(offset: int, align: int) -> int:
    return (offset + align - 1) & ~(align - 1)
