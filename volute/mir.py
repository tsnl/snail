"""ANF / structured MIR lowering and static ownership verification (`tir.Program -> mir.Program`).

Resolves monomorphization, memory layouts, ARC plans, extern ABI, zero-size
erasure, and explicit ownership ops so backend emitters never import `tir`.
"""

import struct
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

from . import tir, vocab
from .excepts import InternalError, UserError

__all__ = [
    "PTR_SIZE",
    "SPECIALIZATION_LIMIT",
    "ArcArray",
    "ArcCases",
    "ArcFields",
    "ArcPlan",
    "ArcWord",
    "Assemble",
    "Binary",
    "BoundsCheck",
    "Call",
    "CloneMem",
    "ConstAddr",
    "ConstScalar",
    "Convert",
    "CopyScalar",
    "Drop",
    "ExternAbi",
    "ExternDirect",
    "ExternFunc",
    "ExternOptionRef",
    "ExternRef",
    "Function",
    "If",
    "IndexAddr",
    "InitBytes",
    "Layout",
    "LoadScalar",
    "LocalDecl",
    "MakeFatPtr",
    "OffsetAddr",
    "Program",
    "Return",
    "Stmt",
    "Storage",
    "Unary",
    "Unreachable",
    "ValType",
    "align_up",
    "lower",
    "prim_layout",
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
    borrow_callees = frozenset(e.name for e in program.externs)
    never_callees = frozenset(
        f.name for f in program.functions if f.returns_never
    ) | frozenset(e.name for e in program.externs if e.returns_never)
    for fn in program.functions:
        verify_function(fn, borrow_callees, never_callees)


#
# Layouts, ARC plans, locals, extern ABI, functions, and program records
#


type ValType = Literal["i32", "i64", "f32", "f64", "ptr"]
type Storage = Literal["scalar", "slot", "addr"]


@dataclass(frozen=True)
class ArcWord:
    """A single RC pointer word at `offset`."""

    offset: int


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
class ExternDirect:
    valtype: ValType
    prim: vocab.PrimitiveType | None = None


@dataclass(frozen=True)
class ExternRef:
    pass


@dataclass(frozen=True)
class ExternOptionRef:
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
    externs: tuple[ExternFunc, ...]
    config: vocab.BuildConfig = vocab.DEFAULT_CONFIG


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
class CloneMem:
    """Copy bytes from `src` into `dst` and retain ARC refs if `dst` has ARC."""

    dst: int
    src: int


@dataclass(frozen=True)
class MakeFatPtr:
    """Write span `(data, length, 0)` into `dst`."""

    dst: int
    data: int | None
    length: int


@dataclass(frozen=True)
class Assemble:
    """Build struct/enum/array in `dst`, consuming all field/element locals."""

    dst: int
    tag: int | None
    fields: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Drop:
    """Consume and release an owned aggregate (`slot`)."""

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
    | CloneMem
    | MakeFatPtr
    | Assemble
    | Drop
    | Call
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

    def lower(self) -> Program:
        main = self.program.entry
        assert isinstance(main.owner, tir.ImplDecl)
        root = Spec(main, main.owner, main.self_type, (), ())
        exports: dict[str, str] = {root.name: "main"}
        self.pending.append(root)
        while self.pending:
            spec = self.pending.pop()
            if spec.name not in self.started:
                self._specialize(spec, export=exports.get(spec.name))
        return Program(
            functions=tuple(self.functions),
            externs=tuple(self.externs),
            config=self.program.config,
        )

    def request(self, spec: Spec) -> str:
        if spec.name not in self.started:
            self.pending.append(spec)
        return spec.name

    def layout_of(self, type_: tir.Type) -> Layout:
        if type_ in self.layouts:
            return self.layouts[type_]
        match type_:
            case tir.PrimitiveType(name="Unit" | "Never"):
                lay = Layout(0, 1, None)
            case tir.PrimitiveType(name=name):
                vt, size = prim_layout(name)
                lay = Layout(size, size, vt, prim=name)
            case tir.SpanType():
                lay = Layout(PTR_SIZE * 3, PTR_SIZE, None, arc=ArcWord(PTR_SIZE * 2))
            case tir.ArcType():
                lay = Layout(PTR_SIZE, PTR_SIZE, None, arc=ArcWord(0))
            case tir.PtrType():
                lay = Layout(PTR_SIZE, PTR_SIZE, "ptr")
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
                    arc = (
                        ArcArray(count, elem.size, elem.arc)
                        if elem.arc is not None
                        else None
                    )
                    lay = Layout(total, elem.align, None, arc=arc)
            case tir.DataType(decl=tir.ExternStructDecl()):
                lay = Layout(PTR_SIZE, PTR_SIZE, None, arc=ArcWord(0))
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
            return ExternRef()
        if tir.extern_option_inner(ty) is not None:
            return ExternOptionRef(lay.case_offsets[1][0])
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
                    spec.name, tuple(param_types), res_ty, body, export
                )
                self.functions.append(fn)


#
# Function-body lowering (`tir.Expr -> mir.Function`)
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
    live: list[int] = field(default_factory=list)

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
        return self.new_local(name, Layout(PTR_SIZE, PTR_SIZE, "ptr"), "addr")

    def is_owning(self, lid: int) -> bool:
        decl = self.locals[lid]
        return decl.storage == "slot" and decl.layout.has_arc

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

    def _bind_local(self, tir_id: int, name: str, ty: tir.Type, init: tir.Expr) -> None:
        """Bind a `let` local into `self.tir_locals`."""
        if self.layout_of(ty).zero_size:
            self._lower_dropped(init)
            self.tir_locals[tir_id] = None
            return
        var_loc = self.new_value_local(name, ty)
        self._lower_into(init, var_loc)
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
                self.tir_locals[pid] = None
                continue
            storage: Storage = "scalar" if p_lay.scalar is not None else "slot"
            raw = self.new_local(f"$p{pid}", p_lay, storage)
            param_locals.append(raw)
            self.tir_locals[pid] = raw
            self.track_if_owning(raw)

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

    def _emit_span(self, dst: int, data: int | None, count: int) -> None:
        length = self.new_local("$len", self.layout_of(tir.USIZE), "scalar")
        self.emit(ConstScalar(length, count))
        self.emit(MakeFatPtr(dst, data, length))

    def _offset(self, base: int, off: int) -> int:
        if off == 0:
            return base
        out = self.new_addr()
        self.emit(OffsetAddr(out, base, off))
        return out

    def _index_array(self, base: int, arr_ty: tir.ArrayType, index: tir.Expr) -> int:
        assert isinstance(arr_ty.length, tir.ValueConst) and isinstance(
            arr_ty.length.value, int
        )
        idx = self._lower_scalar(index)
        self.emit(BoundsCheck(idx, arr_ty.length.value, const_limit=True))
        stride = self.layout_of(arr_ty.element).size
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
                self._emit_span(dst, data, len(content))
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
            case tir.Unreachable():
                self.emit(Unreachable())
                raise Diverged
            case tir.Field() | tir.Index():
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
            case tir.ArrayToSpan():
                raise InternalError("array.span() lowering requires Phase 3 Perceus RC")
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

    def _lower_addr(self, node: tir.Expr) -> int:
        """Lower an aggregate expression to an address operand (`slot`/`addr`)."""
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
            case tir.Field(receiver=receiver, tag=tag, index=index):
                recv_lay = self.layout_of(self.sub(receiver.type))
                return self._offset(
                    self._lower_addr(receiver), recv_lay.case_offsets[tag][index]
                )
            case tir.Index(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                if isinstance(recv_ty, tir.SpanType):
                    return self._lower_span_index(receiver, recv_ty, index)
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
    ) -> int:
        """Lower `span[index]`, leaving `span_slot` in `self.live` for caller."""
        span_slot = self.new_local("$span", self.layout_of(recv_ty), "slot")
        self._lower_into(receiver, span_slot)
        self.track_if_owning(span_slot)
        idx = self._lower_scalar(index)
        limit = self.new_local("$len", self.layout_of(tir.USIZE), "scalar")
        self.emit(LoadScalar(limit, span_slot, PTR_SIZE))
        self.emit(BoundsCheck(idx, limit))
        base = self.new_addr()
        self.emit(LoadScalar(base, span_slot, 0))
        stride = self.layout_of(recv_ty.element).size
        if stride == 0:
            return base
        out = self.new_addr()
        self.emit(IndexAddr(out, base, idx, stride))
        return out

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
        stride = self.layout_of(concrete.element).size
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
                self._lower_intrinsic(link_name, node, dst)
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
            case "span_len":
                assert dst is not None
                with self.drop_scope():
                    addr = self._lower_addr(all_args[0])
                    self.emit(LoadScalar(dst, addr, PTR_SIZE))
                return
            case (
                "arc_new"
                | "arc_get"
                | "span_alloc"
                | "span_subspan"
                | "span_set"
                | "span_raw"
            ):
                raise InternalError(
                    f"intrinsic {link_name!r} lowering requires Phase 3 Perceus RC"
                )
            case _:
                raise InternalError(f"unknown intrinsic {link_name!r}")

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
# Static ownership verifier (`mir.Function -> None`)
#


def verify_function(
    fn: Function,
    borrow_callees: frozenset[str],
    never_callees: frozenset[str],
) -> None:
    """Verify every path balances ownership moves and drops with zero leaks."""

    def is_owning(lid: int) -> bool:
        decl = fn.locals[lid]
        return decl.storage == "slot" and decl.layout.has_arc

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
        if fn.locals[lid].storage not in ("addr", "slot"):
            raise InternalError(
                f"MIR verify ({fn.name}): non-address local {lid} at {where}"
            )

    def walk(stmts: tuple[Stmt, ...], owned: set[int]) -> tuple[bool, set[int]]:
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
                case CloneMem(dst=dst, src=src):
                    require_addr(owned, src, "CloneMem")
                    own(owned, dst, "CloneMem")
                case MakeFatPtr(dst=dst, data=data, length=length):
                    if data is not None:
                        check_id(data)
                    check_id(length)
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
                    t_div, t_owned = walk(then, set(owned))
                    e_div, e_owned = walk(otherwise, set(owned))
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
    diverged, remaining = walk(fn.body, initial)
    if not diverged and remaining:
        raise InternalError(
            f"MIR verify ({fn.name}): leaked owned locals at end of function:"
            f" {remaining}"
        )


#
# ARC plan helpers and shared layout tables
#


SPECIALIZATION_LIMIT = 128
PTR_SIZE = 8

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
    "USize": ("i64", 8),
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
    "USize": "<Q",
    "Float64": "<d",
}


def prim_layout(name: vocab.PrimitiveType) -> tuple[ValType, int]:
    return PRIM_LAYOUT[name]


def align_up(offset: int, align: int) -> int:
    return (offset + align - 1) & ~(align - 1)


def append_arc_field(
    items: list[tuple[int, ArcPlan]], offset: int, plan: ArcPlan
) -> None:
    match plan:
        case ArcWord(offset=inner):
            items.append((0, ArcWord(offset + inner)))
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
