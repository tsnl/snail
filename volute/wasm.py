"""Lower a checked `tir.Program` directly into a Wasm32 linear-memory `.wasm` binary.

Values are densely packed in linear memory with C-style alignment. Local variables
whose address or span is taken are promoted into ARC heap boxes; `&T` and `^T` are
fat `(data_ptr, ctrl_ptr)` pointers supporting interior pointers, and `*T` is a raw
address. Both the heap allocator (`prelude.heap.Heap`) and ARC control-block helpers
(`prelude.arc.Arc`) live in Volute and enforce non-allocation via `noa`.
"""

import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from . import tir, vocab
from .excepts import InternalError, TypeCheckError

__all__ = ["emit"]


#
# Public API
#


def emit(program: tir.Program) -> bytes:
    """Specialize everything reachable from `program.entry` and encode Wasm bytes."""
    return Compiler(program).compile()


#
# Wasm scalar types, memory layouts, and compiled function records
#


type ValType = Literal["i32", "i64", "f32", "f64", "externref"]


@dataclass(frozen=True)
class Layout:
    """Memory layout of a concrete Volute type in 32-bit linear memory."""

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
class ZeroSlot:
    pass


@dataclass(frozen=True)
class ScalarSlot:
    local: int


@dataclass(frozen=True)
class MemSlot:
    addr_local: int


@dataclass(frozen=True)
class EscapedSlot:
    ctrl_local: int


type LocalSlot = ZeroSlot | ScalarSlot | MemSlot | EscapedSlot


@dataclass(frozen=True)
class CompiledFunc:
    name: str
    params: tuple[ValType, ...]
    result: ValType | None
    extra_locals: tuple[ValType, ...] = ()
    parts: tuple[bytes | str, ...] = ()
    link_name: str | None = None
    export: str | None = None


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


#
# Symbolic Wasm bytecode buffer
#


@dataclass
class CodeBuf:
    """Accumulates Wasm bytecode with symbolic function-call relocations."""

    code: bytearray = field(default_factory=bytearray)
    parts: list[bytes | str] = field(default_factory=list)

    def op(self, byte: int) -> None:
        self.code.append(byte)

    def raw(self, data: bytes) -> None:
        self.code.extend(data)

    def local_get(self, idx: int) -> None:
        self.code.append(0x20)
        self.code.extend(uleb(idx))

    def local_set(self, idx: int) -> None:
        self.code.append(0x21)
        self.code.extend(uleb(idx))

    def local_tee(self, idx: int) -> None:
        self.code.append(0x22)
        self.code.extend(uleb(idx))

    def global_get(self, idx: int) -> None:
        self.code.append(0x23)
        self.code.extend(uleb(idx))

    def global_set(self, idx: int) -> None:
        self.code.append(0x24)
        self.code.extend(uleb(idx))

    def load_i32(self, offset: int = 0) -> None:
        self.code.extend(b"\x28\x02" + uleb(offset))

    def store_i32(self, offset: int = 0) -> None:
        self.code.extend(b"\x36\x02" + uleb(offset))

    def i32_const(self, value: int) -> None:
        n = value & 0xFFFFFFFF
        if n >= 0x80000000:
            n -= 0x100000000
        self.code.append(0x41)
        self.code.extend(sleb(n))

    def const(self, valtype: ValType, value: int | float) -> None:
        match valtype:
            case "i32":
                self.i32_const(int(value))
            case "i64":
                n = int(value) & 0xFFFFFFFFFFFFFFFF
                if n >= 0x8000000000000000:
                    n -= 0x10000000000000000
                self.code.append(0x42)
                self.code.extend(sleb(n))
            case "f32":
                self.code.append(0x43)
                self.code.extend(struct.pack("<f", float(value)))
            case "f64":
                self.code.append(0x44)
                self.code.extend(struct.pack("<d", float(value)))
            case "externref":
                raise InternalError("externref has no constant value")

    def block(self, result: ValType | None = None) -> None:
        self.code.append(0x02)
        self.code.extend(encode_blocktype(result))

    def loop(self, result: ValType | None = None) -> None:
        self.code.append(0x03)
        self.code.extend(encode_blocktype(result))

    def if_(self, result: ValType | None = None) -> None:
        self.code.append(0x04)
        self.code.extend(encode_blocktype(result))

    def else_(self) -> None:
        self.code.append(0x05)

    def end(self) -> None:
        self.code.append(0x0B)

    def br(self, depth: int) -> None:
        self.code.append(0x0C)
        self.code.extend(uleb(depth))

    def br_if(self, depth: int) -> None:
        self.code.append(0x0D)
        self.code.extend(uleb(depth))

    def call(self, name: str) -> None:
        self.code.append(0x10)
        if self.code:
            self.parts.append(bytes(self.code))
            self.code.clear()
        self.parts.append(name)

    def mem_copy(self) -> None:
        self.code.extend(b"\xfc\x0a\x00\x00")

    def table_get(self, idx: int) -> None:
        self.code.append(0x25)
        self.code.extend(uleb(idx))

    def table_set(self, idx: int) -> None:
        self.code.append(0x26)
        self.code.extend(uleb(idx))

    def table_grow(self, idx: int) -> None:
        self.code.extend(b"\xfc\x0f" + uleb(idx))

    def table_size(self, idx: int) -> None:
        self.code.extend(b"\xfc\x10" + uleb(idx))

    def ref_null_extern(self) -> None:
        self.code.extend(b"\xd0\x6f")

    def ref_is_null(self) -> None:
        self.code.append(0xD1)

    def load_word(self, base: int, offset: int = 0) -> None:
        self.local_get(base)
        self.load_i32(offset)

    def load_into(self, dst: int, base: int, offset: int = 0) -> None:
        self.load_word(base, offset)
        self.local_set(dst)

    def store(self, base: int, val: int, offset: int = 0) -> None:
        self.local_get(base)
        self.local_get(val)
        self.store_i32(offset)

    def store_const(self, base: int, val: int, offset: int = 0) -> None:
        self.local_get(base)
        self.i32_const(val)
        self.store_i32(offset)

    def store_words(self, base: int, *vals: int) -> None:
        for i, val in enumerate(vals):
            self.store(base, val, i * 4)

    def store_const_words(self, base: int, *vals: int) -> None:
        for i, val in enumerate(vals):
            self.store_const(base, val, i * 4)

    def add_const(self, dst: int, base: int, delta: int) -> None:
        self.local_get(base)
        self.i32_const(delta)
        self.op(OP_I32_ADD)
        self.local_set(dst)

    def call_local(self, name: str, arg: int) -> None:
        self.local_get(arg)
        self.call(name)

    def copy_mem(self, dst: int, src: int, size: int) -> None:
        if size == 0:
            return
        self.local_get(dst)
        self.local_get(src)
        self.i32_const(size)
        self.mem_copy()

    def trap_if(self) -> None:
        self.if_()
        self.op(OP_UNREACHABLE)
        self.end()

    def finish(self) -> tuple[bytes | str, ...]:
        if self.code:
            self.parts.append(bytes(self.code))
            self.code.clear()
        return tuple(self.parts)


#
# Program compiler (`tir.Program -> bytes`)
#


@dataclass
class Compiler:
    program: tir.Program
    layouts: dict[tir.Type, Layout] = field(default_factory=dict)
    visiting: set[tir.Type] = field(default_factory=set)
    data_buf: bytearray = field(default_factory=bytearray)
    data_index: dict[bytes, int] = field(default_factory=dict)
    type_ids: dict[str, int] = field(default_factory=dict)
    type_names: list[str] = field(default_factory=list)
    arc_helpers: dict[tuple[tir.Type, bool], str] = field(default_factory=dict)
    drop_fns: dict[tir.Type, int] = field(default_factory=dict)
    drop_table: list[str] = field(default_factory=list)
    extern_drop_idx: int | None = None
    has_extern_box: bool = False
    imports: list[CompiledFunc] = field(default_factory=list)
    defined: list[CompiledFunc] = field(default_factory=list)
    started: set[str] = field(default_factory=set)
    method_counts: dict[tir.MethodDecl, int] = field(default_factory=dict)
    pending: list[Spec] = field(default_factory=list)

    def compile(self) -> bytes:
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
        self._emit_global_exports()
        return self._encode_module()

    def _prelude_impl(self, qualified: str) -> tir.ImplDecl:
        for impl in self.program.impls:
            if (
                impl.trait is None
                and isinstance(impl.target, tir.StructType)
                and impl.target.decl.qualified == qualified
            ):
                return impl
        raise InternalError(f"{qualified} impl is missing")

    def _emit_global_exports(self) -> None:
        for name, global_idx in (
            ("volute_heap_base", GLOBAL_HEAP_BASE),
            ("volute_heap_end", GLOBAL_HEAP_END),
            ("volute_type_names", GLOBAL_TYPE_NAMES),
        ):
            b = CodeBuf()
            b.global_get(global_idx)
            b.end()
            self.defined.append(
                CompiledFunc(name, (), "i32", (), b.finish(), export=name)
            )

    def _intrinsic_body(self, spec: Spec, link_name: str) -> bytes | None:
        if link_name == "volute_intrinsic__bytes_type_id":
            return b"\x41" + sleb(self.type_id("[]UInt8")) + b"\x0b"
        if link_name == "volute_intrinsic__size_of":
            return b"\x41" + sleb(self.layout_of(spec.method_args[0]).size) + b"\x0b"
        return INTRINSICS.get(link_name)

    def request(self, spec: Spec) -> str:
        if spec.name not in self.started:
            self.pending.append(spec)
        return spec.name

    def constant(self, content: bytes) -> int:
        if content not in self.data_index:
            addr = DATA_START + len(self.data_buf)
            self.data_index[content] = addr
            self.data_buf.extend(content)
        return self.data_index[content]

    def type_id(self, name: str) -> int:
        if name not in self.type_ids:
            self.type_ids[name] = len(self.type_names)
            self.type_names.append(name)
        return self.type_ids[name]

    def layout_of(self, type_: tir.Type) -> Layout:
        if type_ in self.layouts:
            return self.layouts[type_]
        match type_:
            case tir.PrimitiveType(name="Unit" | "Never"):
                lay = Layout(0, 1, None, False)
            case tir.PrimitiveType(name=name):
                vt, size, _, _ = PRIMS[name]
                lay = Layout(size, size, vt, False)
            case tir.PtrType(kind="raw"):
                lay = Layout(4, 4, "i32", False)
            case tir.PtrType(kind="strong" | "weak"):
                lay = Layout(PTR_SIZE, 4, None, True)
            case tir.SpanType():
                lay = Layout(SPAN_SIZE, 4, None, True)
            case tir.ArrayType(element=element, length=length):
                elem = self.layout_of(element) if length > 0 else None
                if elem is None or elem.zero_size:
                    lay = Layout(0, 1, None, False)
                else:
                    lay = Layout(length * elem.stride, elem.align, None, elem.has_arc)
            case tir.RecordType(fields=fields):
                lay = self._struct_layout(tuple(f.type for f in fields))
            case tir.StructType(decl=decl) if decl.is_extern:
                lay = Layout(4, 4, None, True)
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

    def arc_helper(self, type_: tir.Type, *, retain: bool) -> str:
        """Emit and cache `__retain.<T>(ptr)` or `__drop.<T>(ptr)`."""
        key = (type_, retain)
        if key in self.arc_helpers:
            return self.arc_helpers[key]
        prefix = "__retain" if retain else "__drop"
        fn_name = f"{prefix}.{tir.describe(type_, qualified=True)}"
        self.arc_helpers[key] = fn_name
        em = FnEmitter(
            compiler=self,
            env={},
            param_count=1,
            locals_map={},
            escaped=frozenset(),
        )
        em.emit_arc_body(type_, 0, retain=retain)
        em.buf.end()
        self.defined.append(
            CompiledFunc(
                fn_name, ("i32",), None, tuple(em.extra_locals), em.buf.finish()
            )
        )
        return fn_name

    def drop_fn_index(self, type_: tir.Type) -> int:
        """Return table index of `drop(ptr: i32)` for `type_`, or 0 if no inner ARC."""
        if not self.layout_of(type_).has_arc:
            return 0
        if type_ in self.drop_fns:
            return self.drop_fns[type_]
        idx = len(self.drop_table) + 1
        self.drop_fns[type_] = idx
        self.drop_table.append(self.arc_helper(type_, retain=False))
        return idx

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

        res_lay = self.layout_of(tir.substitute(method.result, env))
        params: list[ValType] = ["i32"] if res_lay.is_aggregate else []
        ret_ptr_local = 0 if res_lay.is_aggregate else None

        param_types: list[tir.Type] = []
        if method.self_kind is not None:
            param_types.append(tir.self_param_type(method.self_kind, spec.receiver))
        param_types.extend(tir.substitute(p_type, env) for _, p_type in method.params)

        param_entries: list[tuple[int, tir.Type, int | None]] = []
        for pid, p_ty in enumerate(param_types):
            p_lay = self.layout_of(p_ty)
            if p_lay.zero_size:
                param_entries.append((pid, p_ty, None))
            else:
                param_entries.append((pid, p_ty, len(params)))
                params.append(p_lay.scalar or "i32")

        if method.body is None:
            intrinsic = (
                self._intrinsic_body(spec, method.link_name)
                if method.link_name is not None
                else None
            )
            if intrinsic is not None:
                self.defined.append(
                    CompiledFunc(
                        spec.name, tuple(params), res_lay.scalar, (), (intrinsic,)
                    )
                )
            else:
                res_ty = tir.substitute(method.result, env)
                if (
                    any(tir.is_extern_struct(p) for p in param_types)
                    or tir.is_extern_struct(res_ty)
                    or tir.extern_option_inner(res_ty) is not None
                ):
                    self._emit_extern_thunk(
                        spec, param_entries, tuple(params), res_ty, res_lay
                    )
                else:
                    self.imports.append(
                        CompiledFunc(
                            spec.name,
                            tuple(params),
                            res_lay.scalar,
                            link_name=method.link_name,
                        )
                    )
            return

        em = FnEmitter(
            compiler=self,
            env=env,
            param_count=len(params),
            locals_map={},
            escaped=method.escaped,
            addressed=method.addressed,
        )
        parts = em.emit_function(param_entries, method.body, res_lay, ret_ptr_local)
        self.defined.append(
            CompiledFunc(
                spec.name,
                tuple(params),
                res_lay.scalar,
                tuple(em.extra_locals),
                parts,
                export=export,
            )
        )

    def _ensure_extern_box(self) -> str:
        if self.has_extern_box:
            return FN_EXTERN_BOX
        self.has_extern_box = True
        drop_idx = len(self.drop_table) + 1
        self.extern_drop_idx = drop_idx
        self.drop_table.append(FN_EXTERN_DROP)

        d = CodeBuf()
        d.local_get(0)
        d.load_i32(0)
        d.local_tee(1)
        d.ref_null_extern()
        d.table_set(TABLE_EXTERN)
        d.local_get(1)
        d.global_set(GLOBAL_EXTERN_HINT)
        d.end()
        self.defined.append(
            CompiledFunc(FN_EXTERN_DROP, ("i32",), None, ("i32",), d.finish())
        )

        # (ref: externref, type_id: i32) -> ctrl: i32
        # locals: 0=ref, 1=type_id, 2=slot, 3=size, 4=ctrl
        b = CodeBuf()
        b.table_size(TABLE_EXTERN)
        b.local_set(3)
        b.block()  # $found
        b.global_get(GLOBAL_EXTERN_HINT)
        b.local_tee(2)
        b.i32_const(0)
        b.op(OP_I32_GT_U)
        b.if_()
        b.local_get(2)
        b.local_get(3)
        b.op(OP_I32_LT_U)
        b.if_()
        b.local_get(2)
        b.table_get(TABLE_EXTERN)
        b.ref_is_null()
        b.if_()
        b.local_get(2)
        b.local_get(0)
        b.table_set(TABLE_EXTERN)
        b.br(3)
        b.end()
        b.end()
        b.end()

        b.i32_const(1)
        b.local_set(2)
        b.block()  # $scan_done
        b.loop()  # $scan
        b.local_get(2)
        b.local_get(3)
        b.op(OP_I32_GE_U)
        b.br_if(1)
        b.local_get(2)
        b.table_get(TABLE_EXTERN)
        b.ref_is_null()
        b.if_()
        b.local_get(2)
        b.local_get(0)
        b.table_set(TABLE_EXTERN)
        b.br(3)
        b.end()
        b.add_const(2, 2, 1)
        b.br(0)
        b.end()
        b.end()

        b.local_get(0)
        b.i32_const(1)
        b.table_grow(TABLE_EXTERN)
        b.local_tee(2)
        b.i32_const(-1)
        b.op(OP_I32_EQ)
        b.trap_if()
        b.end()  # $found

        b.local_get(2)
        b.i32_const(1)
        b.op(OP_I32_ADD)
        b.global_set(GLOBAL_EXTERN_HINT)

        b.i32_const(4)
        b.i32_const(4)
        b.i32_const(drop_idx)
        b.local_get(1)
        b.call(FN_ARC_ALLOC)
        b.local_tee(4)
        b.local_get(2)
        b.store_i32(ARC_HEADER_SIZE)
        b.local_get(4)
        b.end()
        self.defined.append(
            CompiledFunc(
                FN_EXTERN_BOX,
                ("externref", "i32"),
                "i32",
                ("i32", "i32", "i32"),
                b.finish(),
            )
        )
        return FN_EXTERN_BOX

    def _emit_extern_thunk(
        self,
        spec: Spec,
        param_entries: list[tuple[int, tir.Type, int | None]],
        params: tuple[ValType, ...],
        res_ty: tir.Type,
        res_lay: Layout,
    ) -> None:
        opt_inner = tir.extern_option_inner(res_ty)
        returns_ref = tir.is_extern_struct(res_ty) or opt_inner is not None
        pass_ret_ptr = res_lay.is_aggregate and not returns_ref
        raw_params: list[ValType] = ["i32"] if pass_ret_ptr else []
        for _, p_ty, idx in param_entries:
            if idx is not None:
                raw_params.append(
                    "externref"
                    if tir.is_extern_struct(p_ty)
                    else (self.layout_of(p_ty).scalar or "i32")
                )
        raw_result: ValType | None = "externref" if returns_ref else res_lay.scalar
        raw_name = f"__extern_import.{spec.name}"
        self.imports.append(
            CompiledFunc(
                raw_name,
                tuple(raw_params),
                raw_result,
                link_name=spec.method.link_name,
            )
        )

        b = CodeBuf()
        extra_locals: list[ValType] = []
        if pass_ret_ptr:
            b.local_get(0)
        for _, p_ty, idx in param_entries:
            if idx is None:
                continue
            if tir.is_extern_struct(p_ty):
                b.local_get(idx)
                b.load_i32(0)
                b.load_i32(ARC_HEADER_SIZE)
                b.table_get(TABLE_EXTERN)
            else:
                b.local_get(idx)
        b.call(raw_name)
        if returns_ref:
            box_fn = self._ensure_extern_box()
            ref_loc = len(params)
            extra_locals.append("externref")
            b.local_tee(ref_loc)
            b.ref_is_null()
            if opt_inner is not None:
                val_off = res_lay.case_offsets[1][0]
                b.if_()
                b.store_const(0, 0, 0)
                b.else_()
                b.store_const(0, 1, 0)
                b.local_get(0)
                b.local_get(ref_loc)
                b.i32_const(self.type_id(tir.describe(opt_inner, qualified=True)))
                b.call(box_fn)
                b.store_i32(val_off)
                b.end()
            else:
                b.trap_if()
                b.local_get(0)
                b.local_get(ref_loc)
                b.i32_const(self.type_id(tir.describe(res_ty, qualified=True)))
                b.call(box_fn)
                b.store_i32(0)
        b.end()
        self.defined.append(
            CompiledFunc(
                spec.name,
                params,
                res_lay.scalar,
                tuple(extra_locals),
                b.finish(),
            )
        )

    #
    # Binary module assembly
    #

    def _encode_module(self) -> bytes:
        name_ptrs = [
            (self.constant(raw), len(raw))
            for n in self.type_names
            for raw in (n.encode("utf-8"),)
        ]
        pad = align_up(DATA_START + len(self.data_buf), 4) - (
            DATA_START + len(self.data_buf)
        )
        self.data_buf.extend(b"\x00" * pad)
        type_names_addr = DATA_START + len(self.data_buf)
        self.data_buf.extend(struct.pack("<I", len(name_ptrs)))
        for ptr, length in name_ptrs:
            self.data_buf.extend(struct.pack("<II", ptr, length))

        stack_base = align_up(DATA_START + len(self.data_buf), 16)
        heap_base = stack_base + STACK_SIZE
        initial_pages = (heap_base + 65535) // 65536 + 1

        all_funcs = (*self.imports, *self.defined)
        func_index = {f.name: i for i, f in enumerate(all_funcs)}

        # Signature 0 is always `(i32) -> ()` for drop_fn `call_indirect`.
        sigs: list[tuple[tuple[ValType, ...], ValType | None]] = [(("i32",), None)]
        sig_index: dict[tuple[tuple[ValType, ...], ValType | None], int] = {
            (("i32",), None): DROP_SIG_INDEX
        }
        func_type_index: dict[str, int] = {}
        for fn in all_funcs:
            key = (fn.params, fn.result)
            if key not in sig_index:
                sig_index[key] = len(sigs)
                sigs.append(key)
            func_type_index[fn.name] = sig_index[key]

        out = bytearray(b"\x00asm\x01\x00\x00\x00")
        out.extend(section(1, vec([encode_func_type(p, r) for p, r in sigs])))
        if self.imports:
            out.extend(
                section(
                    2,
                    vec(
                        [
                            encode_name("volute_runtime")
                            + encode_name(f.link_name or "")
                            + b"\x00"
                            + uleb(func_type_index[f.name])
                            for f in self.imports
                        ]
                    ),
                )
            )
        out.extend(
            section(3, vec([uleb(func_type_index[f.name]) for f in self.defined]))
        )
        table_size = len(self.drop_table) + 1
        tables = [
            b"\x70\x01" + uleb(table_size) + uleb(table_size),
            b"\x6f\x00" + uleb(1),
        ]
        out.extend(section(4, vec(tables)))
        out.extend(section(5, vec([b"\x00" + uleb(initial_pages)])))
        globals_list = (
            (True, heap_base),  # 0: $sp
            (True, heap_base),  # 1: $heap_end
            (True, 0),  # 2: $free_head
            (False, stack_base),  # 3: $stack_base
            (False, heap_base),  # 4: $heap_base
            (False, type_names_addr),  # 5: $type_names
            (True, 1),  # 6: $extern_hint
        )
        out.extend(
            section(
                6,
                vec(
                    [
                        b"\x7f"
                        + (b"\x01" if mut else b"\x00")
                        + b"\x41"
                        + sleb(init)
                        + b"\x0b"
                        for mut, init in globals_list
                    ]
                ),
            )
        )
        exports = [encode_name("memory") + b"\x02\x00"]
        exports.extend(
            encode_name(f.export) + b"\x00" + uleb(func_index[f.name])
            for f in all_funcs
            if f.export is not None
        )
        out.extend(section(7, vec(exports)))
        if self.drop_table:
            seg = b"\x00\x41\x01\x0b" + vec(
                [uleb(func_index[name]) for name in self.drop_table]
            )
            out.extend(section(9, vec([seg])))
        bodies: list[bytes] = []
        for fn in self.defined:
            raw_code = b"".join(
                uleb(func_index[p]) if isinstance(p, str) else p for p in fn.parts
            )
            payload = encode_locals(fn.extra_locals) + raw_code
            bodies.append(uleb(len(payload)) + payload)
        out.extend(section(10, vec(bodies)))
        if self.data_buf:
            seg = (
                b"\x00\x41"
                + sleb(DATA_START)
                + b"\x0b"
                + uleb(len(self.data_buf))
                + bytes(self.data_buf)
            )
            out.extend(section(11, vec([seg])))
        fn_map = vec([uleb(i) + encode_name(f.name) for i, f in enumerate(all_funcs)])
        out.extend(
            section(0, encode_name("name") + b"\x01" + uleb(len(fn_map)) + fn_map)
        )
        return bytes(out)


#
# Function-body emitter (`tir.Expr -> Wasm bytecode`)
#


@dataclass
class FnEmitter:
    compiler: Compiler
    env: Mapping[tir.ParamType, tir.Type]
    param_count: int
    locals_map: dict[int, LocalSlot]
    escaped: frozenset[int]
    addressed: frozenset[int] = frozenset()
    buf: CodeBuf = field(default_factory=CodeBuf)
    extra_locals: list[ValType] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    loop_drop_depths: dict[int, int] = field(default_factory=dict)
    scope_drops: list[tuple[tir.Type, int, bool]] = field(default_factory=list)
    frame_size: int = 0
    fp_local: int | None = None

    def sub(self, type_: tir.Type) -> tir.Type:
        return tir.substitute(type_, self.env)

    def layout_of(self, type_: tir.Type) -> Layout:
        return self.compiler.layout_of(self.sub(type_))

    def alloc_local(self, ty: ValType) -> int:
        idx = self.param_count + len(self.extra_locals)
        self.extra_locals.append(ty)
        return idx

    def alloc_slot(self, size: int, align: int) -> int:
        if self.fp_local is None:
            self.fp_local = self.alloc_local("i32")
        offset = align_up(self.frame_size, align)
        self.frame_size = offset + size
        return self._add_offset(self.fp_local, offset, always_new=True)

    def emit_function(
        self,
        param_entries: list[tuple[int, tir.Type, int | None]],
        body: tir.Expr,
        res_lay: Layout,
        ret_ptr_local: int | None,
    ) -> tuple[bytes | str, ...]:
        for pid, p_ty, wasm_idx in param_entries:
            self._bind_param(pid, p_ty, wasm_idx)
        if res_lay.is_aggregate:
            assert ret_ptr_local is not None
            self._emit(body, ret_ptr_local)
            if body.type != tir.NEVER:
                self._emit_drops_from(0)
        elif res_lay.scalar is not None:
            self._emit(body, None)
            if body.type != tir.NEVER and self.scope_drops:
                self._keep_scalar_across_drops(res_lay.scalar, 0)
        else:
            self._emit_drop(body)
            if body.type != tir.NEVER:
                self._emit_drops_from(0)
        return self._finalize_frame(res_lay.scalar)

    def _box_into_arc(self, ty: tir.Type, src_local: int | None) -> int:
        lay = self.compiler.layout_of(ty)
        ctrl_loc = self._arc_alloc(ty)
        if src_local is not None:
            payload = self._add_offset(ctrl_loc, ARC_HEADER_SIZE)
            if lay.scalar is not None:
                self.buf.local_get(payload)
                self.buf.local_get(src_local)
                self._store_scalar(ty)
            else:
                self.buf.copy_mem(payload, src_local, lay.size)
        return ctrl_loc

    def _spill_scalar(self, ty: tir.Type, lay: Layout, scalar_loc: int) -> MemSlot:
        slot_loc = self.alloc_slot(lay.size, lay.align)
        self.buf.local_get(slot_loc)
        self.buf.local_get(scalar_loc)
        self._store_scalar(ty)
        return MemSlot(slot_loc)

    def _bind_param(self, pid: int, p_ty: tir.Type, wasm_idx: int | None) -> None:
        p_lay = self.compiler.layout_of(p_ty)
        if pid in self.escaped:
            ctrl_loc = self._box_into_arc(p_ty, wasm_idx)
            self.locals_map[pid] = EscapedSlot(ctrl_loc)
            self.scope_drops.append((p_ty, ctrl_loc, True))
        elif wasm_idx is None:
            self.locals_map[pid] = ZeroSlot()
        elif p_lay.scalar is not None and pid not in self.addressed:
            self.locals_map[pid] = ScalarSlot(wasm_idx)
        elif p_lay.scalar is not None:
            self.locals_map[pid] = self._spill_scalar(p_ty, p_lay, wasm_idx)
        else:
            self.locals_map[pid] = MemSlot(wasm_idx)
            if p_lay.has_arc:
                self.scope_drops.append((p_ty, wasm_idx, False))

    def emit_arc_body(self, concrete: tir.Type, addr_loc: int, *, retain: bool) -> None:
        lay = self.compiler.layout_of(concrete)
        match concrete:
            case tir.PtrType() | tir.SpanType():
                self._emit_arc_op(concrete, addr_loc, retain=retain)
            case tir.StructType(decl=decl) if decl.is_extern:
                self._emit_arc_op(concrete, addr_loc, retain=retain)
            case tir.StructType() | tir.RecordType():
                self._walk_fields_arc(
                    addr_loc,
                    tuple(f.type for f in tir.fields_of(concrete)),
                    lay.field_offsets,
                    retain=retain,
                )
            case tir.ArrayType(element=element, length=length):
                self._walk_array_arc(addr_loc, element, length, retain=retain)
            case tir.EnumType():
                self._walk_enum_arc(addr_loc, concrete, lay, retain=retain)
            case _:
                pass

    def _finalize_frame(self, wasm_result: ValType | None) -> tuple[bytes | str, ...]:
        if self.frame_size == 0 or self.fp_local is None:
            self.buf.end()
            return self.buf.finish()
        aligned = align_up(self.frame_size, 16)
        ret_tmp = self.alloc_local(wasm_result) if wasm_result is not None else None
        if ret_tmp is not None:
            self.buf.local_set(ret_tmp)
        self.buf.local_get(self.fp_local)
        self.buf.i32_const(aligned)
        self.buf.op(OP_I32_ADD)
        self.buf.global_set(GLOBAL_SP)
        if ret_tmp is not None:
            self.buf.local_get(ret_tmp)
        self.buf.end()
        body = self.buf.finish()

        pro = CodeBuf()
        pro.global_get(GLOBAL_SP)
        pro.i32_const(aligned)
        pro.op(OP_I32_SUB)
        pro.local_tee(self.fp_local)
        pro.global_set(GLOBAL_SP)
        pro.local_get(self.fp_local)
        pro.global_get(GLOBAL_STACK_BASE)
        pro.op(OP_I32_LT_U)
        pro.trap_if()
        return (*pro.finish(), *body)

    #
    # ARC retain / release emission
    #

    def _arc_alloc(self, concrete_ty: tir.Type) -> int:
        lay = self.compiler.layout_of(concrete_ty)
        ctrl_loc = self.alloc_local("i32")
        self.buf.i32_const(lay.size)
        self.buf.i32_const(lay.align)
        self.buf.i32_const(self.compiler.drop_fn_index(concrete_ty))
        self.buf.i32_const(
            self.compiler.type_id(tir.describe(concrete_ty, qualified=True))
        )
        self.buf.call(FN_ARC_ALLOC)
        self.buf.local_set(ctrl_loc)
        return ctrl_loc

    def _emit_drops_from(self, depth: int) -> None:
        for ty, loc, is_escaped in reversed(self.scope_drops[depth:]):
            if is_escaped:
                self.buf.call_local(FN_ARC_RELEASE_STRONG, loc)
            else:
                self._emit_arc_op(ty, loc, retain=False)

    def _keep_scalar_across_drops(self, scalar: ValType, depth: int) -> None:
        tmp = self.alloc_local(scalar)
        self.buf.local_set(tmp)
        self._emit_drops_from(depth)
        self.buf.local_get(tmp)

    def _pop_drops(self, mark: int, *, keep_scalar: ValType | None = None) -> None:
        if len(self.scope_drops) <= mark:
            return
        if keep_scalar is not None:
            self._keep_scalar_across_drops(keep_scalar, mark)
        else:
            self._emit_drops_from(mark)
        del self.scope_drops[mark:]

    def _emit_arc_op(self, type_: tir.Type, addr_loc: int, *, retain: bool) -> None:
        concrete = self.sub(type_)
        if not self.compiler.layout_of(concrete).has_arc:
            return
        strong_fn = FN_ARC_RETAIN_STRONG if retain else FN_ARC_RELEASE_STRONG
        weak_fn = FN_ARC_RETAIN_WEAK if retain else FN_ARC_RELEASE_WEAK
        match concrete:
            case tir.PtrType(kind="strong"):
                self.buf.load_word(addr_loc, 4)
                self.buf.call(strong_fn)
            case tir.PtrType(kind="weak"):
                self.buf.load_word(addr_loc, 4)
                self.buf.call(weak_fn)
            case tir.SpanType():
                self.buf.load_word(addr_loc, 8)
                self.buf.call(strong_fn)
            case tir.StructType(decl=decl) if decl.is_extern:
                self.buf.load_word(addr_loc, 0)
                self.buf.call(strong_fn)
            case _:
                self.buf.call_local(
                    self.compiler.arc_helper(concrete, retain=retain), addr_loc
                )

    def _walk_fields_arc(
        self,
        base_loc: int,
        field_types: tuple[tir.Type, ...],
        offsets: tuple[int, ...],
        *,
        retain: bool,
    ) -> None:
        sub_loc: int | None = None
        for ty, off in zip(field_types, offsets, strict=True):
            if not self.compiler.layout_of(ty).has_arc:
                continue
            if off == 0:
                target = base_loc
            else:
                if sub_loc is None:
                    sub_loc = self.alloc_local("i32")
                self.buf.add_const(sub_loc, base_loc, off)
                target = sub_loc
            self._emit_arc_op(ty, target, retain=retain)

    def _walk_array_arc(
        self, base_loc: int, element: tir.Type, length: int, *, retain: bool
    ) -> None:
        elem_lay = self.compiler.layout_of(element)
        if length == 0 or not elem_lay.has_arc:
            return
        idx_loc = self.alloc_local("i32")
        cur_loc = self.alloc_local("i32")
        self.buf.i32_const(0)
        self.buf.local_set(idx_loc)
        self.buf.local_get(base_loc)
        self.buf.local_set(cur_loc)
        self.buf.block()
        self.buf.loop()
        self.buf.local_get(idx_loc)
        self.buf.i32_const(length)
        self.buf.op(OP_I32_GE_U)
        self.buf.br_if(1)
        self._emit_arc_op(element, cur_loc, retain=retain)
        self.buf.add_const(cur_loc, cur_loc, elem_lay.stride)
        self.buf.add_const(idx_loc, idx_loc, 1)
        self.buf.br(0)
        self.buf.end()
        self.buf.end()

    def _walk_enum_arc(
        self, base_loc: int, enum_ty: tir.EnumType, lay: Layout, *, retain: bool
    ) -> None:
        cases = tir.cases_of(enum_ty)
        if lay.tag_size == 0:
            self._walk_fields_arc(
                base_loc,
                tuple(f.type for f in cases[0][2]),
                lay.case_offsets[0],
                retain=retain,
            )
            return
        tag_loc = self.alloc_local("i32")
        self.buf.load_into(tag_loc, base_loc, 0)
        for _, tag, fields in cases:
            if not any(self.compiler.layout_of(f.type).has_arc for f in fields):
                continue
            self.buf.local_get(tag_loc)
            self.buf.i32_const(tag)
            self.buf.op(OP_I32_EQ)
            self.buf.if_()
            self._walk_fields_arc(
                base_loc,
                tuple(f.type for f in fields),
                lay.case_offsets[tag],
                retain=retain,
            )
            self.buf.end()

    #
    # Core expression emission
    #

    def _emit_drop(self, node: tir.Expr) -> None:
        concrete = self.sub(node.type)
        lay = self.compiler.layout_of(concrete)
        if lay.zero_size:
            self._emit(node, None)
        elif lay.scalar is not None:
            self._emit(node, None)
            self.buf.op(OP_DROP)
        else:
            tmp = self.alloc_slot(lay.size, lay.align)
            self._emit(node, tmp)
            if node.type != tir.NEVER and lay.has_arc:
                self._emit_arc_op(concrete, tmp, retain=False)

    def _emit_into(self, node: tir.Expr, concrete_ty: tir.Type, addr_loc: int) -> None:
        lay = self.compiler.layout_of(concrete_ty)
        if lay.zero_size:
            self._emit_drop(node)
        elif lay.scalar is not None:
            self._emit(node, None)
            tmp = self.alloc_local(lay.scalar)
            self.buf.local_set(tmp)
            self.buf.local_get(addr_loc)
            self.buf.local_get(tmp)
            self._store_scalar(concrete_ty)
        else:
            self._emit(node, addr_loc)

    def _read_from_addr(
        self,
        concrete: tir.Type,
        addr_loc: int,
        dst_loc: int | None,
        *,
        mark: int | None = None,
    ) -> None:
        lay = self.compiler.layout_of(concrete)
        if lay.zero_size:
            if mark is not None:
                self._pop_drops(mark)
            return
        if lay.scalar is not None:
            self.buf.local_get(addr_loc)
            self._load_scalar(concrete)
            if mark is not None:
                self._pop_drops(mark, keep_scalar=lay.scalar)
        else:
            assert dst_loc is not None
            self.buf.copy_mem(dst_loc, addr_loc, lay.size)
            self._emit_arc_op(concrete, dst_loc, retain=True)
            if mark is not None:
                self._pop_drops(mark)

    def _emit(self, node: tir.Expr, dst_loc: int | None) -> None:
        match node:
            case tir.Unit():
                return
            case tir.Const(value=value, type=ty):
                if isinstance(value, bytes):
                    assert dst_loc is not None
                    self._emit_bytes(value, dst_loc)
                else:
                    assert isinstance(ty, tir.PrimitiveType)
                    self.buf.const(
                        PRIMS[ty.name][0],
                        int(value) if isinstance(value, bool) else value,
                    )
            case tir.Local(id=local_id):
                concrete = self.sub(node.type)
                match self.locals_map[local_id]:
                    case ZeroSlot():
                        return
                    case ScalarSlot(local=loc):
                        self.buf.local_get(loc)
                    case MemSlot(addr_local=addr):
                        self._read_from_addr(concrete, addr, dst_loc)
                    case EscapedSlot(ctrl_local=ctrl):
                        if not self.compiler.layout_of(concrete).zero_size:
                            self._read_from_addr(
                                concrete,
                                self._add_offset(ctrl, ARC_HEADER_SIZE),
                                dst_loc,
                            )
            case tir.Var(local=local, init=init, rest=rest):
                self._emit_var(local, init, rest, dst_loc)
            case tir.Seq(first=first, rest=rest):
                self._emit_drop(first)
                self._emit(rest, dst_loc)
            case tir.If(condition=cond, then=then, otherwise=otherwise, type=ty):
                self._emit(cond, None)
                self.buf.if_(self.layout_of(ty).scalar)
                self.labels.append("")
                self._emit(then, dst_loc)
                self.buf.else_()
                self._emit(otherwise, dst_loc)
                self.labels.pop()
                self.buf.end()
            case tir.Loop(label=label, body=body):
                self.loop_drop_depths[label] = len(self.scope_drops)
                self.buf.block()
                self.labels.append(f"{label}.break")
                self.buf.loop()
                self.labels.append(f"{label}.continue")
                self._emit_drop(body)
                self.buf.br(0)
                self.labels.pop()
                self.buf.end()
                self.labels.pop()
                self.buf.end()
                del self.loop_drop_depths[label]
            case tir.Jump(label=label, kind=kind):
                self._emit_drops_from(self.loop_drop_depths[label])
                self._br(f"{label}.{kind}")
            case tir.Unreachable():
                self.buf.op(OP_UNREACHABLE)
            case tir.Set(target=target, value=value):
                self._emit_set(target, value)
            case tir.AddrOf(operand=operand):
                assert dst_loc is not None
                data_loc, ctrl_loc = self._emit_arc_place(operand)
                self.buf.store_words(dst_loc, data_loc, ctrl_loc)
            case tir.SpanOf(operand=operand):
                assert dst_loc is not None
                recv_ty = self.sub(operand.type)
                assert isinstance(recv_ty, tir.ArrayType)
                if self.compiler.layout_of(recv_ty).zero_size:
                    self._emit_drop(operand)
                    self.buf.store_const_words(dst_loc, 0, recv_ty.length, 0)
                else:
                    data_loc, ctrl_loc = self._emit_arc_place(operand)
                    len_loc = self.alloc_local("i32")
                    self.buf.i32_const(recv_ty.length)
                    self.buf.local_set(len_loc)
                    self.buf.store_words(dst_loc, data_loc, len_loc, ctrl_loc)
            case tir.RawAddrOf():
                raise InternalError("RawAddrOf only appears as a call receiver")
            case tir.Deref() | tir.PlaceField() | tir.PlaceIndex() | tir.SpanIndex():
                self._emit_place_read(node, dst_loc)
            case tir.FieldExpr(receiver=receiver, index=index):
                self._emit_field_read(receiver, index, node.type, dst_loc)
            case tir.Index(receiver=receiver, index=index):
                self._emit_index_read(receiver, index, node.type, dst_loc)
            case tir.Tag(subject=subject):
                self._emit_tag(subject)
            case tir.CaseField(subject=subject, tag=tag, index=index):
                self._emit_case_field(subject, tag, index, dst_loc)
            case tir.Unary(op=op, operand=operand):
                assert isinstance(operand.type, tir.PrimitiveType)
                self._unary(op, operand.type.name, operand)
            case tir.Binary(op=op, left=left, right=right):
                assert isinstance(left.type, tir.PrimitiveType)
                prim = left.type.name
                self._binary(op, prim, left, right)
                if op == "/" and prim in ("Int8", "Int16"):
                    held = self.alloc_local("i32")
                    self.buf.local_tee(held)
                    self.buf.i32_const(1 << (vocab.WIDTHS[prim] - 1))
                    self.buf.op(OP_I32_EQ)
                    self.buf.trap_if()
                    self.buf.local_get(held)
            case tir.Convert(value=value, type=target):
                assert isinstance(value.type, tir.PrimitiveType)
                self._convert(value.type.name, target.name, value)
            case tir.Array(elements=elements, type=ty):
                self._emit_array(elements, self.sub(ty), dst_loc)
            case tir.Build(fields=fields, tag=tag, type=ty):
                self._emit_build(fields, tag, self.sub(ty), dst_loc)
            case tir.Call() | tir.TraitCall():
                self._emit_call(node, dst_loc)

    def _eval_held(
        self, node: tir.Expr, concrete_ty: tir.Type, *, track_drop: bool = False
    ) -> int | None:
        """Evaluate `node` into a fresh local/slot and return its index (None if zero-size)."""
        lay = self.compiler.layout_of(concrete_ty)
        if lay.zero_size:
            self._emit_drop(node)
            return None
        if lay.scalar is not None:
            self._emit(node, None)
            loc = self.alloc_local(lay.scalar)
            self.buf.local_set(loc)
            return loc
        slot = self.alloc_slot(lay.size, lay.align)
        self._emit(node, slot)
        if track_drop and lay.has_arc:
            self.scope_drops.append((concrete_ty, slot, False))
        return slot

    def _emit_var(
        self,
        local: tir.Local,
        init: tir.Expr,
        rest: tir.Expr,
        dst_loc: int | None,
    ) -> None:
        local_ty = self.sub(local.type)
        lay = self.compiler.layout_of(local_ty)
        rest_scalar = self.layout_of(rest.type).scalar
        mark = len(self.scope_drops)
        escaped = local.id in self.escaped
        held = self._eval_held(init, local_ty, track_drop=not escaped)
        if escaped:
            ctrl_loc = self._box_into_arc(local_ty, held)
            self.locals_map[local.id] = EscapedSlot(ctrl_loc)
            self.scope_drops.append((local_ty, ctrl_loc, True))
        elif held is None:
            self.locals_map[local.id] = ZeroSlot()
        elif lay.scalar is not None and local.id not in self.addressed:
            self.locals_map[local.id] = ScalarSlot(held)
        elif lay.scalar is not None:
            self.locals_map[local.id] = self._spill_scalar(local_ty, lay, held)
        else:
            self.locals_map[local.id] = MemSlot(held)
        self._emit(rest, dst_loc)
        if rest.type == tir.NEVER:
            del self.scope_drops[mark:]
        else:
            self._pop_drops(mark, keep_scalar=rest_scalar)

    #
    # Place addressing, assignment, and interior ARC pointers
    #

    def _emit_set(self, target: tir.Place, value: tir.Expr) -> None:
        target_ty = self.sub(target.type)
        lay = self.compiler.layout_of(target_ty)
        if isinstance(target, tir.Local):
            match self.locals_map[target.id]:
                case ZeroSlot():
                    self._emit_drop(value)
                    return
                case ScalarSlot(local=loc):
                    self._emit(value, None)
                    self.buf.local_set(loc)
                    return
                case _:
                    pass
        mark = len(self.scope_drops)
        addr_loc = self._emit_place_addr(target)
        if lay.zero_size:
            self._emit_drop(value)
            self._pop_drops(mark)
            return
        # Evaluate RHS BEFORE releasing old value so `p <- p.next` stays alive.
        if lay.scalar is not None:
            self._emit_into(value, target_ty, addr_loc)
        else:
            val_tmp = self.alloc_slot(lay.size, lay.align)
            self._emit(value, val_tmp)
            self._emit_arc_op(target_ty, addr_loc, retain=False)
            self.buf.copy_mem(addr_loc, val_tmp, lay.size)
        self._pop_drops(mark)

    def _emit_place_read(
        self,
        node: tir.Deref | tir.PlaceField | tir.PlaceIndex | tir.SpanIndex,
        dst_loc: int | None,
    ) -> None:
        mark = len(self.scope_drops)
        addr_loc = self._emit_place_addr(node)
        self._read_from_addr(self.sub(node.type), addr_loc, dst_loc, mark=mark)

    def _emit_field_read(
        self,
        receiver: tir.Expr,
        index: int,
        field_ty: tir.Type,
        dst_loc: int | None,
    ) -> None:
        recv_ty = self.sub(receiver.type)
        recv_lay = self.compiler.layout_of(recv_ty)
        mark = len(self.scope_drops)
        base = self._emit_rvalue_addr(receiver, recv_ty, recv_lay)
        addr = self._add_offset(base, recv_lay.field_offsets[index])
        self._read_from_addr(self.sub(field_ty), addr, dst_loc, mark=mark)

    def _emit_index_read(
        self,
        receiver: tir.Expr,
        index: tir.Expr,
        elem_ty: tir.Type,
        dst_loc: int | None,
    ) -> None:
        recv_ty = self.sub(receiver.type)
        assert isinstance(recv_ty, tir.ArrayType)
        recv_lay = self.compiler.layout_of(recv_ty)
        mark = len(self.scope_drops)
        base = self._emit_rvalue_addr(receiver, recv_ty, recv_lay)
        idx_loc = self._eval_i32(index)
        self._emit_bounds_check(idx_loc, recv_ty.length)
        stride = self.compiler.layout_of(recv_ty.element).stride
        addr = self._index_addr(base, idx_loc, stride) if stride else base
        self._read_from_addr(self.sub(elem_ty), addr, dst_loc, mark=mark)

    def _emit_span_index(
        self,
        receiver: tir.Expr,
        recv_ty: tir.SpanType,
        index: tir.Expr,
        *,
        retain_span: bool = True,
    ) -> tuple[int, int]:
        """Evaluate `receiver[index]` on a span, returning `(elem_addr, span_tmp)`."""
        mark = len(self.scope_drops)
        span_tmp = self.alloc_slot(SPAN_SIZE, 4)
        self._emit(receiver, span_tmp)
        self.scope_drops.append((recv_ty, span_tmp, False))
        idx_loc = self._eval_i32(index)
        self.buf.local_get(idx_loc)
        self.buf.load_word(span_tmp, 4)
        self.buf.op(OP_I32_GE_U)
        self.buf.trap_if()
        if not retain_span:
            del self.scope_drops[mark:]
        base = self.alloc_local("i32")
        self.buf.load_into(base, span_tmp, 0)
        stride = self.compiler.layout_of(recv_ty.element).stride
        addr = self._index_addr(base, idx_loc, stride) if stride else base
        return addr, span_tmp

    def _emit_place_addr(self, node: tir.Place) -> int:
        match node:
            case tir.Local(id=local_id):
                match self.locals_map[local_id]:
                    case ZeroSlot():
                        return self.alloc_local("i32")
                    case MemSlot(addr_local=addr):
                        return addr
                    case EscapedSlot(ctrl_local=ctrl):
                        return self._add_offset(ctrl, ARC_HEADER_SIZE)
                    case _:
                        raise InternalError("scalar local has no address")
            case tir.Deref(operand=operand):
                op_ty = self.sub(operand.type)
                assert isinstance(op_ty, tir.PtrType)
                if op_ty.kind == "raw":
                    return self._eval_i32(operand)
                tmp = self.alloc_slot(PTR_SIZE, 4)
                self._emit(operand, tmp)
                self.scope_drops.append((op_ty, tmp, False))
                addr = self.alloc_local("i32")
                self.buf.load_into(addr, tmp, 0)
                return addr
            case tir.PlaceField(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                recv_lay = self.compiler.layout_of(recv_ty)
                base = self._emit_place_addr(receiver)
                return self._add_offset(base, recv_lay.field_offsets[index])
            case tir.PlaceIndex(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                assert isinstance(recv_ty, tir.ArrayType)
                recv_lay = self.compiler.layout_of(recv_ty)
                base = self._emit_place_addr(receiver)
                idx_loc = self._eval_i32(index)
                self._emit_bounds_check(idx_loc, recv_ty.length)
                if recv_lay.zero_size:
                    return self.alloc_local("i32")
                stride = self.compiler.layout_of(recv_ty.element).stride
                return self._index_addr(base, idx_loc, stride)
            case tir.SpanIndex(receiver=receiver, index=index):
                recv_ty = self.sub(receiver.type)
                assert isinstance(recv_ty, tir.SpanType)
                addr, _ = self._emit_span_index(receiver, recv_ty, index)
                return addr

    def _emit_rvalue_addr(self, expr: tir.Expr, ty: tir.Type, lay: Layout) -> int:
        if lay.zero_size:
            self._emit_drop(expr)
            return self.alloc_local("i32")
        tmp = self.alloc_slot(lay.size, lay.align)
        self._emit(expr, tmp)
        if lay.has_arc:
            self.scope_drops.append((ty, tmp, False))
        return tmp

    def _emit_aggregate_addr(self, expr: tir.Expr, ty: tir.Type, lay: Layout) -> int:
        if tir.is_place(expr):
            return self._emit_place_addr(expr)
        return self._emit_rvalue_addr(expr, ty, lay)

    def _is_strong_ptr(self, type_: tir.Type) -> bool:
        ty = self.sub(type_)
        return isinstance(ty, tir.PtrType) and ty.kind == "strong"

    def _try_arc_place(self, node: tir.Expr) -> tuple[int, int] | None:
        """Emit an interior ARC pointer when `node` is ARC-backed, else emit nothing."""
        match node:
            case tir.Local(id=local_id) if local_id in self.escaped:
                slot = self.locals_map[local_id]
                assert isinstance(slot, EscapedSlot)
                self.buf.call_local(FN_ARC_RETAIN_STRONG, slot.ctrl_local)
                return self._add_offset(
                    slot.ctrl_local, ARC_HEADER_SIZE
                ), slot.ctrl_local
            case tir.Deref(operand=op) if self._is_strong_ptr(op.type):
                tmp = self.alloc_slot(PTR_SIZE, 4)
                self._emit(op, tmp)
                data_loc, ctrl_loc = self.alloc_local("i32"), self.alloc_local("i32")
                self.buf.load_into(data_loc, tmp, 0)
                self.buf.load_into(ctrl_loc, tmp, 4)
                return data_loc, ctrl_loc
            case tir.PlaceField(receiver=r, index=index):
                inner = self._try_arc_place(r)
                if inner is None:
                    return None
                off = self.layout_of(r.type).field_offsets[index]
                return self._add_offset(inner[0], off), inner[1]
            case tir.SpanIndex(receiver=r, index=index):
                r_ty = self.sub(r.type)
                assert isinstance(r_ty, tir.SpanType)
                addr, span_tmp = self._emit_span_index(
                    r, r_ty, index, retain_span=False
                )
                ctrl_loc = self.alloc_local("i32")
                self.buf.load_into(ctrl_loc, span_tmp, 8)
                return addr, ctrl_loc
            case tir.PlaceIndex(receiver=r, index=index):
                r_ty = self.sub(r.type)
                assert isinstance(r_ty, tir.ArrayType)
                inner = self._try_arc_place(r)
                if inner is None:
                    return None
                mark = len(self.scope_drops)
                self.scope_drops.append((tir.UNIT, inner[1], True))
                idx_loc = self._eval_i32(index)
                self._emit_bounds_check(idx_loc, r_ty.length)
                del self.scope_drops[mark:]
                stride = self.compiler.layout_of(r_ty.element).stride
                return self._index_addr(inner[0], idx_loc, stride), inner[1]
            case _:
                return None

    def _emit_arc_place(self, node: tir.Expr) -> tuple[int, int]:
        """Return `(data_loc, ctrl_loc)` owning +1 strong reference on `ctrl_loc`."""
        found = self._try_arc_place(node)
        if found is not None:
            return found
        concrete = self.sub(node.type)
        ctrl_loc = self._box_into_arc(concrete, self._eval_held(node, concrete))
        return self._add_offset(ctrl_loc, ARC_HEADER_SIZE), ctrl_loc

    #
    # Enums, aggregates, arrays, spans, strings, calls
    #

    def _emit_tag(self, subject: tir.Expr) -> None:
        subj_ty = self.sub(subject.type)
        assert isinstance(subj_ty, tir.EnumType)
        lay = self.compiler.layout_of(subj_ty)
        if lay.tag_size == 0:
            self._emit_drop(subject)
            self.buf.i32_const(0)
            return
        mark = len(self.scope_drops)
        addr = self._emit_aggregate_addr(subject, subj_ty, lay)
        self.buf.load_word(addr, 0)
        self._pop_drops(mark, keep_scalar="i32")

    def _emit_case_field(
        self, subject: tir.Expr, tag: int, index: int, dst_loc: int | None
    ) -> None:
        subj_ty = self.sub(subject.type)
        assert isinstance(subj_ty, tir.EnumType)
        lay = self.compiler.layout_of(subj_ty)
        field_ty = next(fs for _, t, fs in tir.cases_of(subj_ty) if t == tag)[
            index
        ].type
        if self.compiler.layout_of(field_ty).zero_size:
            self._emit_drop(subject)
            return
        mark = len(self.scope_drops)
        base = self._emit_aggregate_addr(subject, subj_ty, lay)
        addr = self._add_offset(base, lay.case_offsets[tag][index])
        self._read_from_addr(field_ty, addr, dst_loc, mark=mark)

    def _emit_items(
        self, dst_loc: int, items: Iterable[tuple[tir.Expr, tir.Type, int]]
    ) -> None:
        mark = len(self.scope_drops)
        for expr, item_ty, offset in items:
            addr = self._add_offset(dst_loc, offset)
            self._emit_into(expr, item_ty, addr)
            if self.compiler.layout_of(item_ty).has_arc:
                self.scope_drops.append((item_ty, addr, False))
        del self.scope_drops[mark:]

    def _emit_build(
        self,
        fields: tuple[tuple[int, tir.Expr], ...],
        tag: int | None,
        concrete: tir.Type,
        dst_loc: int | None,
    ) -> None:
        lay = self.compiler.layout_of(concrete)
        if lay.zero_size:
            for _, e in fields:
                self._emit_drop(e)
            return
        assert dst_loc is not None
        if isinstance(concrete, tir.EnumType):
            assert tag is not None
            if lay.tag_size:
                self.buf.store_const(dst_loc, tag, 0)
            declared = next(fs for _, t, fs in tir.cases_of(concrete) if t == tag)
            offsets = lay.case_offsets[tag]
        else:
            declared = tir.fields_of(concrete)
            offsets = lay.field_offsets
        self._emit_items(
            dst_loc, ((expr, declared[idx].type, offsets[idx]) for idx, expr in fields)
        )

    def _emit_array(
        self,
        elements: tuple[tir.Expr, ...],
        concrete: tir.Type,
        dst_loc: int | None,
    ) -> None:
        assert isinstance(concrete, tir.ArrayType)
        if self.compiler.layout_of(concrete).zero_size:
            for e in elements:
                self._emit_drop(e)
            return
        assert dst_loc is not None
        stride = self.compiler.layout_of(concrete.element).stride
        self._emit_items(
            dst_loc, ((e, concrete.element, i * stride) for i, e in enumerate(elements))
        )

    def _emit_bytes(self, content: bytes, dst_loc: int) -> None:
        addr = self.compiler.constant(content) if content else 0
        self.buf.store_const_words(dst_loc, addr, len(content), 0)

    def _emit_call(self, node: tir.Call | tir.TraitCall, dst_loc: int | None) -> None:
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
                self.compiler.program.impls, node.trait, receiver_ty
            )
            method = impl.methods.get(node.method) or node.trait.methods[node.method]
        name = self.compiler.request(
            Spec(method, impl, receiver_ty, impl_args, method_args)
        )
        is_extern = method.body is None
        borrow_mark = len(self.scope_drops)
        arg_locals: list[int] = []
        if isinstance(node.receiver, tir.RawAddrOf):
            arg_locals.append(self._emit_place_addr(node.receiver.target))
            remaining_args = node.arguments
        else:
            remaining_args = (
                (node.receiver, *node.arguments)
                if node.receiver is not None
                else node.arguments
            )
        arg_mark = len(self.scope_drops)
        for arg in remaining_args:
            held = self._eval_held(arg, self.sub(arg.type), track_drop=True)
            if held is not None:
                arg_locals.append(held)

        # Normal Volute callees take ownership of aggregate args; externs do not.
        if not is_extern:
            del self.scope_drops[arg_mark:]

        if dst_loc is not None:
            self.buf.local_get(dst_loc)
        for loc in arg_locals:
            self.buf.local_get(loc)
        self.buf.call(name)

        if node.type == tir.NEVER:
            del self.scope_drops[borrow_mark:]
        else:
            self._pop_drops(borrow_mark, keep_scalar=self.layout_of(node.type).scalar)

    #
    # Primitive instruction & memory helpers
    #

    def _eval_i32(self, node: tir.Expr) -> int:
        loc = self.alloc_local("i32")
        self._emit(node, None)
        self.buf.local_set(loc)
        return loc

    def _add_offset(
        self, base_loc: int, offset: int, *, always_new: bool = False
    ) -> int:
        if offset == 0 and not always_new:
            return base_loc
        out = self.alloc_local("i32")
        if offset == 0:
            self.buf.local_get(base_loc)
            self.buf.local_set(out)
        else:
            self.buf.add_const(out, base_loc, offset)
        return out

    def _index_addr(self, base_loc: int, idx_loc: int, stride: int) -> int:
        out = self.alloc_local("i32")
        self.buf.local_get(base_loc)
        self.buf.local_get(idx_loc)
        if stride != 1:
            self.buf.i32_const(stride)
            self.buf.op(OP_I32_MUL)
        self.buf.op(OP_I32_ADD)
        self.buf.local_set(out)
        return out

    def _emit_bounds_check(self, idx_loc: int, length: int) -> None:
        self.buf.local_get(idx_loc)
        self.buf.i32_const(length)
        self.buf.op(OP_I32_GE_U)
        self.buf.trap_if()

    def _load_scalar(self, type_: tir.Type) -> None:
        if isinstance(type_, tir.PtrType):
            self.buf.load_i32(0)
            return
        assert isinstance(type_, tir.PrimitiveType)
        self.buf.raw(PRIMS[type_.name][2])

    def _store_scalar(self, type_: tir.Type) -> None:
        if isinstance(type_, tir.PtrType):
            self.buf.store_i32(0)
            return
        assert isinstance(type_, tir.PrimitiveType)
        self.buf.raw(PRIMS[type_.name][3])

    def _br(self, target: str) -> None:
        depth = (
            len(self.labels)
            - 1
            - next(
                i for i in reversed(range(len(self.labels))) if self.labels[i] == target
            )
        )
        self.buf.br(depth)

    def _unary(
        self, op: vocab.UnaryOperator, prim: vocab.PrimitiveType, operand: tir.Expr
    ) -> None:
        v = PRIMS[prim][0]
        match op:
            case "+":
                self._emit(operand, None)
            case "-" if prim in vocab.FLOATS:
                self._emit(operand, None)
                self.buf.op(0x8C if v == "f32" else 0x9A)
            case "-":
                self.buf.const(v, 0)
                self._emit(operand, None)
                self.buf.op(OP_I32_SUB if v == "i32" else 0x7D)
                self._wrap(prim)
            case "~":
                self._emit(operand, None)
                self.buf.const(v, -1)
                self.buf.op(0x73 if v == "i32" else 0x85)
                self._wrap(prim)
            case "!":
                self._emit(operand, None)
                self.buf.op(OP_I32_EQZ)
            case _:
                raise InternalError(f"unexpected unary op {op}")

    def _binary(
        self,
        op: vocab.BinaryOperator,
        prim: vocab.PrimitiveType,
        left: tir.Expr,
        right: tir.Expr,
    ) -> None:
        v = PRIMS[prim][0]
        signed = prim in vocab.SIGNED
        self._emit(left, None)
        self._emit(right, None)
        if op in ("<<", ">>") and prim in vocab.WIDTHS:
            self.buf.i32_const(vocab.WIDTHS[prim] - 1)
            self.buf.op(0x71)
        self.buf.op(binary_opcode(op, v, signed))
        if op in ("+", "-", "*", "%", "<<", ">>", "&", "|", "^"):
            self._wrap(prim)

    def _convert(
        self, src: vocab.PrimitiveType, dst: vocab.PrimitiveType, value: tir.Expr
    ) -> None:
        self._emit(value, None)
        if src == dst:
            return
        s, v = PRIMS[src][0], PRIMS[dst][0]
        from_u, to_u = src in vocab.UNSIGNED, dst in vocab.UNSIGNED
        match src in vocab.FLOATS, dst in vocab.FLOATS:
            case False, False if s == v:
                pass
            case False, False:
                self.buf.op((0xAD if from_u else 0xAC) if v == "i64" else 0xA7)
            case False, True:
                self.buf.op(INT_TO_FLOAT[(s, v, from_u)])
            case True, False:
                if dst in vocab.WIDTHS:
                    low, high = vocab.limits(dst)
                    self.buf.const(s, float(low))
                    self.buf.op(0x97 if s == "f32" else 0xA5)
                    self.buf.const(s, float(high))
                    self.buf.op(0x96 if s == "f32" else 0xA4)
                self.buf.raw(b"\xfc" + uleb(FLOAT_TO_INT[(s, v, to_u)]))
            case True, True:
                self.buf.op(0xBB if v == "f64" else 0xB6)
        self._wrap(dst)

    def _wrap(self, prim: vocab.PrimitiveType) -> None:
        match prim:
            case "Int8":
                self.buf.op(0xC0)
            case "Int16":
                self.buf.op(0xC1)
            case "UInt8":
                self.buf.i32_const(255)
                self.buf.op(0x71)
            case "UInt16":
                self.buf.i32_const(65535)
                self.buf.op(0x71)
            case _:
                pass


#
# Binary encoding tables and constants
#


SPECIALIZATION_LIMIT = 128

DATA_START = 16
STACK_SIZE = 65536
ARC_HEADER_SIZE = 16
PTR_SIZE = 8
SPAN_SIZE = 12

DROP_SIG_INDEX = 0
TABLE_EXTERN = 1

GLOBAL_SP = 0
GLOBAL_HEAP_END = 1
GLOBAL_FREE_HEAD = 2
GLOBAL_STACK_BASE = 3
GLOBAL_HEAP_BASE = 4
GLOBAL_TYPE_NAMES = 5
GLOBAL_EXTERN_HINT = 6

FN_ARC_ALLOC = "prelude.arc.Arc.alloc"
FN_ARC_RETAIN_STRONG = "prelude.arc.Arc.retain_strong"
FN_ARC_RETAIN_WEAK = "prelude.arc.Arc.retain_weak"
FN_ARC_RELEASE_WEAK = "prelude.arc.Arc.release_weak"
FN_ARC_RELEASE_STRONG = "prelude.arc.Arc.release_strong"
FN_EXTERN_BOX = "__extern_box"
FN_EXTERN_DROP = "__extern_drop"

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

OP_UNREACHABLE = 0x00
OP_DROP = 0x1A
OP_I32_EQZ = 0x45
OP_I32_EQ = 0x46
OP_I32_LT_U = 0x49
OP_I32_GT_U = 0x4B
OP_I32_GE_U = 0x4F
OP_I32_ADD = 0x6A
OP_I32_SUB = 0x6B
OP_I32_MUL = 0x6C

INTRINSICS: Mapping[str, bytes] = {
    "volute_intrinsic__heap_base": b"\x23" + bytes((GLOBAL_HEAP_BASE,)) + b"\x0b",
    "volute_intrinsic__heap_end": b"\x23" + bytes((GLOBAL_HEAP_END,)) + b"\x0b",
    "volute_intrinsic__set_heap_end": b"\x20\x00\x24"
    + bytes((GLOBAL_HEAP_END,))
    + b"\x0b",
    "volute_intrinsic__free_head": b"\x23" + bytes((GLOBAL_FREE_HEAD,)) + b"\x0b",
    "volute_intrinsic__set_free_head": b"\x20\x00\x24"
    + bytes((GLOBAL_FREE_HEAD,))
    + b"\x0b",
    "volute_intrinsic__memory_size": b"\x3f\x00\x0b",
    "volute_intrinsic__memory_grow": b"\x20\x00\x40\x00\x0b",
    "volute_intrinsic__trap": b"\x00\x0b",
    "volute_intrinsic__id": b"\x20\x00\x0b",
    "volute_intrinsic__mem_copy": b"\x20\x00\x20\x01\x20\x02\xfc\x0a\x00\x00\x0b",
    "volute_intrinsic__word0": b"\x20\x00\x28\x02\x00\x0b",
    "volute_intrinsic__word1": b"\x20\x00\x28\x02\x04\x0b",
    "volute_intrinsic__word2": b"\x20\x00\x28\x02\x08\x0b",
    "volute_intrinsic__store2": b"\x20\x00\x20\x01\x36\x02\x00\x20\x00\x20\x02\x36\x02\x04\x0b",
    "volute_intrinsic__store3": b"\x20\x00\x20\x01\x36\x02\x00\x20\x00\x20\x02\x36\x02\x04\x20\x00\x20\x03\x36\x02\x08\x0b",
    "volute_intrinsic__call_drop": b"\x20\x00\x20\x01\x11"
    + bytes((DROP_SIG_INDEX,))
    + b"\x00\x0b",
}

# (valtype, size_and_align, load_op, store_op)
PRIMS: Mapping[vocab.PrimitiveType, tuple[ValType, int, bytes, bytes]] = {
    "Bool": ("i32", 1, b"\x2d\x00\x00", b"\x3a\x00\x00"),
    "UInt8": ("i32", 1, b"\x2d\x00\x00", b"\x3a\x00\x00"),
    "Int8": ("i32", 1, b"\x2c\x00\x00", b"\x3a\x00\x00"),
    "UInt16": ("i32", 2, b"\x2f\x01\x00", b"\x3b\x01\x00"),
    "Int16": ("i32", 2, b"\x2e\x01\x00", b"\x3b\x01\x00"),
    "Int32": ("i32", 4, b"\x28\x02\x00", b"\x36\x02\x00"),
    "UInt32": ("i32", 4, b"\x28\x02\x00", b"\x36\x02\x00"),
    "USize": ("i32", 4, b"\x28\x02\x00", b"\x36\x02\x00"),
    "Float32": ("f32", 4, b"\x2a\x02\x00", b"\x38\x02\x00"),
    "Int64": ("i64", 8, b"\x29\x03\x00", b"\x37\x03\x00"),
    "UInt64": ("i64", 8, b"\x29\x03\x00", b"\x37\x03\x00"),
    "Float64": ("f64", 8, b"\x2b\x03\x00", b"\x39\x03\x00"),
}

SCALAR_BYTES: Mapping[ValType, bytes] = {
    "i32": b"\x7f",
    "i64": b"\x7e",
    "f32": b"\x7d",
    "f64": b"\x7c",
    "externref": b"\x6f",
}

INT_OPS: Mapping[
    Literal["i32", "i64"], Mapping[vocab.BinaryOperator, int | tuple[int, int]]
] = {
    "i32": {
        "==": 0x46,
        "!=": 0x47,
        "<": (0x48, 0x49),
        ">": (0x4A, 0x4B),
        "<=": (0x4C, 0x4D),
        ">=": (0x4E, 0x4F),
        "+": 0x6A,
        "-": 0x6B,
        "*": 0x6C,
        "/": (0x6D, 0x6E),
        "%": (0x6F, 0x70),
        "&": 0x71,
        "|": 0x72,
        "^": 0x73,
        "<<": 0x74,
        ">>": (0x75, 0x76),
    },
    "i64": {
        "==": 0x51,
        "!=": 0x52,
        "<": (0x53, 0x54),
        ">": (0x55, 0x56),
        "<=": (0x57, 0x58),
        ">=": (0x59, 0x5A),
        "+": 0x7C,
        "-": 0x7D,
        "*": 0x7E,
        "/": (0x7F, 0x80),
        "%": (0x81, 0x82),
        "&": 0x83,
        "|": 0x84,
        "^": 0x85,
        "<<": 0x86,
        ">>": (0x87, 0x88),
    },
}

FLOAT_OPS: Mapping[Literal["f32", "f64"], Mapping[vocab.BinaryOperator, int]] = {
    "f32": {
        "==": 0x5B,
        "!=": 0x5C,
        "<": 0x5D,
        ">": 0x5E,
        "<=": 0x5F,
        ">=": 0x60,
        "+": 0x92,
        "-": 0x93,
        "*": 0x94,
        "/": 0x95,
    },
    "f64": {
        "==": 0x61,
        "!=": 0x62,
        "<": 0x63,
        ">": 0x64,
        "<=": 0x65,
        ">=": 0x66,
        "+": 0xA0,
        "-": 0xA1,
        "*": 0xA2,
        "/": 0xA3,
    },
}

INT_TO_FLOAT: Mapping[tuple[ValType, ValType, bool], int] = {
    ("i32", "f32", False): 0xB2,
    ("i32", "f32", True): 0xB3,
    ("i64", "f32", False): 0xB4,
    ("i64", "f32", True): 0xB5,
    ("i32", "f64", False): 0xB7,
    ("i32", "f64", True): 0xB8,
    ("i64", "f64", False): 0xB9,
    ("i64", "f64", True): 0xBA,
}

FLOAT_TO_INT: Mapping[tuple[ValType, ValType, bool], int] = {
    ("f32", "i32", False): 0x00,
    ("f32", "i32", True): 0x01,
    ("f64", "i32", False): 0x02,
    ("f64", "i32", True): 0x03,
    ("f32", "i64", False): 0x04,
    ("f32", "i64", True): 0x05,
    ("f64", "i64", False): 0x06,
    ("f64", "i64", True): 0x07,
}


def align_up(offset: int, align: int) -> int:
    return (offset + align - 1) & ~(align - 1)


def binary_opcode(op: vocab.BinaryOperator, v: ValType, signed: bool) -> int:
    if v in ("i32", "i64"):
        entry = INT_OPS[v][op]
        return entry if isinstance(entry, int) else entry[0 if signed else 1]
    assert v in ("f32", "f64")
    return FLOAT_OPS[v][op]


def encode_func_type(params: tuple[ValType, ...], result: ValType | None) -> bytes:
    p = vec([SCALAR_BYTES[t] for t in params])
    r = vec([] if result is None else [SCALAR_BYTES[result]])
    return b"\x60" + p + r


def encode_blocktype(type_: ValType | None) -> bytes:
    return b"\x40" if type_ is None else SCALAR_BYTES[type_]


def encode_locals(types: tuple[ValType, ...]) -> bytes:
    groups: list[bytes] = []
    index = 0
    while index < len(types):
        current = types[index]
        count = 1
        while index + count < len(types) and types[index + count] == current:
            count += 1
        groups.append(uleb(count) + SCALAR_BYTES[current])
        index += count
    return vec(groups)


def section(section_id: int, payload: bytes) -> bytes:
    return bytes((section_id,)) + uleb(len(payload)) + payload


def vec(items: list[bytes]) -> bytes:
    return uleb(len(items)) + b"".join(items)


def encode_name(text: str) -> bytes:
    raw = text.encode("utf-8")
    return uleb(len(raw)) + raw


def uleb(n: int) -> bytes:
    assert n >= 0
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def sleb(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if (n == 0 and (byte & 0x40) == 0) or (n == -1 and (byte & 0x40) != 0):
            out.append(byte)
            return bytes(out)
        out.append(byte | 0x80)
